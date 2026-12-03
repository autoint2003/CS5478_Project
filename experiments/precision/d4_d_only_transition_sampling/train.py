"""Matched-seed SFT: A=uniform sampling, B=transition-aware sampling. rho=0.45 only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d4_d_only_transition_sampling.io_util import write_json
from experiments.precision.d4_d_only_transition_sampling.paths import D2_OUT, OUT, RHO, WINDOW
from experiments.precision.d4_d_only_transition_sampling.sampling import (
    build_weighted_train_samples,
    make_epoch_order,
)
from models.m111_checkpoint import build_m111, load_m111_book, save_m111
from training.m111_dataset import build_samples, collate_m111
from training.m111_sft import eval_token_metrics, supervised_loss_m111


def assert_live_res_cap(model, expected: float, label: str) -> None:
    live = float(getattr(model, "res_cap"))
    if abs(live - float(expected)) > 1e-12:
        raise RuntimeError(f"{label}: live res_cap={live} != expected {expected}")


def clone_weights(src: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}


def train_one(
    *,
    model: torch.nn.Module,
    book: np.ndarray,
    train_samples: list[dict],
    val_samples: list[dict],
    cfg: dict[str, Any],
    out_dir: Path,
    seed: int,
    label: str,
    weighted_sampling: bool,
) -> dict[str, Any]:
    assert_live_res_cap(model, RHO, label)
    device = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 3e-4)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = int(cfg.get("batch_size", 8))
    epochs = int(cfg.get("epochs", 20))
    rng = np.random.default_rng(int(seed) + (17 if weighted_sampling else 0))
    # NOTE: +17 only for B's index draws so A/B don't share identical index streams
    # when both uniform would collide; for fair matched updates, use same seed offset
    # only for weighted. A uses seed; B uses seed (weighted draws differ by construction).
    if weighted_sampling:
        rng = np.random.default_rng(int(seed))

    write_json(
        out_dir / "runtime_assertions.json",
        {
            "label": label,
            "rho": RHO,
            "live_res_cap": float(model.res_cap),
            "weighted_sampling": bool(weighted_sampling),
            "init_checkpoint": None,
            "seed": int(seed),
        },
    )

    history: list[dict] = []
    best = {"val_token_acc": -1.0, "epoch": 0, "path": None}
    n_updates = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = make_epoch_order(train_samples, rng, weighted=weighted_sampling)
        total_loss = 0.0
        seen = 0
        n_trans_drawn = 0
        for start in range(0, len(train_samples), batch):
            idxs = order[start : start + batch]
            chunk = [train_samples[int(i)] for i in idxs]
            n_trans_drawn += sum(1 for s in chunk if s.get("d4_is_transition_window"))
            obs, prev, tokens, residuals, mask, weight = collate_m111(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss, tok_l, res_l = supervised_loss_m111(
                model, obs, prev, tokens, residuals, weight, mask
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"{label} non-finite loss epoch {epoch}")
            loss.backward()
            opt.step()
            assert_live_res_cap(model, RHO, f"{label}_e{epoch}")
            total_loss += float(loss.detach())
            seen += 1
            n_updates += 1

        val_metrics = eval_token_metrics(model, val_samples, device)
        train_loss = total_loss / max(1, seen)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_token_acc": val_metrics.get("token_acc"),
            "val_motion_token_acc": val_metrics.get("motion_token_acc"),
            "live_res_cap": float(model.res_cap),
            "batches": seen,
            "transition_windows_drawn": n_trans_drawn,
            "transition_draw_frac": n_trans_drawn / max(1, len(order)),
        }
        history.append(row)
        ckpt_path = out_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        save_m111(
            ckpt_path,
            model,
            book,
            epoch=epoch,
            rho=RHO,
            extra={"label": label, "seed": seed, "weighted_sampling": weighted_sampling},
        )
        print(
            f"D4 {label} seed={seed} epoch={epoch} loss={train_loss:.5f} "
            f"val_acc={row['val_token_acc']:.4f} tr_frac={row['transition_draw_frac']:.3f}",
            flush=True,
        )
        if float(val_metrics.get("token_acc") or -1) >= float(best["val_token_acc"]):
            best = {
                "val_token_acc": float(val_metrics["token_acc"]),
                "epoch": epoch,
                "path": str(ckpt_path).replace("\\", "/"),
            }
            save_m111(
                out_dir / "checkpoint_best.pt",
                model,
                book,
                epoch=epoch,
                rho=RHO,
                extra={
                    "selection": "val_token_acc",
                    "label": label,
                    "seed": seed,
                    "live_res_cap": float(model.res_cap),
                    "weighted_sampling": weighted_sampling,
                },
            )

    write_json(out_dir / "history.json", history)
    write_json(out_dir / "best.json", best)
    return {
        "best": best,
        "history": history,
        "n_updates": n_updates,
        "live_res_cap": float(model.res_cap),
        "weighted_sampling": weighted_sampling,
        "out_dir": str(out_dir).replace("\\", "/"),
    }


def train_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_dir = OUT / "checkpoints" / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    a_best = seed_dir / "A_uniform" / "checkpoint_best.pt"
    b_best = seed_dir / "B_transition" / "checkpoint_best.pt"
    if a_best.is_file() and b_best.is_file():
        print(f"=== D4 seed={seed} reusing checkpoints ===", flush=True)
        out = {
            "seed": seed,
            "reused": True,
            "A": json.loads((seed_dir / "A_uniform" / "best.json").read_text(encoding="utf-8")),
            "B": json.loads((seed_dir / "B_transition" / "best.json").read_text(encoding="utf-8")),
        }
        write_json(seed_dir / "seed_summary.json", out)
        return out

    book, _, _ = load_m111_book()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    model_a = build_m111(book, device, rho=RHO)
    assert_live_res_cap(model_a, RHO, "A_build")
    init_sd = clone_weights(model_a)
    model_b = build_m111(book, device, rho=RHO)
    model_b.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
    assert_live_res_cap(model_b, RHO, "B_after_copy")
    torch.save({"state_dict": init_sd, "seed": seed}, seed_dir / "paired_init.pt")

    train_u, spec = build_weighted_train_samples()
    # Uniform arm: same windows, ignore sampling weights in draw
    train_w = train_u  # same list; make_epoch_order switches mode
    from experiments.precision.d3_d_only_m111_sft.dataset import load_manifest

    man = load_manifest(RHO)
    val_samples = build_samples(
        man, split="val", scheme="natural", dataset_root=D2_OUT, window=WINDOW
    )

    print(
        f"\n=== D4 seed={seed} device={device} train={len(train_u)} val={len(val_samples)} "
        f"trans_windows={spec['n_transition_windows']} ===",
        flush=True,
    )
    res_a = train_one(
        model=model_a,
        book=book,
        train_samples=train_u,
        val_samples=val_samples,
        cfg=cfg,
        out_dir=seed_dir / "A_uniform",
        seed=seed,
        label="A_uniform",
        weighted_sampling=False,
    )
    res_b = train_one(
        model=model_b,
        book=book,
        train_samples=train_w,
        val_samples=val_samples,
        cfg=cfg,
        out_dir=seed_dir / "B_transition",
        seed=seed,
        label="B_transition",
        weighted_sampling=True,
    )
    if res_a["n_updates"] != res_b["n_updates"]:
        raise RuntimeError(f"update mismatch A={res_a['n_updates']} B={res_b['n_updates']}")

    out = {
        "seed": seed,
        "device": str(device),
        "sampling_spec": spec,
        "A": res_a,
        "B": res_b,
        "assertions": {
            "live_res_cap_A": res_a["live_res_cap"],
            "live_res_cap_B": res_b["live_res_cap"],
            "n_updates_matched": res_a["n_updates"] == res_b["n_updates"],
            "n_updates": res_a["n_updates"],
        },
    }
    write_json(seed_dir / "seed_summary.json", out)
    return out
