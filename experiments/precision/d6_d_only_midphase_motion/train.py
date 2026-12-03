"""Matched-seed SFT: A=uniform, B=50/50 mid-phase mixture. rho=0.45."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d6_d_only_midphase_motion.io_util import write_json
from experiments.precision.d6_d_only_midphase_motion.paths import D2_OUT, OUT, RHO, WINDOW
from experiments.precision.d6_d_only_midphase_motion.sampling import (
    build_midphase_train_samples,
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
    model,
    book,
    train_samples,
    val_samples,
    cfg,
    out_dir: Path,
    seed: int,
    label: str,
    midphase_mixture: bool,
) -> dict[str, Any]:
    assert_live_res_cap(model, RHO, label)
    device = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 3e-4)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = int(cfg.get("batch_size", 8))
    epochs = int(cfg.get("epochs", 20))
    rng = np.random.default_rng(int(seed))
    write_json(
        out_dir / "runtime_assertions.json",
        {
            "label": label,
            "rho": RHO,
            "live_res_cap": float(model.res_cap),
            "midphase_mixture": bool(midphase_mixture),
            "init_checkpoint": None,
            "seed": int(seed),
        },
    )
    history = []
    best = {"val_token_acc": -1.0, "epoch": 0, "path": None}
    n_updates = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = make_epoch_order(train_samples, rng, midphase_mixture=midphase_mixture)
        total_loss = 0.0
        seen = 0
        n_mid = 0
        for start in range(0, len(train_samples), batch):
            idxs = order[start : start + batch]
            chunk = [train_samples[int(i)] for i in idxs]
            n_mid += sum(1 for s in chunk if s.get("d6_is_sustained_motion"))
            obs, prev, tokens, residuals, mask, weight = collate_m111(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = supervised_loss_m111(model, obs, prev, tokens, residuals, weight, mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{label} non-finite loss")
            loss.backward()
            opt.step()
            assert_live_res_cap(model, RHO, f"{label}_e{epoch}")
            total_loss += float(loss.detach())
            seen += 1
            n_updates += 1
        val_metrics = eval_token_metrics(model, val_samples, device)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, seen),
            "val_token_acc": val_metrics.get("token_acc"),
            "live_res_cap": float(model.res_cap),
            "sustained_draw_frac": n_mid / max(1, len(order)),
        }
        history.append(row)
        print(
            f"D6 {label} seed={seed} epoch={epoch} loss={row['train_loss']:.5f} "
            f"val_acc={row['val_token_acc']:.4f} mid_frac={row['sustained_draw_frac']:.3f}",
            flush=True,
        )
        ckpt_path = out_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        save_m111(ckpt_path, model, book, epoch=epoch, rho=RHO, extra={"label": label, "seed": seed})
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
                    "midphase_mixture": midphase_mixture,
                },
            )
    write_json(out_dir / "history.json", history)
    write_json(out_dir / "best.json", best)
    return {
        "best": best,
        "history": history,
        "n_updates": n_updates,
        "live_res_cap": float(model.res_cap),
        "midphase_mixture": midphase_mixture,
        "out_dir": str(out_dir).replace("\\", "/"),
    }


def train_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_dir = OUT / "checkpoints" / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    a_best = seed_dir / "A_uniform" / "checkpoint_best.pt"
    b_best = seed_dir / "B_midphase" / "checkpoint_best.pt"
    if a_best.is_file() and b_best.is_file():
        print(f"=== D6 seed={seed} reusing checkpoints ===", flush=True)
        out = {
            "seed": seed,
            "reused": True,
            "A": json.loads((seed_dir / "A_uniform" / "best.json").read_text(encoding="utf-8")),
            "B": json.loads((seed_dir / "B_midphase" / "best.json").read_text(encoding="utf-8")),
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

    train_samples, spec = build_midphase_train_samples()
    from experiments.precision.d3_d_only_m111_sft.dataset import load_manifest

    man = load_manifest(RHO)
    val_samples = build_samples(
        man, split="val", scheme="natural", dataset_root=D2_OUT, window=WINDOW
    )
    print(
        f"\n=== D6 seed={seed} device={device} train={len(train_samples)} "
        f"sustained_windows={spec['n_sustained_windows']} ===",
        flush=True,
    )
    res_a = train_one(
        model=model_a,
        book=book,
        train_samples=train_samples,
        val_samples=val_samples,
        cfg=cfg,
        out_dir=seed_dir / "A_uniform",
        seed=seed,
        label="A_uniform",
        midphase_mixture=False,
    )
    res_b = train_one(
        model=model_b,
        book=book,
        train_samples=train_samples,
        val_samples=val_samples,
        cfg=cfg,
        out_dir=seed_dir / "B_midphase",
        seed=seed,
        label="B_midphase",
        midphase_mixture=True,
    )
    if res_a["n_updates"] != res_b["n_updates"]:
        raise RuntimeError("update count mismatch")
    out = {
        "seed": seed,
        "device": str(device),
        "sampling_spec": spec,
        "A": res_a,
        "B": res_b,
        "assertions": {
            "live_res_cap_A": res_a["live_res_cap"],
            "live_res_cap_B": res_b["live_res_cap"],
            "n_updates": res_a["n_updates"],
        },
    }
    write_json(seed_dir / "seed_summary.json", out)
    return out
