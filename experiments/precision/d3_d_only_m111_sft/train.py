"""Paired D-only SFT for rho=0.35 (A) and rho=0.45 (B). From-scratch only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d3_d_only_m111_sft.dataset import load_split_samples
from experiments.precision.d3_d_only_m111_sft.io_util import write_json
from experiments.precision.d3_d_only_m111_sft.paths import OUT, RHO_A, RHO_B, ROOT
from models.m111_checkpoint import build_m111, load_m111_book, save_m111
from training.m111_sft import eval_token_metrics, supervised_loss_m111


def assert_live_res_cap(model, expected: float, label: str) -> None:
    live = float(getattr(model, "res_cap"))
    if abs(live - float(expected)) > 1e-12:
        raise RuntimeError(f"{label}: live res_cap={live} != expected {expected}")


def clone_weights(src: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}


def build_paired_models(book: np.ndarray, device, *, seed: int):
    """Identical architecture weights; only res_cap differs."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    model_a = build_m111(book, device, rho=RHO_A)
    assert_live_res_cap(model_a, RHO_A, "ModelA_build")
    init_sd = clone_weights(model_a)

    model_b = build_m111(book, device, rho=RHO_B)
    assert_live_res_cap(model_b, RHO_B, "ModelB_build")
    # Force identical weights; res_cap is not in state_dict.
    model_b.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
    assert_live_res_cap(model_b, RHO_B, "ModelB_after_weight_copy")

    # Verify weight equality
    for k in init_sd:
        if not torch.allclose(model_a.state_dict()[k].cpu(), model_b.state_dict()[k].cpu()):
            raise RuntimeError(f"paired init weight mismatch at {k}")
    return model_a, model_b, init_sd


def train_one_model(
    *,
    model: torch.nn.Module,
    book: np.ndarray,
    rho: float,
    seed: int,
    label: str,
    train_samples: list[dict],
    val_samples: list[dict],
    cfg: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Train from an already-built model (preserves paired init). No init_checkpoint."""
    assert_live_res_cap(model, rho, label)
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
            "rho": float(rho),
            "live_res_cap": float(model.res_cap),
            "init_checkpoint": None,
            "seed": int(seed),
        },
    )

    from training.m111_dataset import collate_m111

    history: list[dict] = []
    best = {"val_token_acc": -1.0, "epoch": 0, "path": None, "val_metrics": None}

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_samples))
        total_loss = total_tok = total_res = 0.0
        seen = 0
        for start in range(0, len(train_samples), batch):
            idxs = order[start : start + batch]
            chunk = [train_samples[int(i)] for i in idxs]
            obs, prev, tokens, residuals, mask, weight = collate_m111(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss, tok_l, res_l = supervised_loss_m111(
                model, obs, prev, tokens, residuals, weight, mask
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"{label} non-finite loss epoch {epoch}")
            loss.backward()
            opt.step()
            # res_cap must remain unchanged
            assert_live_res_cap(model, rho, f"{label}_epoch{epoch}")
            total_loss += float(loss.detach())
            total_tok += float(tok_l)
            total_res += float(res_l)
            seen += 1

        train_loss = total_loss / max(1, seen)
        val_metrics = eval_token_metrics(model, val_samples, device)
        ckpt_path = out_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        save_m111(
            ckpt_path,
            model,
            book,
            epoch=epoch,
            rho=rho,
            extra={
                "label": label,
                "seed": seed,
                "train_loss": train_loss,
                "val_token_acc": val_metrics.get("token_acc"),
                "live_res_cap": float(model.res_cap),
            },
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_token_loss": total_tok / max(1, seen),
            "train_resid_loss": total_res / max(1, seen),
            "val_token_acc": val_metrics.get("token_acc"),
            "val_motion_token_acc": val_metrics.get("motion_token_acc"),
            "val_handoff_precision": val_metrics.get("handoff_precision"),
            "val_handoff_recall": val_metrics.get("handoff_recall"),
            "live_res_cap": float(model.res_cap),
        }
        history.append(row)
        print(
            f"D3 {label} seed={seed} epoch={epoch} loss={train_loss:.5f} "
            f"val_acc={row['val_token_acc']:.4f} res_cap={model.res_cap}",
            flush=True,
        )
        if float(val_metrics.get("token_acc") or -1) >= float(best["val_token_acc"]):
            best = {
                "val_token_acc": float(val_metrics["token_acc"]),
                "epoch": epoch,
                "path": ckpt_path,
                "val_metrics": {
                    k: v for k, v in val_metrics.items() if k != "pred_token_hist"
                },
            }
            save_m111(
                out_dir / "checkpoint_best.pt",
                model,
                book,
                epoch=epoch,
                rho=rho,
                extra={
                    "selection": "val_token_acc",
                    "label": label,
                    "seed": seed,
                    "live_res_cap": float(model.res_cap),
                    "val_metrics": best["val_metrics"],
                },
            )

    write_json(out_dir / "history.json", history)
    best_path = None
    if best["path"] is not None:
        best_path = str(Path(best["path"]).relative_to(ROOT)).replace("\\", "/")
    write_json(
        out_dir / "best.json",
        {
            "epoch": best["epoch"],
            "val_token_acc": best["val_token_acc"],
            "path": best_path,
            "live_res_cap": float(model.res_cap),
            "rho": float(rho),
        },
    )
    best_out = {
        "val_token_acc": best["val_token_acc"],
        "epoch": best["epoch"],
        "path": best_path,
        "val_metrics": best.get("val_metrics"),
    }
    return {
        "history": history,
        "best": best_out,
        "out_dir": str(out_dir).replace("\\", "/"),
        "live_res_cap": float(model.res_cap),
    }


def train_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_dir = OUT / "checkpoints" / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Resume if both best checkpoints already exist (e.g. prior crash after train).
    a_best = seed_dir / "A_rho0.35" / "checkpoint_best.pt"
    b_best = seed_dir / "B_rho0.45" / "checkpoint_best.pt"
    if a_best.is_file() and b_best.is_file() and (seed_dir / "A_rho0.35" / "best.json").is_file():
        print(f"=== D3 seed={seed} reusing existing checkpoints ===", flush=True)
        ba = json.loads((seed_dir / "A_rho0.35" / "best.json").read_text(encoding="utf-8"))
        bb = json.loads((seed_dir / "B_rho0.45" / "best.json").read_text(encoding="utf-8"))
        out = {
            "seed": seed,
            "device": str(device),
            "reused_checkpoints": True,
            "A": {"best": ba, "out_dir": str(seed_dir / "A_rho0.35").replace("\\", "/"), "live_res_cap": 0.35},
            "B": {"best": bb, "out_dir": str(seed_dir / "B_rho0.45").replace("\\", "/"), "live_res_cap": 0.45},
            "assertions": {"A_res_cap": 0.35, "B_res_cap": 0.45, "init_checkpoint_used": False},
        }
        write_json(seed_dir / "seed_summary.json", out)
        return out

    book, _, _ = load_m111_book()
    model_a, model_b, init_sd = build_paired_models(book, device, seed=seed)
    torch.save({"state_dict": init_sd, "seed": seed}, seed_dir / "paired_init.pt")

    train_a = load_split_samples(RHO_A, "train")
    val_a = load_split_samples(RHO_A, "val")
    train_b = load_split_samples(RHO_B, "train")
    val_b = load_split_samples(RHO_B, "val")
    if len(train_a) != len(train_b) or len(val_a) != len(val_b):
        raise RuntimeError("sample count mismatch between rho variants")

    print(
        f"\n=== D3 seed={seed} device={device} train_windows={len(train_a)} val={len(val_a)} ===",
        flush=True,
    )
    res_a = train_one_model(
        model=model_a,
        book=book,
        rho=RHO_A,
        seed=seed,
        label="A_rho0.35",
        train_samples=train_a,
        val_samples=val_a,
        cfg=cfg,
        out_dir=seed_dir / "A_rho0.35",
    )
    res_b = train_one_model(
        model=model_b,
        book=book,
        rho=RHO_B,
        seed=seed,
        label="B_rho0.45",
        train_samples=train_b,
        val_samples=val_b,
        cfg=cfg,
        out_dir=seed_dir / "B_rho0.45",
    )
    out = {
        "seed": seed,
        "device": str(device),
        "n_train_windows": len(train_a),
        "n_val_windows": len(val_a),
        "A": res_a,
        "B": res_b,
        "assertions": {
            "A_res_cap": res_a["live_res_cap"],
            "B_res_cap": res_b["live_res_cap"],
            "init_checkpoint_used": False,
        },
    }
    write_json(seed_dir / "seed_summary.json", out)
    return out
