"""Part C — matched clean vs perturbed augmentation SFT from D4 A_uniform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d9_perturbed_oracle_imitation.io_util import write_json
from experiments.precision.d9_perturbed_oracle_imitation.paths import (
    D2_OUT,
    D4_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    WINDOW,
)
from models.m111_checkpoint import build_m111, load_m111, load_m111_book, save_m111
from training.m111_dataset import build_samples, chunk_episode, collate_m111, load_episode_npz
from training.m111_sft import eval_token_metrics, supervised_loss_m111


def assert_res_cap(model, label: str) -> None:
    if abs(float(model.res_cap) - RHO) > 1e-12:
        raise RuntimeError(f"{label}: res_cap={model.res_cap}")


def _windows_from_npz_dir(npz_paths: list[Path], *, max_steps: int | None = None) -> list[dict]:
    """Build natural 160 windows from collected NPZs; optionally cap total motion steps."""
    samples = []
    steps_used = 0
    for p in npz_paths:
        z = np.load(p, allow_pickle=True)
        # Adapt to load_episode_npz shape via synthetic episode dict
        obs = np.asarray(z["observations"], np.float32)
        prev = np.asarray(z["prev_actions"], np.float32)
        tokens = np.asarray(z["tokens"], np.int64)
        residuals = np.asarray(z["residuals"], np.float32)
        mask = np.asarray(z["loss_mask"], np.bool_) if "loss_mask" in z.files else np.ones(len(tokens), np.bool_)
        n = obs.shape[0]
        ep = {
            "observations": obs,
            "prev_actions": prev,
            "tokens": tokens,
            "residuals": residuals,
            "loss_mask": mask,
        }
        chunks = chunk_episode(ep, window=WINDOW)
        for ch in chunks:
            ch["sample_weight"] = 1.0
            samples.append(ch)
        steps_used += int(np.asarray(z["raw_actions"]).shape[0]) if "raw_actions" in z.files else n
        if max_steps is not None and steps_used >= max_steps:
            break
    return samples


def _mix_samples(base: list[dict], extra: list[dict], *, mix_extra_frac: float = 0.5) -> list[dict]:
    """Return a training list used with uniform epoch shuffle; equal update count via same len."""
    # Keep all base; upsample/downsample extra to target count = len(base) * mix_extra_frac / (1-mix)
    # Simpler: concatenate and train; match lengths by truncating the longer extra set to same n_windows.
    if not extra:
        return list(base)
    # Match number of extra windows between arms externally; here just concat
    out = list(base) + list(extra)
    for s in out:
        s["sample_weight"] = 1.0
    return out


def train_arm(
    *,
    seed: int,
    label: str,
    base_samples: list[dict],
    extra_samples: list[dict],
    val_samples: list[dict],
    cfg: dict,
    init_ckpt: Path,
) -> dict[str, Any]:
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = OUT / "checkpoints" / f"seed_{seed}" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    book, _, _ = load_m111_book()
    model, book2, _ = load_m111(init_ckpt, device)
    book = book2
    assert_res_cap(model, label)
    train_samples = _mix_samples(base_samples, extra_samples)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 3e-4)))
    batch = int(cfg.get("batch_size", 8))
    epochs = int(cfg.get("epochs", 10))
    rng = np.random.default_rng(int(seed) + (0 if "clean" in label else 17))
    history = []
    best = {"val_token_acc": -1.0, "epoch": 0}
    n_updates = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_samples))
        total = 0.0
        seen = 0
        for start in range(0, len(train_samples), batch):
            idxs = order[start : start + batch]
            chunk = [train_samples[int(i)] for i in idxs]
            obs, prev, tokens, residuals, mask, weight = collate_m111(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = supervised_loss_m111(model, obs, prev, tokens, residuals, weight, mask)
            loss.backward()
            opt.step()
            assert_res_cap(model, f"{label}_e{epoch}")
            total += float(loss.detach())
            seen += 1
            n_updates += 1
        val = eval_token_metrics(model, val_samples, device)
        row = {
            "epoch": epoch,
            "train_loss": total / max(1, seen),
            "val_token_acc": val.get("token_acc"),
            "live_res_cap": float(model.res_cap),
        }
        history.append(row)
        print(
            f"D9 {label} seed={seed} epoch={epoch} loss={row['train_loss']:.4f} "
            f"val_acc={row['val_token_acc']:.4f}",
            flush=True,
        )
        save_m111(out_dir / f"checkpoint_epoch_{epoch:04d}.pt", model, book, epoch=epoch, rho=RHO)
        if float(val.get("token_acc") or -1) >= float(best["val_token_acc"]):
            best = {"val_token_acc": float(val["token_acc"]), "epoch": epoch}
            save_m111(
                out_dir / "checkpoint_best.pt",
                model,
                book,
                epoch=epoch,
                rho=RHO,
                extra={"label": label, "seed": seed, "selection": "val_token_acc"},
            )
    write_json(out_dir / "history.json", history)
    write_json(out_dir / "best.json", best)
    return {"best": best, "n_updates": n_updates, "n_train_windows": len(train_samples), "label": label}


def run_training(collection: dict, *, seeds=(20, 21, 22)) -> dict[str, Any]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    base = build_samples(man, split="train", scheme="natural", dataset_root=D2_OUT, window=WINDOW)
    val = build_samples(man, split="val", scheme="natural", dataset_root=D2_OUT, window=WINDOW)

    clean_paths = [OUT / r["npz_relpath"] for r in collection["clean_manifest"]]
    pert_paths = [OUT / r["npz_relpath"] for r in collection["pert_manifest"]]
    clean_extra = _windows_from_npz_dir(clean_paths)
    pert_extra = _windows_from_npz_dir(pert_paths)
    # Match extra window counts
    n_extra = min(len(clean_extra), len(pert_extra))
    clean_extra = clean_extra[:n_extra]
    pert_extra = pert_extra[:n_extra]

    cfg = {"lr": 3e-4, "batch_size": 8, "epochs": 10, "device": "cuda"}
    write_json(
        OUT / "TRAIN_CONFIG.json",
        {
            **cfg,
            "n_base_windows": len(base),
            "n_extra_windows_matched": n_extra,
            "mix": "D2_train_natural + matched_extra",
            "init": "D4 A_uniform checkpoint_best per seed",
            "arms": ["A_clean_aug", "B_perturbed_aug"],
        },
    )

    results = {}
    for seed in seeds:
        init = D4_OUT / "checkpoints" / f"seed_{seed}" / "A_uniform" / "checkpoint_best.pt"
        if not init.is_file():
            raise FileNotFoundError(init)
        print(f"=== D9 train seed={seed} ===", flush=True)
        a = train_arm(
            seed=seed,
            label="A_clean_aug",
            base_samples=base,
            extra_samples=clean_extra,
            val_samples=val,
            cfg=cfg,
            init_ckpt=init,
        )
        b = train_arm(
            seed=seed,
            label="B_perturbed_aug",
            base_samples=base,
            extra_samples=pert_extra,
            val_samples=val,
            cfg=cfg,
            init_ckpt=init,
        )
        if a["n_updates"] != b["n_updates"]:
            raise RuntimeError("update mismatch")
        results[str(seed)] = {"A": a, "B": b, "init": str(init).replace("\\", "/")}
        write_json(OUT / "checkpoints" / f"seed_{seed}" / "seed_summary.json", results[str(seed)])
    write_json(OUT / "TRAIN_RESULTS.json", results)
    return results
