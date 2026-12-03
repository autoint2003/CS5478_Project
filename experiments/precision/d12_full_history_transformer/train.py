"""Part C — matched context-length ablation SFT from scratch."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d12_full_history_transformer.dataset import (
    build_context_samples,
    collate_long,
)
from experiments.precision.d12_full_history_transformer.io_util import write_json
from experiments.precision.d12_full_history_transformer.model import (
    build_long_m111,
    pos_param_count,
)
from experiments.precision.d12_full_history_transformer.paths import (
    BATCH_A,
    BATCH_B,
    BATCH_C,
    CTX_A,
    CTX_B,
    CTX_FULL_CAP,
    EPOCHS,
    LR,
    MATCHED_UPDATES,
    OUT,
    RHO,
    SEEDS,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, load_m111_book, save_m111


def supervised_loss(model, obs, prev, tokens, residuals, weight, mask):
    logits, pred, _ = model(obs, prev)
    if logits.shape[-1] != LOGIT_K:
        raise RuntimeError(f"logits {logits.shape[-1]}")
    per_token = []
    per_resid = []
    for index in range(logits.shape[0]):
        active = mask[index]
        if not bool(active.any()):
            per_token.append(logits.new_zeros(()))
            per_resid.append(logits.new_zeros(()))
            continue
        per_token.append(F.cross_entropy(logits[index][active], tokens[index][active]))
        motion = active & (tokens[index] != HANDOFF)
        if bool(motion.any()):
            per_resid.append(((pred[index][motion] - residuals[index][motion]) ** 2).mean())
        else:
            per_resid.append(pred.new_zeros(()))
    token_vec = torch.stack(per_token)
    resid_vec = torch.stack(per_resid)
    w = weight.reshape(-1).to(device=logits.device, dtype=logits.dtype)
    loss = (w * (token_vec + resid_vec)).mean()
    return loss, float(token_vec.mean().detach()), float(resid_vec.mean().detach())


@torch.no_grad()
def eval_acc(model, samples, device, max_pos, batch, max_batches=40):
    model.eval()
    correct = total = 0
    n_b = 0
    for start in range(0, len(samples), batch):
        if n_b >= max_batches:
            break
        chunk = samples[start : start + batch]
        obs, prev, tokens, residuals, mask, _w = collate_long(chunk, device, max_pos=max_pos)
        logits, _, _ = model(obs, prev)
        pred = torch.argmax(logits, dim=-1)
        for i in range(len(chunk)):
            active = mask[i]
            correct += int((pred[i][active] == tokens[i][active]).sum())
            total += int(active.sum())
        n_b += 1
    return {"token_acc": float(correct / max(1, total)), "n_steps": total}


def train_arm(
    *,
    seed: int,
    label: str,
    train_samples: list[dict],
    val_samples: list[dict],
    max_pos: int,
    batch: int,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    book, _, _ = load_m111_book()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_long_m111(book, device, rho=RHO, max_pos=max_pos)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    out_dir = OUT / "checkpoints" / f"seed_{seed}" / label
    out_dir.mkdir(parents=True, exist_ok=True)

    n_params = sum(p.numel() for p in model.parameters())
    pos_params = pos_param_count(max_pos)
    history = []
    best = {"val_token_acc": -1.0, "epoch": 0}
    n_updates = 0
    supervised_tokens = 0
    t0 = time.time()
    rng = np.random.default_rng(seed)

    epoch = 0
    while n_updates < MATCHED_UPDATES and epoch < EPOCHS:
        epoch += 1
        model.train()
        order = rng.permutation(len(train_samples))
        total_loss = 0.0
        seen = 0
        for start in range(0, len(train_samples), batch):
            if n_updates >= MATCHED_UPDATES:
                break
            idxs = order[start : start + batch]
            chunk = [train_samples[int(i)] for i in idxs]
            obs, prev, tokens, residuals, mask, weight = collate_long(
                chunk, device, max_pos=max_pos
            )
            opt.zero_grad(set_to_none=True)
            loss, _, _ = supervised_loss(model, obs, prev, tokens, residuals, weight, mask)
            loss.backward()
            opt.step()
            if abs(float(model.res_cap) - RHO) > 1e-6:
                raise RuntimeError(f"res_cap drifted {model.res_cap}")
            total_loss += float(loss.detach())
            seen += 1
            n_updates += 1
            supervised_tokens += int(mask.sum().item())
        val = eval_acc(model, val_samples, device, max_pos, batch=min(batch, 4))
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, seen),
            "val_token_acc": val["token_acc"],
            "n_updates": n_updates,
        }
        history.append(row)
        print(
            f"D12 {label} seed={seed} ep={epoch} loss={row['train_loss']:.4f} "
            f"val={row['val_token_acc']:.4f} updates={n_updates}",
            flush=True,
        )
        save_m111(
            out_dir / f"checkpoint_epoch_{epoch:04d}.pt",
            model,
            book,
            epoch=epoch,
            rho=RHO,
            extra={"label": label, "max_pos": max_pos, "d12": True},
        )
        if val["token_acc"] >= best["val_token_acc"]:
            best = {"val_token_acc": val["token_acc"], "epoch": epoch}
            save_m111(
                out_dir / "checkpoint_best.pt",
                model,
                book,
                epoch=epoch,
                rho=RHO,
                extra={"label": label, "max_pos": max_pos, "d12": True, "seed": seed},
            )

    elapsed = time.time() - t0
    summary = {
        "label": label,
        "seed": seed,
        "max_pos": max_pos,
        "n_params": n_params,
        "pos_embedding_params": pos_params,
        "n_train_samples": len(train_samples),
        "n_val_samples": len(val_samples),
        "batch": batch,
        "n_updates": n_updates,
        "supervised_tokens": supervised_tokens,
        "elapsed_sec": elapsed,
        "best": best,
        "history": history,
        "device": str(device),
    }
    write_json(out_dir / "train_summary.json", summary)
    return summary


def load_d12_m111(path, device, max_pos: int):
    """Load LongContextPolicy from D12 checkpoint."""
    book, _, _ = load_m111_book()
    model = build_long_m111(book, device, rho=RHO, max_pos=max_pos)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    # pos key may differ in size from default Policy — load carefully
    state = saved["model"]
    model_sd = model.state_dict()
    filtered = {}
    for k, v in state.items():
        if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape):
            filtered[k] = v
        elif k == "pos.weight" and v.shape[0] <= model_sd[k].shape[0]:
            # copy into prefix
            w = model_sd[k].clone()
            w[: v.shape[0]] = v
            filtered[k] = w
    model.load_state_dict({**model_sd, **filtered}, strict=False)
    if abs(float(model.res_cap) - RHO) > 1e-6:
        model.res_cap = RHO
    return model, book


def run_training(seeds=SEEDS) -> dict[str, Any]:
    print("[D12] building samples…", flush=True)
    train_a = build_context_samples(split="train", context=CTX_A)
    val_a = build_context_samples(split="val", context=CTX_A)
    train_b = build_context_samples(split="train", context=CTX_B)
    val_b = build_context_samples(split="val", context=CTX_B)
    train_c = build_context_samples(split="train", context=CTX_FULL_CAP, full_episode=True)
    val_c = build_context_samples(split="val", context=CTX_FULL_CAP, full_episode=True)

    # Target distribution note: all arms supervise every timestep of each episode
    # (via window cover or full sequence). Report sample counts.
    write_json(
        OUT / "TRAIN_CONFIG.json",
        {
            "rho": RHO,
            "epochs_cap": EPOCHS,
            "matched_updates": MATCHED_UPDATES,
            "lr": LR,
            "arms": {
                "A_ctx160": {"max_pos": CTX_A, "batch": BATCH_A, "n_train": len(train_a)},
                "B_ctx640": {"max_pos": CTX_B, "batch": BATCH_B, "n_train": len(train_b)},
                "C_full": {
                    "max_pos": CTX_FULL_CAP,
                    "batch": BATCH_C,
                    "n_train": len(train_c),
                    "pos_params": pos_param_count(CTX_FULL_CAP),
                    "pos_params_A": pos_param_count(CTX_A),
                    "pos_param_delta_C_minus_A": pos_param_count(CTX_FULL_CAP)
                    - pos_param_count(CTX_A),
                },
            },
            "architecture": "2 layers, 4 heads, d=64, M111+HANDOFF",
            "from_scratch": True,
        },
    )

    results = {}
    for seed in seeds:
        print(f"=== D12 train seed={seed} ===", flush=True)
        a = train_arm(
            seed=seed,
            label="A_ctx160",
            train_samples=train_a,
            val_samples=val_a,
            max_pos=CTX_A,
            batch=BATCH_A,
        )
        b = train_arm(
            seed=seed,
            label="B_ctx640",
            train_samples=train_b,
            val_samples=val_b,
            max_pos=CTX_B,
            batch=BATCH_B,
        )
        try:
            c = train_arm(
                seed=seed,
                label="C_full",
                train_samples=train_c,
                val_samples=val_c,
                max_pos=CTX_FULL_CAP,
                batch=BATCH_C,
            )
        except RuntimeError as exc:
            c = {"label": "C_full", "error": str(exc), "infeasible": True}
            write_json(OUT / "checkpoints" / f"seed_{seed}" / "C_full_FAILED.json", c)
            print(f"[D12] C_full failed seed={seed}: {exc}", flush=True)
        results[str(seed)] = {"A": a, "B": b, "C": c}
        write_json(OUT / "checkpoints" / f"seed_{seed}" / "seed_summary.json", results[str(seed)])
    write_json(OUT / "TRAIN_RESULTS.json", results)
    return results
