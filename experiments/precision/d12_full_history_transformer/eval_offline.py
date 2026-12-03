"""Part D — offline metrics on val trajectories."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch

from experiments.precision.d12_full_history_transformer.dataset import (
    build_context_samples,
    collate_long,
    load_ep,
)
from experiments.precision.d12_full_history_transformer.io_util import write_json
from experiments.precision.d12_full_history_transformer.paths import (
    CTX_A,
    CTX_B,
    CTX_FULL_CAP,
    MANIFEST_045,
    OUT,
    RHO,
)
from experiments.precision.d12_full_history_transformer.train import load_d12_m111
from models.m111_checkpoint import HANDOFF
import json


@torch.no_grad()
def eval_model(model, samples, device, max_pos, batch=4) -> dict[str, Any]:
    model.eval()
    correct = total = 0
    rare_ok = rare_n = 0
    hand_fp = hand_n = 0
    resid_err = []
    phase_err = defaultdict(lambda: [0, 0])
    # rare tokens: appear <1% in val
    all_tok = []
    for s in samples:
        all_tok.extend([int(x) for x in s["tokens"]])
    counts = Counter(all_tok)
    thr = max(1, int(0.01 * len(all_tok)))
    rare = {t for t, c in counts.items() if c <= thr and t != HANDOFF}

    for start in range(0, len(samples), batch):
        chunk = samples[start : start + batch]
        obs, prev, tokens, residuals, mask, _ = collate_long(chunk, device, max_pos=max_pos)
        logits, pred_res, _ = model(obs, prev)
        pred = torch.argmax(logits, dim=-1)
        for i, s in enumerate(chunk):
            active = mask[i]
            t_true = tokens[i][active]
            t_pred = pred[i][active]
            correct += int((t_true == t_pred).sum())
            total += int(active.sum())
            # residual on motion
            motion = active & (tokens[i] != HANDOFF)
            if bool(motion.any()):
                resid_err.append(
                    float(((pred_res[i][motion] - residuals[i][motion]) ** 2).mean().item())
                )
            # handoff FP: predict H when true not H
            for tt, pp in zip(t_true.tolist(), t_pred.tolist()):
                if pp == HANDOFF and tt != HANDOFF:
                    hand_fp += 1
                if tt != HANDOFF:
                    hand_n += 1
                if tt in rare:
                    rare_n += 1
                    rare_ok += int(tt == pp)
            # phase-conditional
            phases = s.get("phases_coarse") or ["?"] * int(active.sum())
            idx = 0
            for j in range(len(active)):
                if not bool(active[j]):
                    continue
                ph = phases[j] if j < len(phases) else "?"
                phase_err[ph][1] += 1
                phase_err[ph][0] += int(int(t_pred[idx]) == int(t_true[idx]))
                idx += 1
    return {
        "token_acc": float(correct / max(1, total)),
        "n_steps": total,
        "rare_token_recall": float(rare_ok / max(1, rare_n)),
        "mean_resid_mse": float(np.mean(resid_err)) if resid_err else None,
        "handoff_fp_rate_on_motion": float(hand_fp / max(1, hand_n)),
        "phase_acc": {k: float(v[0] / max(1, v[1])) for k, v in phase_err.items()},
    }


def run_offline(seeds=(20, 21, 22)) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = (
        ("A_ctx160", CTX_A, False),
        ("B_ctx640", CTX_B, False),
        ("C_full", CTX_FULL_CAP, True),
    )
    out = {}
    for seed in seeds:
        out[str(seed)] = {}
        for label, max_pos, full in arms:
            ckpt = OUT / "checkpoints" / f"seed_{seed}" / label / "checkpoint_best.pt"
            if not ckpt.is_file():
                out[str(seed)][label] = {"missing": True}
                continue
            model, _ = load_d12_m111(ckpt, device, max_pos=max_pos)
            if abs(float(model.res_cap) - RHO) > 1e-6:
                raise RuntimeError(f"res_cap {model.res_cap}")
            val = build_context_samples(
                split="val", context=max_pos if not full else CTX_FULL_CAP, full_episode=full
            )
            # also train-set memorization probe (small)
            train = build_context_samples(
                split="train", context=max_pos if not full else CTX_FULL_CAP, full_episode=full
            )
            metrics_val = eval_model(model, val, device, max_pos, batch=1 if full else 4)
            metrics_train = eval_model(
                model, train[: min(24, len(train))], device, max_pos, batch=1 if full else 4
            )
            out[str(seed)][label] = {"val": metrics_val, "train_subset": metrics_train}
            print(
                f"[D12 OL] seed={seed} {label} val_acc={metrics_val['token_acc']:.4f}",
                flush=True,
            )
    write_json(OUT / "OFFLINE_METRICS.json", out)
    return out
