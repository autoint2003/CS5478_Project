"""Offline open-loop metrics for D6 A/B on val."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d6_d_only_midphase_motion.io_util import write_json
from experiments.precision.d6_d_only_midphase_motion.paths import (
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    SUSTAINED_PHASES,
    WINDOW,
)
from models.m111_checkpoint import HANDOFF, decode_m111_action, load_m111
from training.skill_aware_action_vocab import ACT_DIMS, DEFAULT_WEIGHTS, weighted_linf


def evaluate_ckpt(ckpt: Path, *, split: str, label: str) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, book, _ = load_m111(ckpt, device)
    if abs(float(model.res_cap) - RHO) > 1e-6:
        raise RuntimeError(f"{label} res_cap={model.res_cap}")
    man = json_man()
    rows = [r for r in man["trajectories"] if r["split"] == split]
    tok_ok = tok_n = 0
    rare_ok = rare_n = 0
    hand_fp = hand_tn = 0
    mae_enc = []
    mae_raw = []
    mid_err = []
    trans_err = []
    by_phase = defaultdict(list)
    all_true = []
    preds = []

    for row in rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        prev = np.asarray(z["prev_actions"], np.float32)
        tokens = np.asarray(z["tokens"], np.int64)
        recon = np.asarray(z["recon_actions"], np.float32)
        raw = np.asarray(z["raw_actions"], np.float32)
        phases = [str(p) for p in z["phases_coarse"]]
        Tm = recon.shape[0]
        n = obs.shape[0]
        tok_p = np.zeros(n, np.int64)
        act_p = np.zeros((n, 7), np.float32)
        model.eval()
        with torch.no_grad():
            for t in range(n):
                lo = max(0, t + 1 - WINDOW)
                logits, resid, _ = model(
                    torch.as_tensor(obs[lo : t + 1], device=device),
                    torch.as_tensor(prev[lo : t + 1], device=device),
                )
                tok = int(torch.argmax(logits[-1]).item())
                tok_p[t] = tok
                if tok != HANDOFF:
                    r = resid[-1].float().cpu().numpy().astype(np.float32)
                    act_p[t] = decode_m111_action(book, tok, r, rho=RHO)
        preds.append((tokens, tok_p, act_p, recon, raw, phases, Tm))
        all_true.extend(int(x) for x in tokens.tolist())

    freq = Counter(all_true)
    med = float(np.median(list(freq.values()))) if freq else 0.0
    rare_set = {t for t, c in freq.items() if c < med and t != HANDOFF}

    for tokens, tok_p, act_p, recon, raw, phases, Tm in preds:
        trans = set()
        for t in range(1, Tm):
            if phases[t] != phases[t - 1]:
                for u in range(max(0, t - 5), min(Tm, t + 6)):
                    trans.add(u)
        for t in range(len(tokens)):
            tok_n += 1
            if tok_p[t] == tokens[t]:
                tok_ok += 1
            gt = int(tokens[t])
            if gt in rare_set:
                rare_n += 1
                if tok_p[t] == gt:
                    rare_ok += 1
            if gt != HANDOFF and tok_p[t] == HANDOFF:
                hand_fp += 1
            if gt != HANDOFF and tok_p[t] != HANDOFF:
                hand_tn += 1
        for t in range(Tm):
            mae_enc.append(np.abs(act_p[t] - recon[t]))
            mae_raw.append(np.abs(act_p[t] - raw[t]))
            we = weighted_linf(act_p[t], recon[t], DEFAULT_WEIGHTS)
            by_phase[phases[t]].append(we)
            if t in trans:
                trans_err.append(we)
            elif phases[t] in SUSTAINED_PHASES:
                mid_err.append(we)

    E = np.stack(mae_enc) if mae_enc else np.zeros((0, 7))
    R = np.stack(mae_raw) if mae_raw else np.zeros((0, 7))
    return {
        "label": label,
        "live_res_cap": float(model.res_cap),
        "token_acc": tok_ok / max(1, tok_n),
        "rare_token_recall": rare_ok / max(1, rare_n),
        "handoff_fp_rate": hand_fp / max(1, hand_fp + hand_tn),
        "mean_mae_vs_encoded": float(E.mean()) if len(E) else None,
        "mean_mae_vs_raw": float(R.mean()) if len(R) else None,
        "mae_vs_encoded": {d: float(E[:, i].mean()) for i, d in enumerate(ACT_DIMS)} if len(E) else {},
        "grip_mae_enc": float(E[:, 6].mean()) if len(E) else None,
        "vy_mae_enc": float(E[:, 1].mean()) if len(E) else None,
        "midphase_wlinf": float(np.mean(mid_err)) if mid_err else None,
        "transition_wlinf": float(np.mean(trans_err)) if trans_err else None,
        "per_phase_wlinf": {k: float(np.mean(v)) for k, v in by_phase.items()},
    }


def json_man():
    import json

    return json.loads(MANIFEST_045.read_text(encoding="utf-8"))


def run_openloop_seed(seed: int, split: str = "val") -> dict[str, Any]:
    seed_dir = OUT / "checkpoints" / f"seed_{seed}"
    a = evaluate_ckpt(seed_dir / "A_uniform" / "checkpoint_best.pt", split=split, label=f"A_{seed}")
    b = evaluate_ckpt(seed_dir / "B_midphase" / "checkpoint_best.pt", split=split, label=f"B_{seed}")
    payload = {"seed": seed, "split": split, "A": a, "B": b}
    write_json(OUT / "openloop" / f"seed_{seed}_{split}.json", payload)
    return payload
