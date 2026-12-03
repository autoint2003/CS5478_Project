"""Open-loop metrics for D4 A/B checkpoints (rho=0.45)."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d4_d_only_transition_sampling.io_util import write_json
from experiments.precision.d4_d_only_transition_sampling.paths import (
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    TRANSITION_RADIUS,
    WINDOW,
)
from models.m111_checkpoint import HANDOFF, decode_m111_action, load_m111
from training.skill_aware_action_vocab import ACT_DIMS, DEFAULT_WEIGHTS, weighted_linf


def _phases_transitions(phases, n):
    trans = []
    prev = None
    for t in range(n):
        ph = str(phases[t]) if t < len(phases) else "?"
        if prev is not None and ph != prev:
            trans.append(t)
        prev = ph
    return trans


def evaluate_ckpt(ckpt: Path, *, split: str, label: str) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, book, _ = load_m111(ckpt, device)
    live = float(model.res_cap)
    if abs(live - RHO) > 1e-6:
        raise RuntimeError(f"{label}: res_cap={live} != {RHO}")
    man = json_load_manifest()
    rows = [r for r in man["trajectories"] if r["split"] == split]

    tok_ok = tok_n = 0
    rare_ok = rare_n = 0
    near_err, steady_err = [], []
    mae_enc = []
    pred_hist: Counter = Counter()
    true_hist: Counter = Counter()
    # rare = tokens below median on this split's true hist (computed in second pass)
    all_true = []

    preds = []
    for row in rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        prev = np.asarray(z["prev_actions"], np.float32)
        tokens = np.asarray(z["tokens"], np.int64)
        recon = np.asarray(z["recon_actions"], np.float32)
        phases = list(z["phases_coarse"]) if "phases_coarse" in z.files else ["?"] * len(tokens)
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
                r = resid[-1].float().cpu().numpy().astype(np.float32)
                if tok != HANDOFF:
                    act_p[t] = decode_m111_action(book, tok, r, rho=RHO)
        preds.append((row, tokens, tok_p, act_p, recon, phases, Tm))
        all_true.extend(int(x) for x in tokens.tolist())

    freq = Counter(all_true)
    med = float(np.median(list(freq.values()))) if freq else 0.0
    rare_set = {t for t, c in freq.items() if c < med and t != HANDOFF}

    for row, tokens, tok_p, act_p, recon, phases, Tm in preds:
        trans = _phases_transitions(phases, Tm)
        near = np.zeros(Tm, dtype=bool)
        for t0 in trans:
            near[max(0, t0 - TRANSITION_RADIUS) : min(Tm, t0 + TRANSITION_RADIUS + 1)] = True
        for t in range(len(tokens)):
            tok_n += 1
            pred_hist[int(tok_p[t])] += 1
            true_hist[int(tokens[t])] += 1
            if tok_p[t] == tokens[t]:
                tok_ok += 1
            gt = int(tokens[t])
            if gt in rare_set:
                rare_n += 1
                if tok_p[t] == gt:
                    rare_ok += 1
        for t in range(Tm):
            e = np.abs(act_p[t] - recon[t])
            mae_enc.append(e)
            we = weighted_linf(act_p[t], recon[t], DEFAULT_WEIGHTS)
            if near[t]:
                near_err.append(we)
            else:
                steady_err.append(we)

    E = np.stack(mae_enc) if mae_enc else np.zeros((0, 7))
    return {
        "label": label,
        "rho": RHO,
        "split": split,
        "ckpt": str(ckpt).replace("\\", "/"),
        "live_res_cap": live,
        "token_acc": tok_ok / max(1, tok_n),
        "rare_token_recall": rare_ok / max(1, rare_n),
        "n_rare": rare_n,
        "mean_mae_vs_encoded": float(E.mean()) if len(E) else None,
        "mae_vs_encoded": {d: float(E[:, i].mean()) for i, d in enumerate(ACT_DIMS)} if len(E) else {},
        "near_transition_wlinf": float(np.mean(near_err)) if near_err else None,
        "steady_wlinf": float(np.mean(steady_err)) if steady_err else None,
        "pred_top15": dict(pred_hist.most_common(15)),
        "true_top15": dict(true_hist.most_common(15)),
    }


def json_load_manifest():
    import json

    return json.loads(MANIFEST_045.read_text(encoding="utf-8"))


def run_openloop_seed(seed: int, split: str = "val") -> dict[str, Any]:
    seed_dir = OUT / "checkpoints" / f"seed_{seed}"
    a = evaluate_ckpt(seed_dir / "A_uniform" / "checkpoint_best.pt", split=split, label=f"A_seed{seed}")
    b = evaluate_ckpt(seed_dir / "B_transition" / "checkpoint_best.pt", split=split, label=f"B_seed{seed}")
    payload = {"seed": seed, "split": split, "A": a, "B": b}
    write_json(OUT / "openloop" / f"seed_{seed}_{split}.json", payload)
    return payload
