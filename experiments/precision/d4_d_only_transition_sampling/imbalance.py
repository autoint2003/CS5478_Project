"""Part 2 — Supervision imbalance on D2 rho=0.45 corpus (+ D3 open-loop errors)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d4_d_only_transition_sampling.io_util import write_json
from experiments.precision.d4_d_only_transition_sampling.paths import (
    D2_OUT,
    D3_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    TRANSITION_RADIUS,
    WINDOW,
)
from models.m111_checkpoint import HANDOFF, decode_m111_action, load_m111
from training.skill_aware_action_vocab import DEFAULT_WEIGHTS, weighted_linf


def _phase_transitions(phases: list[str]) -> list[int]:
    """Indices t where phases[t] != phases[t-1]."""
    out = []
    prev = None
    for t, ph in enumerate(phases):
        if prev is not None and str(ph) != str(prev):
            out.append(t)
        prev = ph
    return out


def _near_transition_mask(n: int, transitions: list[int], radius: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for t in transitions:
        lo = max(0, t - radius)
        hi = min(n, t + radius + 1)
        m[lo:hi] = True
    return m


def analyze_corpus() -> dict[str, Any]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    rows = man["trajectories"]
    tok_freq: Counter = Counter()
    tok_freq_by_fam: dict[str, Counter] = defaultdict(Counter)
    phase_trans_by_fam: dict[str, int] = defaultdict(int)
    near_steps = steady_steps = 0
    near_by_fam = defaultdict(int)
    steady_by_fam = defaultdict(int)
    direction_changes = 0  # sign flips of dominant translational cmd
    n_traj = 0
    window_stats = {"n_windows": 0, "n_transition_windows": 0, "n_steady_windows": 0}

    for row in rows:
        if row["split"] != "train":
            continue
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        tokens = np.asarray(z["tokens"], np.int64)
        raw = np.asarray(z["raw_actions"], np.float32)
        phases = list(z["phases_coarse"]) if "phases_coarse" in z.files else ["?"] * len(tokens)
        fam = row.get("family") or "OTHER"
        n_traj += 1
        Tm = raw.shape[0]
        for t in range(len(tokens)):
            tok_freq[int(tokens[t])] += 1
            tok_freq_by_fam[fam][int(tokens[t])] += 1
        trans = _phase_transitions(phases[:Tm])
        phase_trans_by_fam[fam] += len(trans)
        near = _near_transition_mask(Tm, trans, TRANSITION_RADIUS)
        near_steps += int(near.sum())
        steady_steps += int((~near).sum())
        near_by_fam[fam] += int(near.sum())
        steady_by_fam[fam] += int((~near).sum())
        # Correction-direction changes: sign flip of (vx,vz) dominant axis
        for t in range(1, Tm):
            a0, a1 = raw[t - 1], raw[t]
            # use vz and wx as common correction channels
            for i in (0, 2, 3):  # vx, vz, wx
                if abs(a0[i]) > 0.05 and abs(a1[i]) > 0.05 and np.sign(a0[i]) != np.sign(a1[i]):
                    direction_changes += 1
                    break
        # Windows (same chunking as SFT)
        n = len(tokens)
        starts = list(range(0, n, WINDOW))
        if not starts:
            starts = [0]
        for s0 in starts:
            s1 = min(n, s0 + WINDOW)
            if s1 == n and (s1 - s0) < WINDOW and s0 > 0:
                s0 = max(0, n - WINDOW)
            ph = phases[s0:s1]
            tr = _phase_transitions(ph)
            window_stats["n_windows"] += 1
            if tr:
                window_stats["n_transition_windows"] += 1
            else:
                window_stats["n_steady_windows"] += 1

    # Rare tokens: bottom 50% by frequency among tokens that appear
    appearing = sorted(tok_freq.items(), key=lambda kv: kv[1])
    if appearing:
        median_f = float(np.median([c for _, c in appearing]))
    else:
        median_f = 0.0
    rare_tokens = [t for t, c in appearing if c < median_f and t != HANDOFF]

    return {
        "rho": RHO,
        "split": "train",
        "n_traj": n_traj,
        "token_freq_top30": dict(tok_freq.most_common(30)),
        "token_freq_all": {str(k): int(v) for k, v in sorted(tok_freq.items())},
        "n_unique_tokens": len(tok_freq),
        "handoff_count": int(tok_freq.get(HANDOFF, 0)),
        "median_token_freq": median_f,
        "rare_tokens_lt_median": rare_tokens,
        "n_rare_tokens": len(rare_tokens),
        "phase_transitions_by_family": dict(phase_trans_by_fam),
        "near_transition_steps": near_steps,
        "steady_steps": steady_steps,
        "near_frac": near_steps / max(1, near_steps + steady_steps),
        "near_by_family": dict(near_by_fam),
        "steady_by_family": dict(steady_by_fam),
        "direction_sign_flips": direction_changes,
        "window_stats": window_stats,
        "transition_window_frac": window_stats["n_transition_windows"]
        / max(1, window_stats["n_windows"]),
    }


def analyze_openloop_errors(seed: int = 20) -> dict[str, Any]:
    """Per-token / near-transition errors using D3 B checkpoint on val."""
    ckpt = D3_OUT / "checkpoints" / f"seed_{seed}" / "B_rho0.45" / "checkpoint_best.pt"
    if not ckpt.is_file():
        return {"error": f"missing {ckpt}"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, book, _ = load_m111(ckpt, device)
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    rows = [r for r in man["trajectories"] if r["split"] == "val"]

    per_tok = defaultdict(lambda: {"n": 0, "correct": 0, "wlinf_enc": []})
    near_err, steady_err = [], []
    by_fam = defaultdict(lambda: {"near": [], "steady": [], "tok_ok": 0, "tok_n": 0})

    for row in rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        prev = np.asarray(z["prev_actions"], np.float32)
        tokens = np.asarray(z["tokens"], np.int64)
        recon = np.asarray(z["recon_actions"], np.float32)
        phases = list(z["phases_coarse"]) if "phases_coarse" in z.files else ["?"] * len(tokens)
        fam = row.get("family") or "OTHER"
        Tm = recon.shape[0]
        trans = _phase_transitions(phases[:Tm])
        near = _near_transition_mask(Tm, trans, TRANSITION_RADIUS)

        n = obs.shape[0]
        tok_p = np.zeros(n, np.int64)
        act_p = np.zeros((n, 7), np.float32)
        model.eval()
        with torch.no_grad():
            for t in range(n):
                lo = max(0, t + 1 - WINDOW)
                o = torch.as_tensor(obs[lo : t + 1], device=device)
                p = torch.as_tensor(prev[lo : t + 1], device=device)
                logits, resid, _ = model(o, p)
                tok = int(torch.argmax(logits[-1]).item())
                tok_p[t] = tok
                r = resid[-1].float().cpu().numpy().astype(np.float32)
                if tok != HANDOFF:
                    act_p[t] = decode_m111_action(book, tok, r, rho=RHO)

        for t in range(len(tokens)):
            gt = int(tokens[t])
            per_tok[gt]["n"] += 1
            if int(tok_p[t]) == gt:
                per_tok[gt]["correct"] += 1
            by_fam[fam]["tok_n"] += 1
            if int(tok_p[t]) == gt:
                by_fam[fam]["tok_ok"] += 1
        for t in range(Tm):
            we = weighted_linf(act_p[t], recon[t], DEFAULT_WEIGHTS)
            gt = int(tokens[t])
            per_tok[gt]["wlinf_enc"].append(we)
            if near[t]:
                near_err.append(we)
                by_fam[fam]["near"].append(we)
            else:
                steady_err.append(we)
                by_fam[fam]["steady"].append(we)

    per_token_tbl = []
    for tok, st in sorted(per_tok.items(), key=lambda kv: -kv[1]["n"]):
        per_token_tbl.append(
            {
                "token": int(tok),
                "n": st["n"],
                "acc": st["correct"] / max(1, st["n"]),
                "mean_wlinf_vs_enc": float(np.mean(st["wlinf_enc"])) if st["wlinf_enc"] else None,
                "is_handoff": tok == HANDOFF,
            }
        )

    rare = [r for r in per_token_tbl if r["n"] < float(np.median([x["n"] for x in per_token_tbl]))]
    common = [r for r in per_token_tbl if r["n"] >= float(np.median([x["n"] for x in per_token_tbl]))]

    return {
        "seed": seed,
        "split": "val",
        "ckpt": str(ckpt).replace("\\", "/"),
        "near_transition_mean_wlinf": float(np.mean(near_err)) if near_err else None,
        "steady_mean_wlinf": float(np.mean(steady_err)) if steady_err else None,
        "near_over_steady_ratio": (
            float(np.mean(near_err) / max(1e-9, np.mean(steady_err)))
            if near_err and steady_err
            else None
        ),
        "rare_token_mean_acc": float(np.mean([r["acc"] for r in rare])) if rare else None,
        "common_token_mean_acc": float(np.mean([r["acc"] for r in common])) if common else None,
        "per_token": per_token_tbl,
        "per_family": {
            fam: {
                "token_acc": st["tok_ok"] / max(1, st["tok_n"]),
                "near_wlinf": float(np.mean(st["near"])) if st["near"] else None,
                "steady_wlinf": float(np.mean(st["steady"])) if st["steady"] else None,
            }
            for fam, st in by_fam.items()
        },
        "plausible_transition_bottleneck": (
            bool(near_err)
            and bool(steady_err)
            and float(np.mean(near_err)) > 1.15 * float(np.mean(steady_err))
        ),
    }


def run_imbalance() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = analyze_corpus()
    openloop = analyze_openloop_errors(20)
    # Decision gate for Part 3
    proceed = bool(openloop.get("plausible_transition_bottleneck")) or (
        corpus.get("transition_window_frac", 1.0) < 0.35
        and corpus.get("near_frac", 1.0) < 0.25
    )
    payload = {
        "corpus": corpus,
        "openloop_d3_B_seed20_val": openloop,
        "proceed_to_transition_sft": proceed,
        "decision_note": (
            "Proceed: near-transition open-loop error exceeds steady-state and/or "
            "transition windows are a minority of training windows — "
            "transition-aware sampling is a plausible single-factor intervention."
            if proceed
            else "Insufficient evidence that transition under-sampling is the bottleneck; stop before new training."
        ),
    }
    write_json(OUT / "TRAINING_IMBALANCE.json", payload)
    return payload
