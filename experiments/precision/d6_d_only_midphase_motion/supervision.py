"""Part 2 — Mid-phase motion supervision gaps (rho=0.45)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d6_d_only_midphase_motion.io_util import write_json
from experiments.precision.d6_d_only_midphase_motion.paths import (
    D2_OUT,
    D4_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    SUSTAINED_PHASES,
    WINDOW,
)
from models.m111_checkpoint import HANDOFF, decode_m111_action, load_m111
from training.m111_dataset import chunk_episode, load_episode_npz
from training.skill_aware_action_vocab import DEFAULT_WEIGHTS, weighted_linf


def analyze_supervision() -> dict[str, Any]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    phase_steps = Counter()
    phase_traj = defaultdict(set)
    sustained_steps = transition_adj = 0
    tok_by_phase: dict[str, Counter] = defaultdict(Counter)
    n_windows = n_sustained_windows = 0

    for row in train:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        phases = [str(p) for p in z["phases_coarse"]]
        tokens = np.asarray(z["tokens"], np.int64)
        Tm = int(np.asarray(z["raw_actions"]).shape[0])
        for t in range(Tm):
            ph = phases[t] if t < len(phases) else "?"
            phase_steps[ph] += 1
            phase_traj[ph].add(row["traj_id"])
            tok_by_phase[ph][int(tokens[t])] += 1
            if ph in SUSTAINED_PHASES:
                sustained_steps += 1
        # transition adjacency
        for t in range(1, Tm):
            if phases[t] != phases[t - 1]:
                for u in range(max(0, t - 5), min(Tm, t + 6)):
                    transition_adj += 1  # counted with multiplicity ok for ratio proxy

        ep = load_episode_npz(D2_OUT, row["npz_relpath"])
        chunks = chunk_episode(ep, window=WINDOW)
        n = ep["observations"].shape[0]
        # ranges
        ranges = []
        if n <= WINDOW:
            ranges = [(0, n)]
        else:
            start = 0
            while start < n:
                end = min(start + WINDOW, n)
                if end == n and (end - start) < WINDOW and start > 0:
                    ranges.append((max(0, n - WINDOW), n))
                    break
                ranges.append((start, end))
                if end >= n:
                    break
                start = end
        for (a, b), _ in zip(ranges, chunks):
            n_windows += 1
            phs = phases[a : min(b, Tm)]
            if any(p in SUSTAINED_PHASES for p in phs):
                n_sustained_windows += 1

    # Open-loop errors by phase using D4 A_uniform seed20
    ckpt = D4_OUT / "checkpoints/seed_20/A_uniform/checkpoint_best.pt"
    ol = {}
    if ckpt.is_file():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, book, _ = load_m111(ckpt, device)
        val = [r for r in man["trajectories"] if r["split"] == "val"]
        err_phase = defaultdict(list)
        err_sust = []
        err_trans = []
        model.eval()
        with torch.no_grad():
            for row in val:
                z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
                obs = np.asarray(z["observations"], np.float32)
                prev = np.asarray(z["prev_actions"], np.float32)
                recon = np.asarray(z["recon_actions"], np.float32)
                phases = [str(p) for p in z["phases_coarse"]]
                Tm = recon.shape[0]
                trans = set()
                for t in range(1, Tm):
                    if phases[t] != phases[t - 1]:
                        for u in range(max(0, t - 5), min(Tm, t + 6)):
                            trans.add(u)
                for t in range(Tm):
                    lo = max(0, t + 1 - WINDOW)
                    logits, resid, _ = model(
                        torch.as_tensor(obs[lo : t + 1], device=device),
                        torch.as_tensor(prev[lo : t + 1], device=device),
                    )
                    tok = int(torch.argmax(logits[-1]).item())
                    if tok == HANDOFF:
                        continue
                    r = resid[-1].float().cpu().numpy().astype(np.float32)
                    act = decode_m111_action(book, tok, r, rho=RHO)
                    we = weighted_linf(act, recon[t], DEFAULT_WEIGHTS)
                    ph = phases[t]
                    err_phase[ph].append(we)
                    if t in trans:
                        err_trans.append(we)
                    elif ph in SUSTAINED_PHASES:
                        err_sust.append(we)
        ol = {
            "by_phase_mean_wlinf": {k: float(np.mean(v)) for k, v in err_phase.items()},
            "sustained_mean_wlinf": float(np.mean(err_sust)) if err_sust else None,
            "transition_adj_mean_wlinf": float(np.mean(err_trans)) if err_trans else None,
            "sustained_vs_transition_ratio": (
                float(np.mean(err_sust) / max(1e-9, np.mean(err_trans)))
                if err_sust and err_trans
                else None
            ),
        }

    total = sum(phase_steps.values())
    payload = {
        "rho": RHO,
        "phase_steps": dict(phase_steps),
        "phase_step_frac": {k: v / max(1, total) for k, v in phase_steps.items()},
        "phase_n_traj": {k: len(v) for k, v in phase_traj.items()},
        "sustained_phases": sorted(SUSTAINED_PHASES),
        "sustained_step_frac": sustained_steps / max(1, total),
        "n_windows": n_windows,
        "n_sustained_windows": n_sustained_windows,
        "sustained_window_frac": n_sustained_windows / max(1, n_windows),
        "openloop_d4_A_seed20_val": ol,
        "note": (
            "D4 already oversampled transitions; D6 focuses on sustained active-correction "
            "phases (not transition boundaries)."
        ),
    }
    # Gate: mid-phase errors not much smaller than transitions, or sustained windows dominate
    # but restart will also inform. Soft gate here.
    ratio = (ol or {}).get("sustained_vs_transition_ratio")
    payload["plausible_midphase_bottleneck"] = bool(
        (ratio is not None and ratio >= 0.85)
        or payload["sustained_window_frac"] >= 0.5
    )
    write_json(OUT / "MOTION_SUPERVISION_GAPS.json", payload)
    return payload
