"""Part A3 / C1–C2 — physical-state and temporal-history coverage."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d10_targeted_perturbation.io_util import write_json
from experiments.precision.d10_targeted_perturbation.paths import OUT


def _load_vecs(rel: str) -> np.ndarray:
    z = np.load(OUT / rel, allow_pickle=True)
    return np.asarray(z["phys_vecs"], np.float64)


def _load_acts(rel: str) -> np.ndarray:
    z = np.load(OUT / rel, allow_pickle=True)
    if "actions" not in z.files:
        return np.zeros((0, 7), np.float64)
    return np.asarray(z["actions"], np.float64)


def _nn_dists(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if len(query) == 0:
        return np.zeros(0)
    if len(ref) == 0:
        return np.full(len(query), np.inf)
    # chunked for memory
    out = np.empty(len(query), np.float64)
    bs = 256
    for i in range(0, len(query), bs):
        q = query[i : i + bs]
        # (bq, 1, d) - (1, nr, d)
        d2 = np.sum((q[:, None, :] - ref[None, :, :]) ** 2, axis=-1)
        out[i : i + bs] = np.sqrt(np.min(d2, axis=1))
    return out


def _traj_level_nn(
    learner_npz_by_traj: dict[str, list[str]],
    expert_npz_by_traj: dict[str, str],
) -> dict[str, Any]:
    """Per-trajectory median NN distance; bootstrap over trajectories (not steps)."""
    medians = []
    uncovered = []  # trajs with median NN > threshold
    thr = 0.35  # normalized phys units
    per_traj = {}
    for tid, lpaths in learner_npz_by_traj.items():
        q_parts = [_load_vecs(p) for p in lpaths]
        q = np.concatenate(q_parts, axis=0) if q_parts else np.zeros((0, 9))
        # subsample learner steps to reduce autocorrelation inflation
        if len(q) > 80:
            idx = np.linspace(0, len(q) - 1, 80).astype(int)
            q = q[idx]
        eref = expert_npz_by_traj.get(tid)
        if eref is None:
            # pool all expert if no matched IC
            refs = [_load_vecs(p) for p in expert_npz_by_traj.values()]
            ref = np.concatenate(refs, axis=0) if refs else np.zeros((0, 9))
        else:
            ref = _load_vecs(eref)
            if len(ref) > 200:
                idx = np.linspace(0, len(ref) - 1, 200).astype(int)
                ref = ref[idx]
        d = _nn_dists(q, ref)
        med = float(np.median(d)) if len(d) else float("nan")
        frac_far = float(np.mean(d > thr)) if len(d) else float("nan")
        per_traj[tid] = {"median_nn": med, "frac_far": frac_far, "n_q": int(len(d))}
        if np.isfinite(med):
            medians.append(med)
        if np.isfinite(frac_far) and frac_far > 0.4:
            uncovered.append(tid)
    medians = np.asarray(medians, float)
    # trajectory-level bootstrap CI
    rng = np.random.default_rng(0)
    boots = []
    if len(medians):
        for _ in range(200):
            sample = rng.choice(medians, size=len(medians), replace=True)
            boots.append(float(np.mean(sample)))
    return {
        "mean_traj_median_nn": float(np.mean(medians)) if len(medians) else None,
        "ci95": (
            [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            if boots
            else None
        ),
        "n_traj": len(medians),
        "n_uncovered_traj": len(uncovered),
        "uncovered_traj_ids": uncovered,
        "per_traj": per_traj,
        "far_threshold": thr,
    }


def _action_hist_similarity(
    learner_npz_by_traj: dict[str, list[str]],
    expert_npz_by_traj: dict[str, str],
    hist: int = 8,
) -> dict[str, Any]:
    """Compare recent action-history windows (mean abs diff of last-h mean vectors)."""
    dists = []
    unsupported = []
    for tid, lpaths in learner_npz_by_traj.items():
        l_hists = []
        for p in lpaths:
            a = _load_acts(p)
            if len(a) >= hist:
                l_hists.append(a[-hist:].mean(axis=0))
        if not l_hists:
            continue
        eref = expert_npz_by_traj.get(tid)
        if eref is None:
            continue
        ea = _load_acts(eref)
        if len(ea) < hist:
            continue
        # expert sliding means every 10 steps
        e_hists = []
        for i in range(hist - 1, len(ea), 10):
            e_hists.append(ea[i - hist + 1 : i + 1].mean(axis=0))
        e_hists = np.stack(e_hists, axis=0)
        for lh in l_hists:
            d = np.linalg.norm(e_hists - lh[None, :], axis=1)
            md = float(np.min(d))
            dists.append(md)
            if md > 0.15:  # action units
                unsupported.append(tid)
    return {
        "mean_min_action_hist_l2": float(np.mean(dists)) if dists else None,
        "frac_unsupported": float(len(set(unsupported)) / max(1, len(learner_npz_by_traj))),
        "n_pairs": len(dists),
        "note": (
            "Physical-state NN ≠ action-history coverage; "
            "learner action histories may remain unsupported."
        ),
    }


def compare_coverage(
    learner_rows: list[dict],
    expert_banks: dict[str, dict],
) -> dict[str, Any]:
    # Build learner npz map: traj -> list of norm-only npzs
    learner_map: dict[str, list[str]] = defaultdict(list)
    for r in learner_rows:
        if r.get("suppress_handoff"):
            continue
        learner_map[r["traj_id"]].append(r["npz_relpath"])

    out = {"physical": {}, "temporal_history": {}, "note": (
        "State-distribution similarity is diagnostic; not DAgger-equivalent coverage."
    )}
    for label, bank in expert_banks.items():
        emap = {r["traj_id"]: r["npz_relpath"] for r in bank["rows"]}
        out["physical"][label] = _traj_level_nn(learner_map, emap)
        out["temporal_history"][label] = _action_hist_similarity(learner_map, emap)
    # relative improvement targeted vs d9
    if "d9" in out["physical"] and "targeted" in out["physical"]:
        a = out["physical"]["d9"].get("mean_traj_median_nn")
        b = out["physical"]["targeted"].get("mean_traj_median_nn")
        out["phys_improvement_d9_to_targeted"] = None if a is None or b is None else float(a - b)
        out["uncovered_reduction"] = (
            out["physical"]["d9"]["n_uncovered_traj"] - out["physical"]["targeted"]["n_uncovered_traj"]
        )
    write_json(OUT / "COVERAGE_COMPARISON.json", out)
    return out
