"""Aggregation helpers for D0 reconstruction / paired / horizon reports."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from experiments.precision.d0_m111_oracle_expressivity.m111_codec import dim_names
from experiments.precision.d0_m111_oracle_expressivity.phase_instrumentation import StepLog, StepRecord


def _safe_arr(xs: list[float]) -> np.ndarray:
    return np.asarray(xs, dtype=np.float64) if xs else np.zeros(0, dtype=np.float64)


def records_with_recon(log: StepLog) -> list[StepRecord]:
    return [r for r in log.records if r.recon is not None and r.err is not None]


def reconstruction_summary(logs: list[StepLog]) -> dict[str, Any]:
    dims = dim_names()
    recs: list[StepRecord] = []
    for lg in logs:
        recs.extend(records_with_recon(lg))
    if not recs:
        return {"n_actions": 0}
    err = np.stack([r.err for r in recs], axis=0)
    abs_err = np.abs(err)
    wlinf = np.asarray([r.wlinf for r in recs], float)
    linf = np.asarray([r.linf for r in recs], float)
    outside = np.asarray([bool(r.outside_all_balls) for r in recs], bool)
    sat = np.zeros(7, dtype=np.float64)
    for r in recs:
        for d in r.saturated_dims:
            if d in dims:
                sat[dims.index(d)] += 1
    sat_frac = (sat / max(1, len(recs))).tolist()
    return {
        "n_actions": int(len(recs)),
        "mae_per_dim": {d: float(abs_err[:, i].mean()) for i, d in enumerate(dims)},
        "max_abs_per_dim": {d: float(abs_err[:, i].max()) for i, d in enumerate(dims)},
        "rmse_per_dim": {d: float(np.sqrt((err[:, i] ** 2).mean())) for i, d in enumerate(dims)},
        "mean_linf": float(linf.mean()),
        "max_linf": float(linf.max()),
        "mean_wlinf": float(wlinf.mean()),
        "max_wlinf": float(wlinf.max()),
        "p95_wlinf": float(np.quantile(wlinf, 0.95)),
        "frac_outside_all_balls": float(outside.mean()),
        "n_outside_all_balls": int(outside.sum()),
        "residual_saturation_frac_per_dim": {d: float(sat_frac[i]) for i, d in enumerate(dims)},
        "any_saturation_frac": float(sum(1 for r in recs if r.saturated_dims) / len(recs)),
    }


def per_phase_table(logs: list[StepLog]) -> list[dict[str, Any]]:
    dims = dim_names()
    buckets: dict[str, list[StepRecord]] = defaultdict(list)
    for lg in logs:
        for r in records_with_recon(lg):
            buckets[r.phase_coarse].append(r)
    rows = []
    for phase, recs in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        err = np.stack([r.err for r in recs], axis=0)
        abs_err = np.abs(err)
        wlinf = np.asarray([r.wlinf for r in recs], float)
        outside = sum(1 for r in recs if r.outside_all_balls)
        rows.append(
            {
                "phase": phase,
                "n": int(len(recs)),
                "mae": {d: float(abs_err[:, i].mean()) for i, d in enumerate(dims)},
                "max_abs": {d: float(abs_err[:, i].max()) for i, d in enumerate(dims)},
                "mean_wlinf": float(wlinf.mean()),
                "max_wlinf": float(wlinf.max()),
                "frac_outside": float(outside / len(recs)),
            }
        )
    return rows


def near_transition_errors(logs: list[StepLog], window: int = 5) -> dict[str, Any]:
    """Reconstruction error in ±window steps around coarse phase changes."""
    near: list[float] = []
    far: list[float] = []
    for lg in logs:
        recs = records_with_recon(lg)
        if len(recs) < 2:
            continue
        boundary = np.zeros(len(recs), dtype=bool)
        for i in range(1, len(recs)):
            if recs[i].phase_coarse != recs[i - 1].phase_coarse:
                lo = max(0, i - window)
                hi = min(len(recs), i + window + 1)
                boundary[lo:hi] = True
        for i, r in enumerate(recs):
            (near if boundary[i] else far).append(float(r.wlinf or 0.0))
    return {
        "window": window,
        "n_near": len(near),
        "n_far": len(far),
        "mean_wlinf_near": float(np.mean(near)) if near else None,
        "mean_wlinf_far": float(np.mean(far)) if far else None,
        "max_wlinf_near": float(np.max(near)) if near else None,
        "max_wlinf_far": float(np.max(far)) if far else None,
    }


def sequence_agreement(a: list[str], b: list[str]) -> dict[str, Any]:
    """Coarse phase-sequence comparison (exact + LCS length)."""
    n, m = len(a), len(b)
    # LCS length
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i, j] = dp[i - 1, j - 1] + 1
            else:
                dp[i, j] = max(dp[i - 1, j], dp[i, j - 1])
    lcs = int(dp[n, m])
    return {
        "exact_match": a == b,
        "len_a": n,
        "len_b": m,
        "lcs": lcs,
        "lcs_over_max": float(lcs / max(n, m, 1)),
        "seq_a": a,
        "seq_b": b,
    }


def horizon_stats(n_actions_list: list[int], *, success_mask: list[bool]) -> dict[str, Any]:
    arr = np.asarray(n_actions_list, dtype=np.float64)
    ok = np.asarray(success_mask, dtype=bool)
    succ = arr[ok] if ok.any() else np.zeros(0)
    return {
        "n_traj": int(len(arr)),
        "n_success": int(ok.sum()),
        "frac_gt_80": float((arr > 80).mean()) if len(arr) else None,
        "frac_gt_160": float((arr > 160).mean()) if len(arr) else None,
        "frac_success_gt_80": float((succ > 80).mean()) if len(succ) else None,
        "frac_success_gt_160": float((succ > 160).mean()) if len(succ) else None,
        "n_actions_mean": float(arr.mean()) if len(arr) else None,
        "n_actions_p50": float(np.median(arr)) if len(arr) else None,
        "n_actions_p90": float(np.quantile(arr, 0.9)) if len(arr) else None,
        "n_actions_max": float(arr.max()) if len(arr) else None,
        "success_n_actions_mean": float(succ.mean()) if len(succ) else None,
        "success_n_actions_p50": float(np.median(succ)) if len(succ) else None,
        "success_n_actions_max": float(succ.max()) if len(succ) else None,
    }


def primitive_durations(logs: list[StepLog]) -> list[dict[str, Any]]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for lg in logs:
        if not lg.records:
            continue
        cur = lg.records[0].phase_coarse
        run = 1
        for r in lg.records[1:]:
            if r.phase_coarse == cur:
                run += 1
            else:
                buckets[cur].append(run)
                cur = r.phase_coarse
                run = 1
        buckets[cur].append(run)
    rows = []
    for phase, lens in sorted(buckets.items()):
        a = np.asarray(lens, float)
        rows.append(
            {
                "phase": phase,
                "n_runs": int(len(a)),
                "mean_steps": float(a.mean()),
                "p50_steps": float(np.median(a)),
                "p90_steps": float(np.quantile(a, 0.9)),
                "max_steps": float(a.max()),
                "mean_s": float(a.mean() * 0.02),
                "max_s": float(a.max() * 0.02),
                "frac_runs_gt_80": float((a > 80).mean()),
                "frac_runs_gt_160": float((a > 160).mean()),
            }
        )
    return rows
