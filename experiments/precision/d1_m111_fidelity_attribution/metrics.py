"""Aggregation helpers for D1 reconstruction and intervention outcomes."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import dim_names
from experiments.precision.d1_m111_fidelity_attribution.instrumentation import StepLog

DIMS = dim_names()


def reconstruction_from_logs(logs: Iterable[StepLog]) -> dict[str, Any]:
    abs_errs = []
    wl = []
    outside = []
    sat_any = []
    by_phase: dict[str, list] = defaultdict(list)
    for log in logs:
        for r in log.records:
            if r.err is None:
                continue
            ae = np.abs(np.asarray(r.err, float).reshape(7))
            abs_errs.append(ae)
            wl.append(float(r.wlinf or 0))
            outside.append(bool(r.outside_all_balls))
            sat_any.append(bool(r.saturated_dims))
            by_phase[r.phase_coarse].append((ae, float(r.wlinf or 0), bool(r.outside_all_balls)))
    if not abs_errs:
        return {"n": 0}
    E = np.stack(abs_errs, axis=0)
    out = {
        "n": int(E.shape[0]),
        "mae": {d: float(E[:, i].mean()) for i, d in enumerate(DIMS)},
        "max_abs": {d: float(E[:, i].max()) for i, d in enumerate(DIMS)},
        "mean_wlinf": float(np.mean(wl)),
        "max_wlinf": float(np.max(wl)),
        "frac_outside_all_balls": float(np.mean(outside)),
        "frac_any_sat": float(np.mean(sat_any)),
    }
    phase_rows = []
    for ph, rows in sorted(by_phase.items(), key=lambda kv: -len(kv[1])):
        aes = np.stack([r[0] for r in rows], axis=0)
        phase_rows.append(
            {
                "phase": ph,
                "n": len(rows),
                "mean_wlinf": float(np.mean([r[1] for r in rows])),
                "max_wlinf": float(np.max([r[1] for r in rows])),
                "frac_outside": float(np.mean([r[2] for r in rows])),
                "mae": {d: float(aes[:, i].mean()) for i, d in enumerate(DIMS)},
            }
        )
    out["per_phase"] = phase_rows
    return out


def outcome_row(run, *, family: str | None = None) -> dict[str, Any]:
    return {
        "traj_id": run.traj_id,
        "family": family,
        "policy": run.policy_name,
        "status": run.status,
        "SUCCESS_NEW": int(bool(run.success_new)),
        "SUCCESS_12S": int(bool(run.success_12s)),
        "n_actions": run.n_result_actions,
        "n_step_legal": run.n_actions,
        "e_pos_mm": run.e_pos_mm,
        "dtheta_deg": run.dtheta_deg,
        "contact_loss_events": run.contact_loss_events,
        "failures": "|".join(run.failures or []),
        "handoff_reason": run.handoff_reason,
        "phase_seq": " > ".join(run.phase_seq),
        "n_transitions": len(run.transitions),
        "wall_s": run.wall_s,
        "rho": (run.policy or {}).get("rho"),
    }


def sequence_agreement(a: list[str], b: list[str]) -> dict[str, Any]:
    exact = a == b
    # LCS length
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(m):
            if a[i] == b[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[n][m]
    return {
        "exact_match": int(exact),
        "lcs": lcs,
        "lcs_over_max": float(lcs / max(n, m, 1)),
    }
