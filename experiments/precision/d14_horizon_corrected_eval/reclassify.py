"""Post-hoc reclassification + contact-survival analysis (no new rollouts).

The rollout-time `termination_category` labelled every budget-exhausted run as
`A_horizon_censored`. Recorded final states show all such runs had already lost
bilateral contact (final e_pos in the metres range), so that label was wrong as
a *cause*. This module relabels from stored fields only; the original label is
kept as `rollout_time_category`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from experiments.precision.d14_horizon_corrected_eval.io_util import write_csv, write_json
from experiments.precision.d14_horizon_corrected_eval.paths import (
    CHECKPOINT_HORIZONS,
    D12_HORIZON,
    OUT,
)


def reclassify_row(r: dict) -> str:
    if int(r.get("SUCCESS_NEW") or 0):
        return "G_success"
    if r.get("terminal_reason") == "policy_handoff":
        return "B_premature_HANDOFF"
    lost = r.get("first_contact_instability_t") is not None or not r.get("final_bilateral")
    if lost:
        # Contact lost and never recovered by end of horizon; object left grasp
        return "E_contact_loss_unrecovered"
    # Contact retained to horizon without success/HANDOFF => genuinely horizon-censored
    return "A_horizon_censored_in_contact"


def reclassify(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        r2 = dict(r)
        r2["rollout_time_category"] = r.get("termination_category")
        r2["termination_category"] = reclassify_row(r)
        out.append(r2)
    return out


def _contact_survival(rows: list[dict]) -> dict[str, Any]:
    """Fraction still in bilateral contact at each horizon (from stored checkpoints)."""
    by_model: dict[str, list] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    out = {}
    for model, rs in sorted(by_model.items()):
        per_seed = defaultdict(list)
        for r in rs:
            per_seed[r["seed"]].append(r)
        block = {}
        for H in CHECKPOINT_HORIZONS:
            key = f"H{H}"
            rates = []
            for seed, srs in sorted(per_seed.items()):
                rates.append(
                    float(
                        np.mean(
                            [
                                1.0
                                if (r.get("checkpoints", {}).get(key) or {}).get("bilateral")
                                else 0.0
                                for r in srs
                            ]
                        )
                    )
                )
            block[key] = {
                "mean_over_seeds": float(np.mean(rates)),
                "std_over_seeds": float(np.std(rates)),
                "seed_rates": rates,
            }
        t_lost = [
            r["first_contact_instability_t"]
            for r in rs
            if r.get("first_contact_instability_t") is not None
        ]
        block["first_contact_loss_t"] = {
            "n": len(t_lost),
            "n_runs": len(rs),
            "median": float(np.median(t_lost)) if t_lost else None,
            "q25": float(np.percentile(t_lost, 25)) if t_lost else None,
            "q75": float(np.percentile(t_lost, 75)) if t_lost else None,
            "frac_lost_before_800": float(np.mean([t < D12_HORIZON for t in t_lost])) if t_lost else None,
            "frac_lost_after_800": float(np.mean([t >= D12_HORIZON for t in t_lost])) if t_lost else None,
        }
        out[model] = block
    return out


def run_reclassification() -> dict[str, Any]:
    rows = json.loads((OUT / "CORRECTED_AUTONOMOUS_RESULTS.json").read_text(encoding="utf-8"))
    rr = reclassify(rows)
    write_json(OUT / "CORRECTED_AUTONOMOUS_RESULTS_RECLASSIFIED.json", rr)
    write_csv(OUT / "CORRECTED_AUTONOMOUS_RESULTS_RECLASSIFIED.csv", rr)

    cats = Counter(r["termination_category"] for r in rr)
    old = Counter(r["rollout_time_category"] for r in rr)
    per_model = {}
    for m in sorted({r["model"] for r in rr}):
        per_model[m] = dict(Counter(r["termination_category"] for r in rr if r["model"] == m))
    # Which IC families / ICs begin geometrically ready (entry state)
    entry_ready = [
        {
            "traj_id": r["traj_id"],
            "model": r["model"],
            "seed": r["seed"],
            "first_geometrically_ready_t": r["first_geometrically_ready_t"],
            "entry_dtheta_deg": r["entry_dtheta_deg"],
            "entry_e_pos_mm": r["entry_e_pos_mm"],
            "final_dtheta_deg": r["final_dtheta_deg"],
            "final_bilateral": r["final_bilateral"],
        }
        for r in rr
        if r.get("ever_geom_ready")
    ]
    survival = _contact_survival(rr)
    n_end_in_contact = sum(1 for r in rr if r.get("final_bilateral"))
    out = {
        "reclassified_categories": dict(cats),
        "rollout_time_categories_superseded": dict(old),
        "per_model_reclassified": per_model,
        "n_rollouts": len(rr),
        "n_ending_in_contact": n_end_in_contact,
        "n_truly_horizon_censored_in_contact": cats.get("A_horizon_censored_in_contact", 0),
        "contact_survival": survival,
        "geom_ready_rollouts": entry_ready,
        "note": (
            "Redundancy: first_significant_physical_divergence, first_incorrect_correction_direction "
            "and first_irreversible_control_failure share the same trigger family "
            "(contact loss with large error), so they coincide in time. They are not "
            "independent causal labels. No hidden FSM labels were used."
        ),
    }
    write_json(OUT / "RECLASSIFIED_FAILURE_SUMMARY.json", out)
    return out
