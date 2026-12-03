"""Part G — Paired factorial contrasts (B-A, C-A, D-B, D-C) across seeds & donors."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from experiments.precision.d17_goal_conditioned_feedback.part_e_closed_loop import ARM_NAMES
from experiments.precision.d17_goal_conditioned_feedback.paths import D17_OUT, SEEDS


def _paired_stats(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    diffs = np.array([a - b for a, b in zip(vals_a, vals_b)], dtype=float)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    se = float(sd / np.sqrt(len(diffs))) if len(diffs) > 0 else 0.0
    return {
        "n": int(len(diffs)),
        "mean_diff": mean,
        "sd": sd,
        "se": se,
        "diffs": diffs.tolist(),
    }


def run_part_g() -> dict[str, Any]:
    cl = json.loads((D17_OUT / "closed_loop_metrics.json").read_text(encoding="utf-8"))
    off = json.loads((D17_OUT / "offline_metrics.json").read_text(encoding="utf-8"))

    e1 = cl["e1_slip_long_horizon"]
    e3 = cl["e3_return_down_full"]
    by_seed_crit = cl["by_arm_seed"]
    by_donor_crit = cl["by_arm_donor"]
    donors = sorted(by_donor_crit[ARM_NAMES["A"]].keys())

    contrasts = (("B-A", "B", "A"), ("C-A", "C", "A"), ("D-B", "D", "B"), ("D-C", "D", "C"))
    out: dict[str, Any] = {"contrasts_by_seed": {}, "contrasts_by_donor": {}, "per_donor_arm_table": {}}

    for cname, c1, c2 in contrasts:
        a1, a2 = ARM_NAMES[c1], ARM_NAMES[c2]
        out["contrasts_by_seed"][cname] = {
            "macro_critical_useful_H160": _paired_stats(
                [by_seed_crit[a1][str(s)]["H160_critical_macro_useful"] for s in SEEDS],
                [by_seed_crit[a2][str(s)]["H160_critical_macro_useful"] for s in SEEDS],
            ),
            "macro_critical_useful_strict": _paired_stats(
                [by_seed_crit[a1][str(s)]["strict_within_critical_macro_useful"] for s in SEEDS],
                [by_seed_crit[a2][str(s)]["strict_within_critical_macro_useful"] for s in SEEDS],
            ),
            "macro_critical_bilateral_H160": _paired_stats(
                [by_seed_crit[a1][str(s)]["H160_critical_macro_bilateral"] for s in SEEDS],
                [by_seed_crit[a2][str(s)]["H160_critical_macro_bilateral"] for s in SEEDS],
            ),
            "slip_goal_completion": _paired_stats(
                [e1["by_arm_seed"][a1][str(s)]["goal_completion_bilateral_rate"] for s in SEEDS],
                [e1["by_arm_seed"][a2][str(s)]["goal_completion_bilateral_rate"] for s in SEEDS],
            ),
            "slip_v_along_mm_s": _paired_stats(
                [e1["by_arm_seed"][a1][str(s)]["v_along_mean_mm_s"] for s in SEEDS],
                [e1["by_arm_seed"][a2][str(s)]["v_along_mean_mm_s"] for s in SEEDS],
            ),
            "return_down_reversal_rate": _paired_stats(
                [e3["by_arm_seed"][a1][str(s)]["reversal_frac"] for s in SEEDS],
                [e3["by_arm_seed"][a2][str(s)]["reversal_frac"] for s in SEEDS],
            ),
            "return_down_completion_160": _paired_stats(
                [e3["by_arm_seed"][a1][str(s)]["completion_160_frac"] for s in SEEDS],
                [e3["by_arm_seed"][a2][str(s)]["completion_160_frac"] for s in SEEDS],
            ),
            "offline_macro_crit_tok_acc": off["paired_contrasts"][cname]["macro_critical"]["tok_acc"],
        }

        out["contrasts_by_donor"][cname] = {
            "macro_critical_useful_H160": _paired_stats(
                [by_donor_crit[a1][d]["H160_critical_macro_useful"] for d in donors],
                [by_donor_crit[a2][d]["H160_critical_macro_useful"] for d in donors],
            ),
            "macro_critical_bilateral_H160": _paired_stats(
                [by_donor_crit[a1][d]["H160_critical_macro_bilateral"] for d in donors],
                [by_donor_crit[a2][d]["H160_critical_macro_bilateral"] for d in donors],
            ),
            "slip_goal_completion": _paired_stats(
                [e1["by_arm_donor"][a1][d]["goal_completion_bilateral_rate"] for d in donors],
                [e1["by_arm_donor"][a2][d]["goal_completion_bilateral_rate"] for d in donors],
            ),
            "return_down_reversal_rate": _paired_stats(
                [e3["by_arm_donor"][a1][d]["reversal_frac"] for d in donors],
                [e3["by_arm_donor"][a2][d]["reversal_frac"] for d in donors],
            ),
            "return_down_completion_160": _paired_stats(
                [e3["by_arm_donor"][a1][d]["completion_160_frac"] for d in donors],
                [e3["by_arm_donor"][a2][d]["completion_160_frac"] for d in donors],
            ),
        }

    for d in donors:
        out["per_donor_arm_table"][d] = {}
        for code, arm_name in ARM_NAMES.items():
            out["per_donor_arm_table"][d][code] = {
                "macro_crit_useful_H160": by_donor_crit[arm_name][d]["H160_critical_macro_useful"],
                "macro_crit_bilateral_H160": by_donor_crit[arm_name][d]["H160_critical_macro_bilateral"],
                "slip_goal_completion": e1["by_arm_donor"][arm_name][d]["goal_completion_bilateral_rate"],
                "slip_v_along_mm_s": e1["by_arm_donor"][arm_name][d]["v_along_mean_mm_s"],
                "return_down_rev": e3["by_arm_donor"][arm_name][d]["reversal_frac"],
                "return_down_comp160": e3["by_arm_donor"][arm_name][d]["completion_160_frac"],
            }

    (D17_OUT / "factorial_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Part G] wrote factorial_summary.json")
    return out


if __name__ == "__main__":
    run_part_g()
