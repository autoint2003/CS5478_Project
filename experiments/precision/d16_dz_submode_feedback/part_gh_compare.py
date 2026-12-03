"""Parts G & H — Factorial Contrasts, Statistical Comparison, and Decision Gates.

Consumes:
  - OFFLINE_SUBMODE_METRICS.json
  - LOCAL_CLOSED_LOOP_METRICS.json (and part_e_shards for per-donor/per-episode exact pairing)
  - BRAKE_REGRIP_ANALYSIS.json
  - SLIP_DUALLOOP_ANALYSIS.json
  - RETURN_DOWN_ANALYSIS.json
  - HYBRID_FEEDBACK_INTERVENTION.json (and part_f_shards)

Produces:
  - FACTORIAL_COMPARISON.json
  - GO_NO_GO.json
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from experiments.precision.d16_dz_submode_feedback.io_util import write_json
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import (
    ARM_SPECS,
    CRITICAL_CONDITIONS,
    OUT_SHARDS,
    read_json,
)
from experiments.precision.d16_dz_submode_feedback.part_f_hybrid import (
    PART_F_SHARDS,
    VALIDATED_CONDITIONS,
)
from experiments.precision.d16_dz_submode_feedback.paths import D16_OUT, SEEDS

ARMS_4 = ("ArmA_Baseline", "ArmB_SubmodeCond", "ArmC_ObsOnly", "ArmD_SubmodeObsOnly")

# Primary strict/representative horizon per critical condition (never pooling nested horizons!)
PRIMARY_CRITICAL_HORIZON = {
    "pre_slip_hold_entry": "10",         # exact segment end (rem=10)
    "slip_dualloop_entry": "160",        # within-submode long slip (rem=123..527)
    "contact_brake_regrip_entry": "34",  # exact segment end (rem=34)
    "return_DOWN_entry": "160",          # within-submode tilt-return (rem=633..730)
    "return_DOWN_late": "160",           # within-submode late return (rem=180..230)
}


def _contrasts(vals: dict[str, float]) -> dict[str, float]:
    a = float(vals["ArmA_Baseline"])
    b = float(vals["ArmB_SubmodeCond"])
    c = float(vals["ArmC_ObsOnly"])
    d = float(vals["ArmD_SubmodeObsOnly"])
    ba = b - a
    ca = c - a
    db = d - b
    dc = d - c
    return {
        "A": a,
        "B": b,
        "C": c,
        "D": d,
        "B_minus_A": ba,
        "C_minus_A": ca,
        "D_minus_B": db,
        "D_minus_C": dc,
        "interaction_DC_minus_BA": dc - ba,
    }


def _paired_stats(xs: list[float]) -> dict[str, Any]:
    arr = np.asarray(xs, float)
    n = int(len(arr))
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std_ddof1": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_unit": [float(x) for x in arr],
        "n_positive": int(np.sum(arr > 1e-9)),
        "n_negative": int(np.sum(arr < -1e-9)),
    }


def _contrast_across_units(unit_maps: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Given {unit_id: {ArmA: v, ...}}, compute exact paired contrasts across independent units."""
    units = sorted(unit_maps.keys())
    per_unit = {u: _contrasts(unit_maps[u]) for u in units}
    keys = ("A", "B", "C", "D", "B_minus_A", "C_minus_A", "D_minus_B", "D_minus_C", "interaction_DC_minus_BA")
    agg = {k: _paired_stats([per_unit[u][k] for u in units]) for k in keys}
    return {"units": units, "summary": agg, "per_unit": per_unit}


def run_part_gh() -> None:
    off = read_json(D16_OUT / "OFFLINE_SUBMODE_METRICS.json")
    loc = read_json(D16_OUT / "LOCAL_CLOSED_LOOP_METRICS.json")
    brk = read_json(D16_OUT / "BRAKE_REGRIP_ANALYSIS.json")
    slp = read_json(D16_OUT / "SLIP_DUALLOOP_ANALYSIS.json")
    ret = read_json(D16_OUT / "RETURN_DOWN_ANALYSIS.json")
    hyb = read_json(D16_OUT / "HYBRID_FEEDBACK_INTERVENTION.json")

    # Load raw Part E seed shards so donor/seed/condition contrasts are computed from exact matched runs
    e_rows: list[dict[str, Any]] = []
    for sd in SEEDS:
        sb = read_json(OUT_SHARDS / f"rollouts_seed_{sd}.json")
        e_rows.extend([r for r in sb["rollouts"] if not r["data_limited"]])

    # Re-apply hold stillness normalization from trace (matching aggregate_part_e)
    for r in e_rows:
        if r["submode"] in ("pre_slip_hold", "exit_hold", "exit_settle"):
            tr = r["trace"]
            for h_str, ev in r["by_horizon"].items():
                H = int(h_str)
                if H < len(tr["vr"]):
                    fn_arr = tr["fn"][: H + 1]
                    dx_arr = tr["dx"][: H + 1]
                    fn_ok = float(fn_arr[-1]) >= 6.0 and float(min(fn_arr)) >= 2.0
                    still_ok = (
                        abs(tr["dz"][H] - tr["dz"][0]) <= 2.0
                        and abs(tr["al"][H] - tr["al"][0]) <= 10.0
                        and float(tr["vr"][H]) <= 0.05
                    )
                    dx_drift = max(abs(x - dx_arr[0]) for x in dx_arr)
                    ev["useful_local_control"] = bool(
                        ev["strict_bilateral_survival"]
                        and fn_ok
                        and still_ok
                        and ev["dtheta_growth_deg"] <= 3.0
                        and dx_drift <= 3.0
                    )

    donors = sorted({r["donor_id"] for r in e_rows})

    # 1. Primary Critical Endpoint: macro-averaged across the 5 critical conditions at exact/primary within-submode horizon
    # Unit = Donor (n=5) AND Unit = Seed (n=3)
    donor_crit_useful: dict[str, dict[str, float]] = {d: {} for d in donors}
    donor_crit_bil: dict[str, dict[str, float]] = {d: {} for d in donors}
    for d in donors:
        for arm in ARMS_4:
            u_vals, b_vals = [], []
            for cond, h_str in PRIMARY_CRITICAL_HORIZON.items():
                sub = [r["by_horizon"][h_str] for r in e_rows if r["donor_id"] == d and r["arm"] == arm and r["condition"] == cond]
                u_vals.append(float(np.mean([x["useful_local_control"] for x in sub])))
                b_vals.append(float(np.mean([x["strict_bilateral_survival"] for x in sub])))
            donor_crit_useful[d][arm] = float(np.mean(u_vals))
            donor_crit_bil[d][arm] = float(np.mean(b_vals))

    seed_crit_useful: dict[str, dict[str, float]] = {str(sd): {} for sd in SEEDS}
    seed_crit_bil: dict[str, dict[str, float]] = {str(sd): {} for sd in SEEDS}
    for sd in SEEDS:
        for arm in ARMS_4:
            u_vals, b_vals = [], []
            for cond, h_str in PRIMARY_CRITICAL_HORIZON.items():
                sub = [r["by_horizon"][h_str] for r in e_rows if r["seed"] == sd and r["arm"] == arm and r["condition"] == cond]
                u_vals.append(float(np.mean([x["useful_local_control"] for x in sub])))
                b_vals.append(float(np.mean([x["strict_bilateral_survival"] for x in sub])))
            seed_crit_useful[str(sd)][arm] = float(np.mean(u_vals))
            seed_crit_bil[str(sd)][arm] = float(np.mean(b_vals))

    # Fixed common horizon H=40 and H=160 across critical conditions (per-donor & per-seed)
    by_fixed_horizon = {}
    for h_str in ("10", "20", "40", "80", "160"):
        dm_u = {d: {} for d in donors}
        dm_b = {d: {} for d in donors}
        for d in donors:
            for arm in ARMS_4:
                dm_u[d][arm] = float(np.mean([
                    np.mean([r["by_horizon"][h_str]["useful_local_control"] for r in e_rows if r["donor_id"] == d and r["arm"] == arm and r["condition"] == c])
                    for c in CRITICAL_CONDITIONS
                ]))
                dm_b[d][arm] = float(np.mean([
                    np.mean([r["by_horizon"][h_str]["strict_bilateral_survival"] for r in e_rows if r["donor_id"] == d and r["arm"] == arm and r["condition"] == c])
                    for c in CRITICAL_CONDITIONS
                ]))
        by_fixed_horizon[h_str] = {
            "useful_local_control_by_donor": _contrast_across_units(dm_u),
            "bilateral_survival_by_donor": _contrast_across_units(dm_b),
        }

    # 2. Per-Condition Donor-Level Contrasts (no mixing of distinct conditions or nested horizons)
    per_cond_donor: dict[str, Any] = {}
    for cond in sorted({r["condition"] for r in e_rows}):
        h_str = PRIMARY_CRITICAL_HORIZON.get(cond, "10" if cond == "pre_slip_hold_entry" else ("24" if cond == "exit_hold_entry" else ("18" if cond == "exit_settle_entry" else "160")))
        # Check availability across all rows of this condition
        if not all(h_str in r["by_horizon"] for r in e_rows if r["condition"] == cond):
            h_str = "10"
        dm_u = {d: {} for d in donors}
        dm_b = {d: {} for d in donors}
        for d in donors:
            for arm in ARMS_4:
                sub = [r["by_horizon"][h_str] for r in e_rows if r["donor_id"] == d and r["arm"] == arm and r["condition"] == cond]
                dm_u[d][arm] = float(np.mean([x["useful_local_control"] for x in sub]))
                dm_b[d][arm] = float(np.mean([x["strict_bilateral_survival"] for x in sub]))
        per_cond_donor[cond] = {
            "horizon": int(h_str),
            "useful_local_control_by_donor": _contrast_across_units(dm_u),
            "bilateral_survival_by_donor": _contrast_across_units(dm_b),
        }

    # 3. Secondary physical endpoints (donor-paired from E3/E4/E5)
    # Braking: contact_brake_regrip useful_H34, grip_mean_34, overshoot, persistent_neg_grip
    brk_donor_useful = {d: {arm: brk["by_arm_donor"][arm][d]["useful_local_control_H34"] for arm in ARMS_4} for d in donors}
    brk_donor_over = {d: {arm: brk["by_arm_donor"][arm][d]["overshoot_past_entry_target_mean_mm"] for arm in ARMS_4} for d in donors}
    brk_donor_neg029 = {d: {arm: brk["by_arm_donor"][arm][d]["persistent_neg_grip_signature_frac"] for arm in ARMS_4} for d in donors}

    # Slip: fn_osc, dz_red_H80, hold_like_frac
    slp_donor_osc = {d: {arm: slp["by_arm_donor"][arm][d]["fn_oscillation_step_amp_N"] for arm in ARMS_4} for d in donors}
    slp_donor_dz80 = {d: {arm: slp["by_arm_donor"][arm][d]["dz_reduction_H80_mm"] for arm in ARMS_4} for d in donors}
    slp_donor_hold = {d: {arm: slp["by_arm_donor"][arm][d]["hold_like_behavior_frac"] for arm in ARMS_4} for d in donors}

    # Return DOWN: reversal_frac, rebound, useful
    ret_donor_useful = {d: {arm: ret["by_arm_donor"][arm][d]["useful_local_control_rate"] for arm in ARMS_4} for d in donors}
    ret_donor_rev = {d: {arm: ret["by_arm_donor"][arm][d]["reversal_frac"] for arm in ARMS_4} for d in donors}

    # 4. Offline macro-critical vs step-weighted contrasts (per seed, n=3)
    arm_short = {"ArmA_Baseline": "A", "ArmB_SubmodeCond": "B", "ArmC_ObsOnly": "C", "ArmD_SubmodeObsOnly": "D"}
    u16 = off["by_update"]["1600"]
    off_seed_step_acc = {str(sd): {} for sd in SEEDS}
    off_seed_crit_acc = {str(sd): {} for sd in SEEDS}
    off_seed_crit_grip = {str(sd): {} for sd in SEEDS}
    for i, sd in enumerate(SEEDS):
        for arm_full, sh in arm_short.items():
            off_seed_step_acc[str(sd)][arm_full] = u16[sh]["step_weighted_overall"]["tok_acc"]["per_seed"][i]
            off_seed_crit_acc[str(sd)][arm_full] = float(np.mean([
                u16[sh]["per_submode"][sm]["tok_acc"]["per_seed"][i]
                for sm in ("pre_slip_hold", "slip_dualloop", "contact_brake_regrip", "return_DOWN")
            ]))
            off_seed_crit_grip[str(sd)][arm_full] = float(np.mean([
                u16[sh]["per_submode"][sm]["grip_mae"]["per_seed"][i]
                for sm in ("pre_slip_hold", "slip_dualloop", "contact_brake_regrip", "return_DOWN")
            ]))

    # 5. Hybrid Feedback Causal Isolation Contrasts (F1 - F0, F2 - F0, F2 - F1, F1_m111 - F0, F2_m111 - F0)
    f_rows = []
    for sd in SEEDS:
        sb = read_json(PART_F_SHARDS / f"hybrid_seed_{sd}.json")
        f_rows.extend([r for r in sb["rows"] if r["arm"] in ARMS_4])

    hybrid_contrasts: dict[str, Any] = {}
    for arm in ARMS_4:
        donor_f = {}
        for d in donors:
            u_by_var = {}
            for var in ("F0", "F1", "F2", "F1_m111", "F2_m111"):
                u_by_var[var] = float(np.mean([
                    np.mean([r["useful_local_control"] for r in f_rows if r["arm"] == arm and r["donor_id"] == d and r["condition"] == c and r["variant"] == var])
                    for c in VALIDATED_CONDITIONS
                ]))
            donor_f[d] = {
                **u_by_var,
                "F1_minus_F0": u_by_var["F1"] - u_by_var["F0"],
                "F2_minus_F0": u_by_var["F2"] - u_by_var["F0"],
                "F2_minus_F1": u_by_var["F2"] - u_by_var["F1"],
                "F1m111_minus_F0": u_by_var["F1_m111"] - u_by_var["F0"],
                "F2m111_minus_F0": u_by_var["F2_m111"] - u_by_var["F0"],
            }
        hybrid_contrasts[arm] = {
            "macro_4_domains": hyb["macro_summary_4_validated_domains"][arm],
            "by_donor_useful_local_control": {
                k: _paired_stats([donor_f[d][k] for d in donors])
                for k in ("F0", "F1", "F2", "F1_m111", "F2_m111", "F1_minus_F0", "F2_minus_F0", "F2_minus_F1", "F1m111_minus_F0", "F2m111_minus_F0")
            },
            "per_donor": donor_f,
        }

    factorial = {
        "statistical_design": {
            "primary_unit_of_analysis": "Donor (n=5 independent validation donors; within-donor episodes & 3 seeds collapsed before paired contrast)",
            "seed_unit": "Random seed (n=3 matched initialization/training seeds: 20, 21, 22)",
            "critical_primary_horizons": PRIMARY_CRITICAL_HORIZON,
            "nested_horizons_separated": True,
            "macro_critical_separated_from_step_weighted_offline": True,
        },
        "primary_endpoint_critical_useful_local_control": {
            "by_donor_n5": _contrast_across_units(donor_crit_useful),
            "by_seed_n3": _contrast_across_units(seed_crit_useful),
        },
        "primary_endpoint_critical_bilateral_survival": {
            "by_donor_n5": _contrast_across_units(donor_crit_bil),
            "by_seed_n3": _contrast_across_units(seed_crit_bil),
        },
        "critical_macro_by_fixed_horizon": by_fixed_horizon,
        "per_condition_by_donor": per_cond_donor,
        "secondary_endpoints_by_donor": {
            "brake_regrip_useful_H34": _contrast_across_units(brk_donor_useful),
            "brake_regrip_overshoot_mm": _contrast_across_units(brk_donor_over),
            "brake_regrip_persistent_neg_grip_frac": _contrast_across_units(brk_donor_neg029),
            "slip_dualloop_fn_step_osc_N": _contrast_across_units(slp_donor_osc),
            "slip_dualloop_dz_reduction_H80_mm": _contrast_across_units(slp_donor_dz80),
            "slip_dualloop_hold_like_frac": _contrast_across_units(slp_donor_hold),
            "return_DOWN_useful": _contrast_across_units(ret_donor_useful),
            "return_DOWN_reversal_frac": _contrast_across_units(ret_donor_rev),
        },
        "offline_metrics_contrasts_by_seed": {
            "step_weighted_tok_acc": _contrast_across_units(off_seed_step_acc),
            "macro_critical_tok_acc": _contrast_across_units(off_seed_crit_acc),
            "macro_critical_grip_mae": _contrast_across_units(off_seed_crit_grip),
        },
        "hybrid_feedback_contrasts": hybrid_contrasts,
    }
    write_json(D16_OUT / "FACTORIAL_COMPARISON.json", factorial)

    # Part H — Decision Gates evaluation strictly from quantitative results
    prim = factorial["primary_endpoint_critical_useful_local_control"]["by_donor_n5"]["summary"]
    ba = prim["B_minus_A"]["mean"]
    dc = prim["D_minus_C"]["mean"]
    ca = prim["C_minus_A"]["mean"]
    db = prim["D_minus_B"]["mean"]
    inter = prim["interaction_DC_minus_BA"]["mean"]
    means = {k: prim[k]["mean"] for k in ("A", "B", "C", "D")}

    # Check hybrid rescue across arms
    f0_best = max(hybrid_contrasts[a]["by_donor_useful_local_control"]["F0"]["mean"] for a in ARMS_4)
    f1_best = max(hybrid_contrasts[a]["by_donor_useful_local_control"]["F1"]["mean"] for a in ARMS_4)
    f2_best = max(hybrid_contrasts[a]["by_donor_useful_local_control"]["F2"]["mean"] for a in ARMS_4)
    f1_gain_b = hybrid_contrasts["ArmB_SubmodeCond"]["by_donor_useful_local_control"]["F1_minus_F0"]["mean"]
    f2_gain_b = hybrid_contrasts["ArmB_SubmodeCond"]["by_donor_useful_local_control"]["F2_minus_F0"]["mean"]
    f2_gain_a = hybrid_contrasts["ArmA_Baseline"]["by_donor_useful_local_control"]["F2_minus_F0"]["mean"]
    f2_gain_d = hybrid_contrasts["ArmD_SubmodeObsOnly"]["by_donor_useful_local_control"]["F2_minus_F0"]["mean"]

    outcome_a = bool(ba >= 0.08 or dc >= 0.08)
    outcome_b = bool(ca >= 0.05 or db >= 0.05)
    outcome_c = bool(outcome_a and outcome_b and means["D"] >= max(means["A"], means["B"], means["C"]) - 0.02)
    outcome_d = bool(max(f1_gain_b, f2_gain_b, f2_gain_a, f2_gain_d) >= 0.15 or f2_best >= 0.70)
    outcome_e = bool(max(means.values()) < 0.35 and f2_best < 0.50)

    active_outcomes = []
    if outcome_a:
        active_outcomes.append("Outcome_A_SubmodeConditioningHelps")
    if outcome_b:
        active_outcomes.append("Outcome_B_RemovingActionHistoryHelps")
    if outcome_c:
        active_outcomes.append("Outcome_C_BothInterventionsHelp")
    if outcome_d:
        active_outcomes.append("Outcome_D_HybridFeedbackRescuesControl")
    if outcome_e:
        active_outcomes.append("Outcome_E_NoneHelp")

    go_no_go = {
        "evaluated_gates": {
            "Outcome_A_SubmodeConditioningHelps": outcome_a,
            "Outcome_B_RemovingActionHistoryHelps": outcome_b,
            "Outcome_C_BothInterventionsHelp": outcome_c,
            "Outcome_D_HybridFeedbackRescuesControl": outcome_d,
            "Outcome_E_NoneHelp": outcome_e,
        },
        "active_outcomes": active_outcomes,
        "key_evidence": {
            "critical_macro_useful_control_means": means,
            "contrasts_donor_n5": {"B_minus_A": ba, "C_minus_A": ca, "D_minus_B": db, "D_minus_C": dc, "interaction": inter},
            "hybrid_4domain_useful_means": {
                a: {
                    v: hybrid_contrasts[a]["by_donor_useful_local_control"][v]["mean"]
                    for v in ("F0", "F1", "F2", "F1_m111", "F2_m111")
                }
                for a in ARMS_4
            },
            "brake_regrip_useful_H34": {a: brk["by_arm"][a]["useful_local_control_H34"] for a in ARMS_4},
            "brake_regrip_neg029_frac": {a: brk["by_arm"][a]["persistent_neg_grip_signature_frac"] for a in ARMS_4},
            "slip_dualloop_useful_H80": {a: slp["by_arm"][a]["useful_local_control_H80"] for a in ARMS_4},
            "return_DOWN_useful": {a: ret["overall_return_DOWN"][a]["useful_local_control_rate"] for a in ARMS_4},
        },
        "router_gate": "HOLD — do NOT train global high-level skill router or full-FSM DAgger in D16; execute recommended next architecture step from active_outcomes.",
    }
    write_json(D16_OUT / "GO_NO_GO.json", go_no_go)
    print(f"[PartG-H] wrote FACTORIAL_COMPARISON.json & GO_NO_GO.json; active={active_outcomes}")


if __name__ == "__main__":
    run_part_gh()
