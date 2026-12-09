"""Part A — Privileged Oracle information / search audit + C0 counting consistency."""

from __future__ import annotations

import json
from typing import Any

from experiments.precision.c1_causal_interception.paths import C0_RESULTS

ORACLE_AUDIT: dict[str, Any] = {
    "detach_snaps_A_E": {
        "source": "data_generation/oracles/plan_c/interception.reconstruct_impact_timeline",
        "A": "first ball–cylinder contact (policy boundary)",
        "B": "first observable contact degradation",
        "C": "first complete loss of bilateral (often equals B)",
        "D": "first confirmed ≥20 ms bilateral loss",
        "E": "late post-loss after sustained / end of hold",
        "physical_root_default": "prefer A, fall back to E (expert_search.build_physical_root)",
        "online_note": "Development roots already start at a fixed post-impact snap; online policies must not re-select among A–E using future outcomes.",
    },
    "future_tape": {
        "fn": "record_no_intervention_future",
        "dynamics": "legal hold (closed grip, no chase); MuJoCo continues with robot–object interaction if contact persists",
        "not_pure_free_flight": "pure_free_flight flag is true only when contact-free and no incidental hand contact",
        "uses": "propose_catch_interceptions samples (t_c, s) from tape rows — privileged future physical observations",
    },
    "candidate_selection": {
        "propose": "8 times × 5 axial → up to 40 interception candidates from future tape",
        "param_grid": "catch_param_grid expands open/match/gain/brake/close/wrist × candidates; shuffled",
        "execution_budget": "search_catch runs up to max_rollouts (C0 used 16–24) counterfactual dynamic_catch_sequence rollouts",
        "selection": "hindsight: score_catch_out on simulated outcomes; keep best",
        "kind": "counterfactual simulation + hindsight selection (not an online-executable policy)",
    },
    "catch_fsm": {
        "phases": "OPEN → INTERCEPT → MATCH → CLOSE → BRAKE",
        "intercept": "approach_gain * (p_err / remain) + match * v_grasp; wrist aligns hand −z to ±u",
        "close": "_should_close on jaw geometry + v_rel, or force_close_after_s",
        "brake": "after first bilateral + delay, blend toward slow follow",
    },
    "information_classes": {
        "1_online_available": [
            "current object/hand kinematics",
            "current contacts / jaw geometry",
            "current gripper opening",
            "causal short-horizon predictors (P0/P1/P2)",
        ],
        "2_future_physical_observations": [
            "no-intervention future tape rows (privileged)",
            "true object pose/vel at future t_c",
            "true time-to-ground under hold",
        ],
        "3_counterfactual_simulation": [
            "dynamic_catch_sequence rollouts from (params, cand)",
            "contact outcomes under intervention",
        ],
        "4_hindsight_selection": [
            "score_catch_out ranking across rollouts",
            "accepted SUCCESS_NEW expert filtering (selection bias)",
        ],
    },
    "accepted_expert_not_online_policy": True,
}


def audit_c0_counting() -> dict[str, Any]:
    """Resolve reported 7/24 vs ~4/12+2/12 split inconsistency."""
    if not C0_RESULTS.is_file():
        return {"error": "c0_results.json missing"}
    blob = json.loads(C0_RESULTS.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "definition": (
            "airborne_recatch = first pad-bilateral contact after a measured detach gap "
            "(C0 online) OR catch_out.end_bilateral (Oracle paths). "
            "Same boolean aggregated unconditionally and within accepted/non-accepted splits."
        ),
        "controllers": {},
        "verdict": None,
    }
    for ctl, label in (("A", "Oracle complete"), ("B", "Oracle Stage-1"), ("C", "C0 online")):
        b = blob["baselines"][ctl]
        acc = b["on_accepted_expert_roots"]
        non = b["on_non_accepted_roots"]
        n_acc_air = round(acc["airborne_recatch_rate"] * acc["n"])
        n_non_air = round(non["airborne_recatch_rate"] * non["n"])
        n_tot_air = round(b["airborne_recatch_rate"] * b["n"])
        out["controllers"][ctl] = {
            "label": label,
            "n": b["n"],
            "airborne_total": n_tot_air,
            "airborne_accepted": n_acc_air,
            "airborne_non_accepted": n_non_air,
            "sum_splits": n_acc_air + n_non_air,
            "splits_match_total": (n_acc_air + n_non_air) == n_tot_air,
            "stable_total": round(b["stable_recatch_rate"] * b["n"]),
            "survival_total": round(b["survival_12s_rate"] * b["n"]),
        }
    # User cited 7/24 vs ~4/12+2/12 — that matches controller C if 5/12 misread as ~4/12
    c = out["controllers"]["C"]
    a = out["controllers"]["A"]
    out["verdict"] = {
        "no_arithmetic_discrepancy": all(
            out["controllers"][k]["splits_match_total"] for k in ("A", "B", "C")
        ),
        "oracle_A_is_14_of_24_not_7": a["airborne_total"] == 14,
        "online_C_is_7_of_24_equals_5_plus_2": c["airborne_total"] == 7
        and c["airborne_accepted"] == 5
        and c["airborne_non_accepted"] == 2,
        "likely_misread": (
            "The ~4/12 accepted figure was a miscount of C's 5/12 accepted airborne rate; "
            "7/24 is the online C0 total, not the Oracle. Oracle Stage-1/complete = 14/24 = 12/12 + 2/12."
        ),
    }
    return out
