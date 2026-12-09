"""Part A — Frozen execution contract and recatch definition audit."""

from __future__ import annotations

from typing import Any

FROZEN_CONTRACT: dict[str, Any] = {
    "prediction": "C1 causal P2 ballistic + rotation (prediction.predict_grasp)",
    "planner": "C1 plan_interception causal_P2 (no future tape at inference)",
    "catch_fsm": "dynamic_catch_sequence OPEN→INTERCEPT→MATCH→CLOSE→BRAKE",
    "stabilizer": "C2 analytic A (analytic_action + 0.5s stable gate + world-+z lift)",
    "action_map": "AIRBORNE_V3 @ 50 Hz via step_legal",
    "physics": "frozen MuJoCo dt=0.002, TRACK gains, velocity/grip limits",
    "metrics": {
        "airborne_recatch": "first pad-bilateral AFTER measured detach gap (>=1 policy step contact-free)",
        "stable_recatch": "0.5s sustained bilateral with v_rel<=0.40 after airborne_recatch",
        "lift_success": "obj_z >= 0.55-0.02 with bilateral under analytic lift",
        "survival_12s": "C0 hold_survival closed-grip 12s after lift",
    },
    "not_used": [
        "privileged future tape at inference",
        "hindsight multi-rollout search as online controller",
        "seed-22 SAC as default continuation",
        "pose restore / DX DZ DTHETA",
        "expert action tape replay as evaluation execution",
    ],
    "c21_denominator_mismatch": {
        "cause": (
            "Native O counted catch.first_bil_t/end_bilateral including POST_IMPACT_GRASP_PRESERVATION "
            "(no detach gap). Switched A/B/C/D required bilateral during capture_actions replay after "
            "open/chase — fewer genuine re-acquisitions. Pre-switch catch params were shared, but "
            "recatch EVENT DEFINITIONS differed (7 vs 4)."
        ),
        "c3_fix": (
            "All arms use the same execute_candidate path: catch FSM from root snap with live commands, "
            "airborne_recatch requires genuine_detach_gap then bilateral; then identical analytic A "
            "continuation. Native Stage-1 tape replay is NOT used for C3 comparison arms."
        ),
    },
}
