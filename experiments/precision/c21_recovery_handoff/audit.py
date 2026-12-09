"""Part A — Compact baseline consistency audit."""

from __future__ import annotations

from typing import Any

PART_A: dict[str, Any] = {
    "P_native_vs_C2_analytic": {
        "init": {
            "P": "Continues inside dynamic_catch_sequence from catch snap; first_bil_t / brake clocks local to that rollout; then Stage-1 replays capture_actions and fast_world_lift.",
            "A": "Restores bank/live first-contact snap; AnalyticMemory re-inits (s_axial from live pinch; stable/lift flags from phase label). No catch-FSM clocks carried over.",
        },
        "brake_follow": {
            "P": "After first_bil + 0.04s: v=(1-b)*match*v_tgt+(1-b)*0.5*e/r; after +0.25s deep: 0.08*v_tgt+0.15*e. Uses planned t_c remain for approach before bil.",
            "A": "Same brake formulas with live t_since_bil; pre-bilateral uses fixed remain=0.08 (no t_c). Wrist always on; grip softens to 0.85 when opening tiny.",
        },
        "grip": {
            "P": "OPEN until _should_close then TAU_SECURE/grip=+1 for remainder of catch; hold_action(1) bursts after catch.",
            "A": "Always closed (grip≈1 / 0.85) during stabilize/lift — never re-opens.",
        },
        "lift": {
            "P": "run_stage1 after full catch tape; lift starts when catch ends bilateral (continuous_150 or max_consec often <0.5s). vz=0.10 world-+z.",
            "A": "Lift only after mem.stable (bilateral + v_rel≤0.40 for ≥0.5s) OR phase=pre_lift. Same vz=0.10.",
        },
        "stability_term": {
            "P": "Catch success via continuous_60/150 and end_bilateral; Stage-1 ok = elevated bilateral. Lift can begin before C2's 0.5s stable criterion.",
            "A": "Explicit 0.5s stable gate before lift; drop/flicker terminate stabilize.",
        },
        "reconcile_lift_before_stable": (
            "C1/C2 Oracle and native P Stage-1 may mark lift_success without satisfying C2 stable_recatch "
            "(0.5s low-vrel bilateral). C2 analytic and arms A/C/D use the 0.5s gate; arm O preserves native semantics."
        ),
    },
    "friction_make_snap": {
        "behavior": "make_snap always overwrites snap['friction']=1.0 after sim.snapshot().",
        "corpus": "GROUND_SCENE Plan-C roots already store friction=1.0 / mass=0.2 — restore matches source on this corpus.",
        "risk": "If geom µ ever differs from 1.0, make_snap silently modifies physical parameters.",
        "c21_policy": "New snaps use make_snap_physical() storing actual object geom friction; live eval never rewrites µ mid-episode.",
    },
}
