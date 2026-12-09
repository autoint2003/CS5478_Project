"""Part A — Compact baseline / restore / discrepancy audit."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from experiments.precision.c2_stabilize_sac.paths import C0_RESULTS, C1_RESULTS

PART_A_AUDIT: dict[str, Any] = {
    "restore_contract": {
        "snap_fields": [
            "qpos", "qvel", "ctrl", "time", "act", "qacc_warmstart",
            "mass", "friction", "grasp_offset",
            "p_des", "r_des", "v_cmd", "w_cmd", "fg_cmd",
            "phase", "t_phase", "t_stable", "t_held", "lift_started", "success",
            "grasp_xy", "grasp_z", "prel_ref", "r_rel_ref", "D",
            "eq_active", "mocap_pos", "mocap_quat", "z_tgt",
        ],
        "note_friction": (
            "make_snap forces friction=1.0; C2 bank entries re-store snap.friction as written. "
            "Physical root µ is typically 1.0 in this corpus — flagged, not re-simulated."
        ),
        "controller_memory_stored": [
            "phase label", "s_axial", "t_bil_run", "lift_mode", "prev_action",
        ],
        "not_oracle_replay": "Analytic baseline recomputes brake/follow/lift from live state each step.",
    },
    "analytic_P_controller": {
        "source": "dynamic_catch brake/follow + Stage-1 world-+z lift (vz=0.10, target_z=0.55)",
        "approach_pre_bilateral": "v = approach_gain * e / remain + match * v_grasp",
        "brake_after_bilateral": "v = (1-b)*match*v_grasp + (1-b)*0.5*e/r; deep: 0.08*v_grasp+0.15*e",
        "defaults": {"match": 1.05, "approach_gain": 6.0, "brake": 0.55, "wrist_gain": 7.0, "lift_vz": 0.10},
    },
    "c0_c1_oracle_lift_discrepancy": {
        "c0_B_lift": "7/24",
        "c1_O_lift": "13/24",
        "same_code_path": "run_O wraps run_oracle_B; lift_success = stage1 lift['ok']",
        "same_panel_same_seed_formula": True,
        "cause": (
            "search_catch shuffles a huge CatchParams×candidate grid then truncates to max_rollouts. "
            "C0 evaluate default CLI max_rollouts=20; C1 used 16. Different budgets yield different "
            "best catch tapes with same airborne count (14/24) but different Stage-1 liftability. "
            "score_catch_out ≠ Stage-1 lift success. Not a metric-definition change."
        ),
    },
    "pred_error_37mm_vs_1p3mm": {
        "free_flight_P2_100ms": "~1.3 mm mean grasp error on contact-free tape windows, s=0, h=100ms",
        "pred_error_at_plan": (
            "~37 mm = ||planned grasp − hold-tape object@t_c + s*u|| after causal plan; "
            "uses no-intervention HOLD tape (not free-flight), planned t_c∈[60,240]ms, nonzero s. "
            "Different metric, not a contradiction of the free-flight table."
        ),
    },
}


def load_discrepancy_numbers() -> dict[str, Any]:
    out: dict[str, Any] = {}
    if C0_RESULTS.is_file():
        b = json.loads(C0_RESULTS.read_text(encoding="utf-8"))["baselines"]["B"]
        out["c0_B"] = {
            "airborne": b["airborne_recatch_rate"],
            "lift": b["lift_success_rate"],
            "survival": b["survival_12s_rate"],
            "n": b["n"],
        }
    if C1_RESULTS.is_file():
        o = json.loads(C1_RESULTS.read_text(encoding="utf-8"))["results"]["ablation_c0_panel"]["O"]
        out["c1_O"] = {
            "airborne": o["airborne_recatch_rate"],
            "lift": o["lift_success_rate"],
            "survival": o["survival_12s_rate"],
            "n": o["n"],
        }
    return out
