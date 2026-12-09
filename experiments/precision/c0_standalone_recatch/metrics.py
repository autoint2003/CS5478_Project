"""C0 evaluation metrics — recatch / stability / survival (not pose restoration)."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from envs.outcomes.ground_drop import latched
from envs.step_legal import step_legal
from evaluation.grasp_geometry import measure
from evaluation.success_criteria import P_TGT, U_TGT, contact_summary
from experiments.precision.c0_standalone_recatch.paths import DT, LOST_FLICKER_STEPS, STABLE_HOLD_STEPS, SURVIVAL_S


def first_contact_flags(sim) -> dict[str, Any]:
    cs = contact_summary(sim)
    pb = pad_bilateral(sim)
    return {
        "any_contact": bool(cs["nL"] + cs["nR"] > 0 or pb["any_pad"]),
        "bilateral": bool(pb["bilateral"]),
        "nL": int(cs["nL"]),
        "nR": int(cs["nR"]),
        "min_pad": int(min(cs["nL"], cs["nR"])),
    }


def relative_motion(sim) -> dict[str, float]:
    k = sample_kin(sim)
    v_rel = k["v_obj"] - k["v_hand"]
    w_rel = k["w_obj"] - k["w_hand"]
    return {
        "v_rel_norm": float(np.linalg.norm(v_rel)),
        "w_rel_norm": float(np.linalg.norm(w_rel)),
        "obj_z": float(k["obj_z"]),
    }


def grasp_pose_summary(sim) -> dict[str, float]:
    m = measure(sim, U_TGT, P_TGT)
    js = jaw_state(sim)
    return {
        "e_pos_mm": float(m["e_pos_mm"]),
        "e_theta_deg": float(m["e_theta_deg"]),
        "obj_z": float(m["obj_z"]),
        "lateral_offset": float(js["lateral_offset"]),
        "axial_from_pinch": float(js["axial_from_pinch"]),
        "opening_m": float(js["opening_m"]),
    }


def hold_survival(sim, *, seconds: float = SURVIVAL_S) -> dict[str, Any]:
    """12 s closed-grip survival without nominal handoff / pose restoration.

    Transient contact flicker shorter than LOST_FLICKER_STEPS does not terminate.
    """
    t0 = float(sim.data.time)
    lost_run = 0
    reason = None
    bil_steps = 0
    total = 0
    while float(sim.data.time) - t0 < float(seconds) - 1e-9:
        step_legal(sim, hold_action(1.0))
        total += 1
        if latched(sim):
            reason = "DROP"
            break
        pb = pad_bilateral(sim)
        if pb["bilateral"]:
            bil_steps += 1
            lost_run = 0
        else:
            lost_run += 1
            if lost_run >= LOST_FLICKER_STEPS:
                reason = "LOST_GRASP"
                break
    if reason is None:
        reason = "SURVIVED_12S"
    return {
        "survived_12s": reason == "SURVIVED_12S",
        "reason": reason,
        "bilateral_fraction": bil_steps / max(total, 1),
        "elapsed_s": float(sim.data.time) - t0,
    }


def empty_trace() -> dict[str, Any]:
    return {
        "stage": "INIT",
        "airborne_recatch": False,          # first bilateral contact after detach gap
        "stable_recatch": False,            # 0.5 s sustained stable grasp
        "lift_success": False,
        "survival_12s": False,
        "drop_before_recatch": False,
        "drop_after_recatch": False,
        "tracking_timeout": False,
        "t_first_recatch_s": None,
        "t_stable_recatch_s": None,
        "v_rel_at_closure": None,
        "v_rel_after_closure": None,
        "w_rel_after_closure": None,
        "failure_stage": None,
        "final_grasp_pose": None,
        "n_retries": 0,
        "mechanism_note": None,
    }


def finalize_failure(tr: dict[str, Any]) -> dict[str, Any]:
    if tr.get("survival_12s"):
        tr["failure_stage"] = None
        return tr
    if tr.get("drop_before_recatch"):
        tr["failure_stage"] = "TRACK"
    elif tr.get("tracking_timeout") and not tr.get("airborne_recatch"):
        tr["failure_stage"] = "TRACK"
    elif tr.get("airborne_recatch") and not tr.get("stable_recatch"):
        tr["failure_stage"] = "STABILIZE" if not tr.get("drop_after_recatch") else "CATCH"
    elif tr.get("stable_recatch") and not tr.get("lift_success"):
        tr["failure_stage"] = "LIFT"
    elif tr.get("lift_success") and not tr.get("survival_12s"):
        tr["failure_stage"] = "HOLD"
    elif not tr.get("airborne_recatch"):
        tr["failure_stage"] = "CATCH"
    else:
        tr["failure_stage"] = tr.get("stage") or "UNKNOWN"
    return tr


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def rate(k):
        return float(np.mean([bool(r[k]) for r in rows]))

    def mean_finite(k):
        v = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        return float(np.mean(v)) if v else None

    fail = {}
    for r in rows:
        fs = r.get("failure_stage") or ("none" if r.get("survival_12s") else "unknown")
        fail[fs] = fail.get(fs, 0) + 1
    poses = [r["final_grasp_pose"] for r in rows if r.get("final_grasp_pose")]
    pose_dist = None
    if poses:
        arr = {k: [p[k] for p in poses if k in p] for k in poses[0]}
        pose_dist = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                     for k, v in arr.items() if v}
    return {
        "n": n,
        "airborne_recatch_rate": rate("airborne_recatch"),
        "stable_recatch_rate": rate("stable_recatch"),
        "lift_success_rate": rate("lift_success"),
        "survival_12s_rate": rate("survival_12s"),
        "drop_before_recatch_rate": rate("drop_before_recatch"),
        "drop_after_recatch_rate": rate("drop_after_recatch"),
        "tracking_timeout_rate": rate("tracking_timeout"),
        "time_to_first_recatch_s_mean": mean_finite("t_first_recatch_s"),
        "time_to_stable_recatch_s_mean": mean_finite("t_stable_recatch_s"),
        "v_rel_at_closure_mean": mean_finite("v_rel_at_closure"),
        "v_rel_after_closure_mean": mean_finite("v_rel_after_closure"),
        "w_rel_after_closure_mean": mean_finite("w_rel_after_closure"),
        "failure_stage_counts": fail,
        "final_grasp_pose_distribution": pose_dist,
        "stable_hold_steps_required": STABLE_HOLD_STEPS,
        "stable_hold_s": STABLE_HOLD_STEPS * DT,
    }
