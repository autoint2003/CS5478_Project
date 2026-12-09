"""C0 standalone Class-C controller: TRACK → CATCH → STABILIZE → LIFT_AND_HOLD.

Online short-horizon tracking (constant-velocity object prediction). No multi-rollout
privileged search, no pose restoration, no DX/DZ/DTHETA precision stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from controllers.recovery.action_map import TAU_OPEN, TAU_SECURE, W_MAX
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.dynamic_catch import CatchParams, _should_close, jaw_state
from data_generation.oracles.plan_c.future_trajectory import (
    PINCH_Z,
    grasp_point,
    grasp_point_vel,
    hold_action,
    pad_bilateral,
    sample_kin,
)
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c0_standalone_recatch.metrics import (
    empty_trace,
    finalize_failure,
    first_contact_flags,
    grasp_pose_summary,
    hold_survival,
    relative_motion,
)
from experiments.precision.c0_standalone_recatch.paths import (
    DT,
    LIFT_TARGET_Z,
    LOST_FLICKER_STEPS,
    MAX_EPISODE_S,
    STABLE_HOLD_STEPS,
    TRACK_TIMEOUT_S,
)
from training.recovery_execution import restore_ballistic


@dataclass
class C0Params:
    approach_gain: float = 4.0
    match: float = 1.0
    wrist_gain: float = 4.0
    look_ahead_s: float = 0.14
    open_steps: int = 3
    brake: float = 0.55
    close: CatchParams | None = None
    lift_vz: float = 0.06
    lift_target_z: float = LIFT_TARGET_Z
    max_retries: int = 2
    pre_lift_hold_steps: int = 10

    def __post_init__(self):
        if self.close is None:
            self.close = CatchParams(
                open_steps=self.open_steps,
                match=self.match,
                approach_gain=self.approach_gain,
                force_close_after_s=0.28,
                close_vrel_max=0.70,
                close_lat_max=0.028,
                close_axial_max=0.050,
                brake=self.brake,
            )


def _predict_grasp(k: dict, s_axial: float, look_ahead: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-horizon grasp-point prediction with gravity on the object COM (online, analytic)."""
    u = np.asarray(k["u_obj"], float)
    g = np.array([0.0, 0.0, -9.81], float)
    vo = np.asarray(k["v_obj"], float)
    po = np.asarray(k["p_obj"], float) + vo * look_ahead + 0.5 * g * look_ahead * look_ahead
    vo2 = vo + g * look_ahead
    p = grasp_point(po, u, s_axial)
    v = grasp_point_vel(vo2, k["w_obj"], u, s_axial)
    return p, v, u


def _choose_axial(k: dict) -> float:
    """Pick a grasp axial offset near the mid-cylinder, clipped away from ends."""
    # Prefer current relative axial placement of the hand pinch on the cylinder.
    Rh, ph, po = k["R_hand"], k["p_hand"], k["p_obj"]
    pinch_w = ph + Rh @ np.array([0.0, 0.0, PINCH_Z], float)
    u = k["u_obj"] / max(float(np.linalg.norm(k["u_obj"])), 1e-12)
    s = float(np.dot(pinch_w - po, u))
    return float(np.clip(s, -0.035, 0.035))


def _track_action(sim, params: C0Params, s_axial: float, grip_open: bool) -> np.ndarray:
    k = sample_kin(sim)
    p_tgt, v_tgt, u = _predict_grasp(k, s_axial, params.look_ahead_s)
    Rh, ph = k["R_hand"], k["p_hand"]
    pinch_w = ph + Rh @ np.array([0.0, 0.0, PINCH_Z], float)
    err = p_tgt - pinch_w
    remain = max(params.look_ahead_s, 0.04)
    v_cmd = params.approach_gain * (err / remain) + params.match * v_tgt

    z_h = Rh[:, 2]
    u_n = u / max(float(np.linalg.norm(u)), 1e-12)
    u_align = -u_n if float(np.dot(z_h, -u_n)) >= float(np.dot(z_h, u_n)) else u_n
    axis = np.cross(z_h, u_align)
    ang = float(np.linalg.norm(axis))
    if ang > 1e-8:
        w_world = (axis / ang) * min(ang * params.wrist_gain, float(W_MAX))
        w_body = Rh.T @ w_world
    else:
        w_body = np.zeros(3)
    w_body = w_body + 0.25 * (Rh.T @ k["w_obj"])
    tau = TAU_OPEN if grip_open else TAU_SECURE
    a = _action_from(sim, v_cmd, w_body, tau)
    a[6] = -1.0 if grip_open else 1.0
    return a


def _stabilize_action(sim, params: C0Params, s_axial: float) -> np.ndarray:
    k = sample_kin(sim)
    p_tgt, v_tgt, _ = _predict_grasp(k, s_axial, 0.05)
    Rh, ph = k["R_hand"], k["p_hand"]
    pinch_w = ph + Rh @ np.array([0.0, 0.0, PINCH_Z], float)
    err = p_tgt - pinch_w
    v_cmd = (1.0 - params.brake) * params.match * v_tgt + 0.35 * err
    a = _action_from(sim, v_cmd, np.zeros(3), TAU_SECURE)
    a[6] = 1.0
    return a


def run_c0(sim, snap, ref, *, params: C0Params | None = None) -> dict[str, Any]:
    """Execute the C0 state machine from a post-impact catch snap. ``ref`` unused (no pose restore)."""
    del ref
    params = params or C0Params()
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)

    tr = empty_trace()
    t0 = float(sim.data.time)
    stage = "TRACK"
    tr["stage"] = stage
    opened = False
    closing = False
    hold_run = 0
    lost_run = 0
    saw_detach_gap = False
    contact_free_run = 0.0
    retries = 0
    s_axial = _choose_axial(sample_kin(sim))
    track_t0 = t0
    first_recatch_t = None
    closure_vrel = None

    while float(sim.data.time) - t0 < MAX_EPISODE_S:
        if latched(sim):
            if tr["airborne_recatch"]:
                tr["drop_after_recatch"] = True
            else:
                tr["drop_before_recatch"] = True
            break

        k = sample_kin(sim)
        js = jaw_state(sim)
        flags = first_contact_flags(sim)
        t_rel = float(sim.data.time) - t0

        if not flags["any_contact"]:
            contact_free_run += DT
            if contact_free_run >= DT:
                saw_detach_gap = True
        else:
            contact_free_run = 0.0

        # -------------------- TRACK
        if stage == "TRACK":
            if float(sim.data.time) - track_t0 > TRACK_TIMEOUT_S and not closing:
                if retries < params.max_retries:
                    retries += 1
                    track_t0 = float(sim.data.time)
                    opened = False
                    closing = False
                else:
                    tr["tracking_timeout"] = True
                    break
            # open then chase
            if not opened:
                for _ in range(params.open_steps):
                    a = _track_action(sim, params, s_axial, True)
                    step_legal(sim, a)
                    opened = True
                    if latched(sim):
                        break
                continue
            if not closing and _should_close(js, params.close, float(sim.data.time) - track_t0, True):
                closing = True
                stage = "CATCH"
                tr["stage"] = stage
                closure_vrel = relative_motion(sim)["v_rel_norm"]
                tr["v_rel_at_closure"] = closure_vrel
            else:
                step_legal(sim, _track_action(sim, params, s_axial, True))
                continue

        # -------------------- CATCH
        if stage == "CATCH":
            step_legal(sim, _track_action(sim, params, s_axial, False))
            flags = first_contact_flags(sim)
            if flags["bilateral"] and saw_detach_gap:
                if first_recatch_t is None:
                    first_recatch_t = float(sim.data.time) - t0
                    tr["t_first_recatch_s"] = first_recatch_t
                    tr["airborne_recatch"] = True
                stage = "STABILIZE"
                tr["stage"] = stage
                hold_run = 0
                lost_run = 0
                continue
            if float(sim.data.time) - track_t0 > TRACK_TIMEOUT_S + 0.25:
                if retries < params.max_retries:
                    retries += 1
                    stage = "TRACK"
                    tr["stage"] = stage
                    track_t0 = float(sim.data.time)
                    opened = False
                    closing = False
                    continue
                tr["tracking_timeout"] = True
                break
            continue

        # -------------------- STABILIZE
        if stage == "STABILIZE":
            step_legal(sim, _stabilize_action(sim, params, s_axial))
            flags = first_contact_flags(sim)
            rm = relative_motion(sim)
            if flags["bilateral"] and rm["v_rel_norm"] <= 0.40:
                hold_run += 1
                lost_run = 0
            else:
                lost_run += 1
                hold_run = 0
                if lost_run >= LOST_FLICKER_STEPS:
                    if retries < params.max_retries and not latched(sim):
                        retries += 1
                        stage = "TRACK"
                        tr["stage"] = stage
                        track_t0 = float(sim.data.time)
                        opened = False
                        closing = False
                        continue
                    tr["drop_after_recatch"] = bool(latched(sim))
                    break
            if hold_run >= STABLE_HOLD_STEPS:
                tr["stable_recatch"] = True
                tr["t_stable_recatch_s"] = float(sim.data.time) - t0
                tr["v_rel_after_closure"] = rm["v_rel_norm"]
                tr["w_rel_after_closure"] = rm["w_rel_norm"]
                stage = "LIFT_AND_HOLD"
                tr["stage"] = stage
            continue

        # -------------------- LIFT_AND_HOLD
        if stage == "LIFT_AND_HOLD":
            for _ in range(params.pre_lift_hold_steps):
                step_legal(sim, hold_action(1.0))
                if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                    tr["drop_after_recatch"] = True
                    break
            if tr["drop_after_recatch"]:
                break
            while float(sample_kin(sim)["obj_z"]) < params.lift_target_z - 0.02:
                if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                    tr["drop_after_recatch"] = True
                    break
                a = _action_from(sim, np.array([0.0, 0.0, params.lift_vz]), np.zeros(3), TAU_SECURE)
                a[6] = 1.0
                step_legal(sim, a)
                if float(sim.data.time) - t0 > MAX_EPISODE_S:
                    break
            if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                tr["drop_after_recatch"] = True
                break
            tr["lift_success"] = True
            tr["final_grasp_pose"] = grasp_pose_summary(sim)
            surv = hold_survival(sim)
            tr["survival_12s"] = bool(surv["survived_12s"])
            if not tr["survival_12s"] and surv["reason"] == "DROP":
                tr["drop_after_recatch"] = True
            break

    tr["n_retries"] = retries
    tr["mechanism_note"] = "FULL_DETACH_ACTIVE_RECATCH" if saw_detach_gap and tr["airborne_recatch"] else (
        "NO_DETACH_GAP" if tr["airborne_recatch"] else "FAILED_OR_TRANSIENT"
    )
    if tr["final_grasp_pose"] is None and not latched(sim):
        tr["final_grasp_pose"] = grasp_pose_summary(sim)
    return finalize_failure(tr)
