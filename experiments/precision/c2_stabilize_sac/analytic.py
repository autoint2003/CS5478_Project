"""Causal analytic brake / follow / lift baseline (live recompute, no expert replay)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from controllers.recovery.action_map import TAU_SECURE, W_MAX
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import (
    PINCH_Z,
    grasp_point,
    grasp_point_vel,
    pad_bilateral,
    sample_kin,
)
from experiments.precision.c2_stabilize_sac.paths import LIFT_TARGET_Z, LIFT_VZ, STABLE_HOLD_S


@dataclass
class AnalyticParams:
    match: float = 1.05
    approach_gain: float = 6.0
    brake: float = 0.55
    wrist_gain: float = 7.0
    brake_onset_s: float = 0.04
    deep_brake_s: float = 0.25
    lift_vz: float = LIFT_VZ
    lift_target_z: float = LIFT_TARGET_Z
    stable_vrel: float = 0.40
    stable_hold_s: float = STABLE_HOLD_S


@dataclass
class AnalyticMemory:
    """Necessary causal controller state (not expert actions)."""
    s_axial: float = 0.0
    t_since_bil: float = 0.0
    bil_run_s: float = 0.0
    lost_run_s: float = 0.0
    lift_mode: bool = False
    stable: bool = False
    t_ep: float = 0.0


def choose_axial(sim) -> float:
    k = sample_kin(sim)
    Rh, ph, po = k["R_hand"], k["p_hand"], k["p_obj"]
    pinch_w = ph + Rh @ np.array([0.0, 0.0, PINCH_Z], float)
    u = k["u_obj"] / max(float(np.linalg.norm(k["u_obj"])), 1e-12)
    s = float(np.dot(pinch_w - po, u))
    return float(np.clip(s, -0.035, 0.035))


def init_memory(sim, entry: dict | None = None) -> AnalyticMemory:
    mem = AnalyticMemory()
    meta = (entry or {}).get("meta") or {}
    mem.s_axial = float(meta.get("s_axial", choose_axial(sim)))
    phase = str(meta.get("phase") or "")
    if phase in ("stable_recatch", "pre_lift"):
        mem.bil_run_s = STABLE_HOLD_S
        mem.stable = True
    if phase == "pre_lift":
        mem.lift_mode = True
    return mem


def analytic_action(sim, mem: AnalyticMemory, params: AnalyticParams | None = None) -> np.ndarray:
    """Recompute 7D AIRBORNE_V3 command from live kinematics / contacts."""
    params = params or AnalyticParams()
    k = sample_kin(sim)
    pb = pad_bilateral(sim)
    js = jaw_state(sim)
    p_tgt = grasp_point(k["p_obj"], k["u_obj"], mem.s_axial)
    v_tgt = grasp_point_vel(k["v_obj"], k["w_obj"], k["u_obj"], mem.s_axial)
    pinch_w = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
    err = p_tgt - pinch_w

    if pb["bilateral"]:
        mem.t_since_bil += 0.02
        mem.bil_run_s += 0.02
        mem.lost_run_s = 0.0
    else:
        mem.lost_run_s += 0.02
        mem.bil_run_s = 0.0
        mem.t_since_bil = 0.0
        mem.stable = False

    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    if pb["bilateral"] and v_rel <= params.stable_vrel and mem.bil_run_s + 1e-9 >= params.stable_hold_s:
        mem.stable = True

    # Lift once stable or already in lift mode / high enough progress requested
    if mem.lift_mode or (mem.stable and float(k["obj_z"]) < params.lift_target_z - 0.02):
        mem.lift_mode = True

    if mem.lift_mode and pb["bilateral"]:
        v_cmd = np.array([0.0, 0.0, params.lift_vz], float)
        # small corrective follow while lifting
        v_cmd = v_cmd + 0.20 * err
        w_body = np.zeros(3)
        a = _action_from(sim, v_cmd, w_body, TAU_SECURE)
        a[6] = 1.0
        return a.astype(np.float32)

    # Brake / follow (mirrors dynamic_catch post-bilateral)
    if pb["bilateral"] and mem.t_since_bil >= params.brake_onset_s:
        if mem.t_since_bil >= params.brake_onset_s + params.deep_brake_s:
            v_cmd = 0.08 * v_tgt + 0.15 * err
        else:
            b = params.brake
            v_cmd = (1.0 - b) * params.match * v_tgt + (1.0 - b) * (0.5 * err / 0.05)
    else:
        # still matching while seeking bilateral
        v_cmd = params.approach_gain * err / 0.08 + params.match * v_tgt

    # Wrist: align hand -z to ±u
    Rh = k["R_hand"]
    z_h = Rh[:, 2]
    u = k["u_obj"] / max(float(np.linalg.norm(k["u_obj"])), 1e-12)
    u_align = -u if float(np.dot(z_h, -u)) >= float(np.dot(z_h, u)) else u
    axis = np.cross(z_h, u_align)
    ang = float(np.linalg.norm(axis))
    if ang > 1e-8:
        w_world = (axis / ang) * min(ang * params.wrist_gain, float(W_MAX))
        w_body = Rh.T @ w_world
    else:
        w_body = np.zeros(3)
    if not pb["bilateral"]:
        w_body = w_body + 0.25 * (Rh.T @ k["w_obj"])

    a = _action_from(sim, v_cmd, w_body, TAU_SECURE)
    a[6] = 1.0  # keep closed during stabilization
    # Soften grip slightly if already deeply squeezed with high lateral slip risk — still closed
    if float(js["opening_m"]) < 0.012 and v_rel < 0.15:
        a[6] = 0.85
    return a.astype(np.float32)


def run_analytic_episode(sim, entry: dict, *, max_steps: int = 400) -> dict[str, Any]:
    """Execute analytic baseline from a bank entry through lift (+ optional hold caller-side)."""
    from experiments.precision.c2_stabilize_sac.restore import restore_entry
    from experiments.precision.c0_standalone_recatch.metrics import hold_survival
    from envs.step_legal import step_legal
    from envs.outcomes.ground_drop import latched

    restore_entry(sim, entry)
    mem = init_memory(sim, entry)
    params = AnalyticParams()
    t0 = float(sim.data.time)
    stable_t = None
    lift_ok = False
    drop_stage = None
    first_bil = bool(pad_bilateral(sim)["bilateral"])

    for i in range(max_steps):
        if latched(sim):
            drop_stage = "lift" if mem.lift_mode else "stabilize"
            break
        a = analytic_action(sim, mem, params)
        step_legal(sim, a)
        mem.t_ep = float(sim.data.time) - t0
        if mem.stable and stable_t is None:
            stable_t = mem.t_ep
        if mem.lift_mode and float(sample_kin(sim)["obj_z"]) >= params.lift_target_z - 0.02:
            if pad_bilateral(sim)["bilateral"] and not latched(sim):
                lift_ok = True
                break
        if mem.lost_run_s >= 0.16 and not pad_bilateral(sim)["any_pad"]:
            drop_stage = "stabilize"
            break

    surv = False
    if lift_ok and pad_bilateral(sim)["bilateral"] and not latched(sim):
        hs = hold_survival(sim)
        surv = bool(hs["survived_12s"])
        if not surv and hs["reason"] == "DROP":
            drop_stage = "hold"

    return {
        "stable_recatch": bool(mem.stable or stable_t is not None),
        "t_stable_s": stable_t,
        "lift_success": bool(lift_ok),
        "survival_12s": bool(surv),
        "drop_stage": drop_stage,
        "started_bilateral": first_bil,
        "final_obj_z": float(sample_kin(sim)["obj_z"]),
        "phase": (entry.get("meta") or {}).get("phase"),
        "ic_id": (entry.get("meta") or {}).get("ic_id"),
    }
