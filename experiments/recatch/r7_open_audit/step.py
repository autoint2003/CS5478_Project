"""R7 legal step: Cartesian path unchanged; grip torque from R7 map (not AIRBORNE_V3 grip_tau)."""

from __future__ import annotations

import mujoco
import numpy as np

from controllers.cartesian.jacobian import apply_cartesian_ctrl
from controllers.nominal import _integrate_rot
from controllers.recovery.action_map import AIRBORNE_V3, grip_tau, map_action
from envs.step_legal import TRACK
from experiments.recatch.r7_open_audit.grip_map import (
    grip_tau_legacy,
    grip_tau_r7,
    grip_tau_symmetric,
)


def _tau_from_map(a_grip: float, grip_map: str, *, tau_open: float = 18.0) -> float:
    if grip_map in ("legacy", "legacy2"):
        return grip_tau_legacy(a_grip, tau_open=2.0)
    if grip_map == "symmetric18":
        return grip_tau_symmetric(a_grip, tau_abs=18.0)
    if grip_map.startswith("open"):
        # e.g. open10 → piecewise/legacy-shaped with that open endpoint via r7 helper
        return grip_tau_r7(a_grip, tau_open=float(tau_open))
    return grip_tau_r7(a_grip, tau_open=float(tau_open))


def step_legal_nsub_r7(
    sim,
    action,
    n_sub: int,
    *,
    grip_map: str = "symmetric18",
    tau_open: float = 18.0,
) -> np.ndarray:
    action = np.clip(np.asarray(action, np.float32).reshape(7), -1.0, 1.0)
    rh = np.array(sim.data.xmat[sim.ids.hand_body].reshape(3, 3), float)
    rd = np.asarray(sim.fsm.r_des, float).reshape(3, 3)
    cmd = map_action(action, rd, rh, AIRBORNE_V3)
    vel, ang = cmd["v_world"], cmd["w_world"]
    # Override historical grip_tau from map_action
    tau = float(_tau_from_map(float(action[6]), grip_map, tau_open=tau_open))
    tau = float(np.clip(tau, sim.ids.ctrl_low[7], sim.ids.ctrl_high[7]))
    sim.fsm.p_des = np.array(sim.data.xpos[sim.ids.hand_body], float)
    sim.fsm.v_cmd = vel.copy()
    sim.fsm.w_cmd = ang.copy()
    sim.fsm.v_des = vel.copy()
    sim.fsm.w_des = ang.copy()
    sim.fsm.fg_cmd = float(-tau)
    from envs.outcomes.support_drop import object_vz, observe

    dt = float(sim.model.opt.timestep)
    for _ in range(int(n_sub)):
        sim.fsm.r_des = _integrate_rot(sim.fsm.r_des, ang, dt)
        apply_cartesian_ctrl(
            sim.model, sim.data, sim.ids, sim.fsm.p_des, sim.fsm.r_des,
            gripper_tau=tau, v_des=vel, w_des=ang, **TRACK,
        )
        vz_before = object_vz(sim)
        mujoco.mj_step(sim.model, sim.data)
        observe(sim, vz_before)
    return action


def legacy_tau_matches_action_map() -> bool:
    for a in (-1.0, -0.8, -0.5, 0.0, 0.5, 1.0):
        if abs(grip_tau_legacy(a, tau_open=2.0) - grip_tau(a)) > 1e-12:
            return False
    return True
