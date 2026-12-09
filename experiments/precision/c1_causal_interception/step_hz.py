"""Variable control-frequency legal step (physics timestep unchanged)."""

from __future__ import annotations

import mujoco
import numpy as np

from controllers.cartesian.jacobian import apply_cartesian_ctrl
from controllers.nominal import _integrate_rot
from controllers.recovery.action_map import AIRBORNE_V3, map_action
from envs.step_legal import TRACK


def step_legal_nsub(sim, action, n_sub: int) -> np.ndarray:
    """One policy step of ``n_sub`` MuJoCo steps. Physics dt unchanged; velocity limits unchanged."""
    action = np.clip(np.asarray(action, np.float32).reshape(7), -1.0, 1.0)
    rh = np.array(sim.data.xmat[sim.ids.hand_body].reshape(3, 3), float)
    rd = np.asarray(sim.fsm.r_des, float).reshape(3, 3)
    cmd = map_action(action, rd, rh, AIRBORNE_V3)
    vel, ang, tau = cmd["v_world"], cmd["w_world"], float(cmd["tau"])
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


def supported_frequencies() -> dict:
    dt = 0.002
    return {
        "physics_dt": dt,
        "50Hz": {"n_sub": 10, "dt_pol": 0.02, "supported": True},
        "100Hz": {"n_sub": 5, "dt_pol": 0.01, "supported": True},
        "200Hz": {
            "n_sub": None,
            "supported": False,
            "reason": "Exact 200 Hz needs N_SUB=2.5 (non-integer). Closest supported: N_SUB=2 → 250 Hz.",
        },
        "250Hz_near_200": {"n_sub": 2, "dt_pol": 0.004, "supported": True, "note": "nearest to requested 200 Hz"},
    }
