"""Full simulator restore + deterministic continuation checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.future_trajectory import hold_action, sample_kin
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from training.recovery_execution import restore_ballistic


SNAP_KEYS = (
    "qpos", "qvel", "ctrl", "time", "act", "qacc_warmstart",
    "mass", "friction", "grasp_offset",
    "p_des", "r_des", "v_cmd", "w_cmd", "fg_cmd",
    "phase", "t_phase", "t_stable", "t_held",
    "eq_active", "mocap_pos", "mocap_quat",
)


def restore_entry(sim, entry: dict) -> None:
    """Complete restore of a bank entry (sim snap + drop arm)."""
    snap = entry["snap"]
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)


def validate_full_restore(sim, entry: dict) -> dict[str, Any]:
    snap = entry["snap"]
    restore_entry(sim, entry)
    err: dict[str, float] = {}
    for k in ("qpos", "qvel", "ctrl"):
        if k in snap:
            err[k] = float(np.max(np.abs(np.asarray(getattr(sim.data, k), float) - np.asarray(snap[k], float))))
    if "act" in snap and len(np.asarray(snap["act"]).reshape(-1)) > 0:
        err["act"] = float(np.max(np.abs(np.asarray(sim.data.act, float) - np.asarray(snap["act"], float))))
    if "time" in snap:
        err["time"] = abs(float(sim.data.time) - float(snap["time"]))
    if "p_des" in snap:
        err["p_des"] = float(np.max(np.abs(np.asarray(sim.fsm.p_des, float) - np.asarray(snap["p_des"], float))))
    if "v_cmd" in snap:
        err["v_cmd"] = float(np.max(np.abs(np.asarray(sim.fsm.v_cmd, float) - np.asarray(snap["v_cmd"], float))))
    if "qacc_warmstart" in snap:
        err["qacc_warmstart"] = float(
            np.max(np.abs(np.asarray(sim.data.qacc_warmstart, float) - np.asarray(snap["qacc_warmstart"], float)))
        )
    # Tolerances: qpos/qvel/ctrl/act exact; time exact; FSM float OK
    ok = (
        err.get("qpos", 0) < 1e-9
        and err.get("qvel", 0) < 1e-9
        and err.get("ctrl", 1) < 1e-9
        and err.get("act", 0) < 1e-9
        and err.get("time", 0) < 1e-12
        and err.get("p_des", 0) < 1e-9
        and err.get("v_cmd", 0) < 1e-9
    )
    return {
        "ok": bool(ok),
        "errors": err,
        "fields_present": {k: (k in snap) for k in SNAP_KEYS},
        "object_velocity_preserved": err.get("qvel", 1) < 1e-9,
        "ground_drop": int(latched(sim)),
    }


def deterministic_continuation(sim, entry: dict, *, n_steps: int = 5) -> dict[str, Any]:
    """Two restores + identical hold actions must match qpos/qvel after n_steps."""
    def run():
        restore_entry(sim, entry)
        traj = []
        for _ in range(n_steps):
            step_legal(sim, hold_action(1.0))
            traj.append((
                np.asarray(sim.data.qpos, float).copy(),
                np.asarray(sim.data.qvel, float).copy(),
                float(sample_kin(sim)["obj_z"]),
            ))
        return traj

    a = run()
    b = run()
    max_qp = max(float(np.max(np.abs(a[i][0] - b[i][0]))) for i in range(n_steps))
    max_qv = max(float(np.max(np.abs(a[i][1] - b[i][1]))) for i in range(n_steps))
    return {
        "ok": max_qp < 1e-9 and max_qv < 1e-9,
        "max_qpos_diff": max_qp,
        "max_qvel_diff": max_qv,
        "n_steps": n_steps,
    }
