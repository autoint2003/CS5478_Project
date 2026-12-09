"""Faithful ballistic snapshots for R6 (measured mass/friction; optional MjData)."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from envs.outcomes.ground_drop import export_state, restore_state as restore_drop
from training.recovery_execution import restore_ballistic


def measured_dyn(sim) -> tuple[float, float]:
    bid = int(sim.ids.object_body)
    gid = int(sim.ids.object_geom)
    mass = float(sim.model.body_mass[bid])
    fric = float(sim.model.geom_friction[gid][0])
    return mass, fric


def make_r6_snap(sim) -> dict[str, Any]:
    """Capture qpos/qvel/ctrl/act/warmstart/FSM with *measured* mass/friction.

    Does NOT force friction=1.0 (unlike training.recovery_execution.make_snap).
    """
    s = sim.snapshot()
    mass, fric = measured_dyn(sim)
    s["mass"] = mass
    s["friction"] = fric
    s["eq_active"] = int(sim.eq_active()) if hasattr(sim, "eq_active") else 0
    if hasattr(sim, "data") and hasattr(sim.data, "mocap_pos"):
        s["mocap_pos"] = np.array(sim.data.mocap_pos, float).copy()
        s["mocap_quat"] = np.array(sim.data.mocap_quat, float).copy()
    # Controller extras used by R5 restore path
    fsm = sim.fsm
    s["v_des"] = np.asarray(fsm.v_des, float).copy() if getattr(fsm, "v_des", None) is not None else None
    s["w_des"] = np.asarray(fsm.w_des, float).copy() if getattr(fsm, "w_des", None) is not None else None
    s["ground_drop"] = export_state(sim)
    return s


def restore_r6_snap(sim, snap: dict) -> None:
    restore_ballistic(sim, snap)
    if snap.get("v_des") is not None:
        sim.fsm.v_des = np.asarray(snap["v_des"], float).copy()
    if snap.get("w_des") is not None:
        sim.fsm.w_des = np.asarray(snap["w_des"], float).copy()
    restore_drop(sim, snap.get("ground_drop"))


def take_full_snapshot(sim) -> dict:
    """Full MjData copy for mid-episode restore equivalence (contacts/cvel)."""
    data = mujoco.MjData(sim.model)
    mujoco.mj_copyData(data, sim.model, sim.data)
    return {"snap": make_r6_snap(sim), "data": data}


def restore_full_snapshot(sim, blob: dict) -> None:
    restore_r6_snap(sim, blob["snap"])
    mujoco.mj_copyData(sim.data, sim.model, blob["data"])
