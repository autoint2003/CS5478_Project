"""Snapshot helpers that preserve actual physical friction."""

from __future__ import annotations

import numpy as np

from training.recovery_execution import make_snap, restore_ballistic


def actual_object_friction(sim) -> float:
    return float(sim.model.geom_friction[sim.ids.object_geom][0])


def make_snap_physical(sim) -> dict:
    """Like make_snap but keep real object friction (do not force 1.0)."""
    s = make_snap(sim)
    s["friction"] = actual_object_friction(sim)
    s["friction_forced_by_make_snap"] = False
    return s


def restore_physical(sim, snap: dict) -> None:
    restore_ballistic(sim, snap)
    # After load_snapshot/reset, re-assert friction from snap if present
    if "friction" in snap and snap["friction"] is not None:
        gid = sim.ids.object_geom
        mu = float(snap["friction"])
        sim.model.geom_friction[gid][0] = mu
        # keep other friction components
        import mujoco

        mujoco.mj_forward(sim.model, sim.data)
