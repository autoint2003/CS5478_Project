"""Pure contracts checked by R4 regression tests."""

from __future__ import annotations

import numpy as np


def done_for_bootstrap(terminated: bool, truncated: bool) -> float:
    """Physical failure and successful handoff are terminal (no bootstrap).

    A task deadline / episode timeout is truncation and must bootstrap.
    """
    if terminated:
        return 1.0
    return 0.0


def detach_consistent(*, bilateral: bool, any_pad: bool, obj_z: float, v_obj, force_detached: bool) -> tuple[bool, str]:
    """Strict airborne start. force_detached cannot paper over a grasp."""
    v = np.asarray(v_obj, float).reshape(-1)
    if force_detached and bilateral:
        return False, "force_detached_overrides_grasp"
    if bilateral:
        return False, "bilateral_grasp"
    if not np.isfinite(obj_z) or float(obj_z) <= 0.08:
        return False, "not_airborne"
    if v.size < 3 or not np.isfinite(v[:3]).all():
        return False, "velocity_not_finite"
    if any_pad:
        return True, "ok_unilateral_contact"
    return True, "ok"


def phase_levels(phase: str) -> set[str]:
    """Harder levels stay out until the phase advances."""
    if phase == "L0":
        return {"L0"}
    if phase == "L1":
        return {"L0", "L1"}
    if phase == "L2":
        return {"L0", "L1", "L2"}
    return {"L0", "L1", "L2", "L3"}


def scores_comparable(a_survival_on: bool, b_survival_on: bool) -> bool:
    """Short-hold proxy checkpoints do not compete with full-survival ones."""
    return bool(a_survival_on) == bool(b_survival_on)


def donor_id(entry: dict) -> str:
    return str(entry.get("donor") or entry.get("ic_id"))
