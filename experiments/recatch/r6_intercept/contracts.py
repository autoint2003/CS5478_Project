"""R6 pure contracts (tested). Strict detach, capture gate, bootstrap."""

from __future__ import annotations

import numpy as np


def done_for_bootstrap(terminated: bool, truncated: bool) -> float:
    """Terminal → no bootstrap; truncation → bootstrap."""
    return 1.0 if terminated else 0.0


def donor_id(entry: dict) -> str:
    return str(entry.get("donor") or entry.get("ic_id"))


def strict_detach_ok(
    *,
    bilateral: bool,
    any_pad: bool,
    housing: int | bool,
    obj_z: float,
    v_obj,
    force_detached: bool = True,
) -> tuple[bool, str]:
    """Genuine airborne start: no pad, no housing, above ground.

    force_detached cannot paper over residual contact.
    Unilateral pad contact is REJECTED (stricter than R4).
    """
    v = np.asarray(v_obj, float).reshape(-1)
    if bilateral:
        return False, "bilateral_grasp"
    if any_pad:
        return False, "pad_contact"
    if int(housing) > 0:
        return False, "housing_contact"
    if not np.isfinite(obj_z) or float(obj_z) <= 0.08:
        return False, "not_airborne"
    if v.size < 3 or not np.isfinite(v[:3]).all():
        return False, "velocity_not_finite"
    if force_detached and bilateral:
        return False, "force_detached_overrides_grasp"
    return True, "ok_contact_free"


def capture_geometry_ok(*, lat: float, ax: float, bilateral: bool) -> bool:
    """Object between jaws with effective bilateral contact."""
    from experiments.recatch.r6_intercept.paths import CAPTURE_AX_MAX, CAPTURE_LAT_MAX

    return bool(bilateral) and abs(float(lat)) <= CAPTURE_LAT_MAX and abs(float(ax)) <= CAPTURE_AX_MAX


def phase_levels(phase: str) -> set[str]:
    if phase == "L0":
        return {"L0"}
    if phase == "L1":
        return {"L0", "L1"}
    return {"L0", "L1", "L2"}
