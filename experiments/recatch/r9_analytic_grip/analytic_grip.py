"""Minimal causal analytic gripper: OPEN -> HOLD_OPEN -> CLOSE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from experiments.recatch.r9_analytic_grip.paths import TAU_OPEN, TAU_SECURE


@dataclass
class GripState:
    phase: str = "OPEN"  # OPEN | HOLD_OPEN | CLOSE
    t_in_phase: float = 0.0
    opened: bool = False


def _need_aperture(sim) -> float:
    js = jaw_state(sim)
    # Geometry-based need with small margin; not a fixed 40 mm assumption.
    return float(max(js["need_clear"] * 1.05, 0.012))


def _capture_region(sim) -> bool:
    """Causal feasible-close region: near pinch, not requiring bilateral yet."""
    js = jaw_state(sim)
    k = sample_kin(sim)
    lat = abs(float(js["lateral_offset"]))
    ax = abs(float(js["axial_from_pinch"]))
    # Object roughly between jaws and approaching
    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    prel = js["prel"]
    near = lat <= 0.040 and ax <= 0.060 and abs(float(prel[0])) < 0.040
    # Closing when near even if unilateral / no contact yet
    return bool(near and float(js["opening_m"]) + 1e-6 >= _need_aperture(sim) * 0.85)


def analytic_grip_tau(
    sim,
    st: GripState,
    *,
    dt: float,
    tau_open: float = TAU_OPEN,
    tau_secure: float = TAU_SECURE,
) -> tuple[float, GripState]:
    """Return tendon force command and updated FSM state."""
    js = jaw_state(sim)
    opening = float(js["opening_m"])
    need = _need_aperture(sim)
    pb = pad_bilateral(sim)
    st.t_in_phase += float(dt)

    if st.phase == "OPEN":
        if opening + 1e-9 >= need:
            st.opened = True
            st.phase = "HOLD_OPEN"
            st.t_in_phase = 0.0
        return float(tau_open), st

    if st.phase == "HOLD_OPEN":
        # Maintain aperture: light open bias if shrinking below need, else near-zero hold.
        if _capture_region(sim) or pb["bilateral"]:
            st.phase = "CLOSE"
            st.t_in_phase = 0.0
            return float(tau_secure), st
        if opening < need * 0.95:
            return float(0.5 * tau_open), st
        return 0.0, st

    # CLOSE
    return float(tau_secure), st


def grip_action_from_tau(tau: float, *, tau_open: float = TAU_OPEN, tau_secure: float = TAU_SECURE) -> float:
    """Map executed tau back to normalized a6 for prev-action observations (symmetric-style)."""
    t = float(tau)
    if t >= 0.0:
        return float(np.clip(-t / max(tau_open, 1e-6), -1.0, 0.0))
    return float(np.clip(t / abs(tau_secure), 0.0, 1.0))
