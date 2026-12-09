"""R7 grip maps. Closing endpoint fixed at TAU_SECURE (-18).

Historical (legacy / AIRBORNE_V3):
    tau = -8 - 10*a
    a=-1 → +2, a=0 → -8, a=+1 → -18
    +2 was a software open ceiling, not the XML actuator limit (±50 N).

Symmetric (preferred if actuator supports it):
    tau = -18 * a
    a=-1 → +18, a=0 → 0, a=+1 → -18
    Same closing authority; open authority matched to close magnitude.
    Still within XML ctrlrange/forcerange [-50, 50].

Parameterized open ceiling (diagnostic / ablation):
    tau = open_tau + 0.5*(a+1)*(-18 - open_tau)   # legacy-shaped with open_tau in {2,5,10,18}
    or piecewise to keep close endpoint fixed.
"""

from __future__ import annotations

import numpy as np

from controllers.recovery.residual_limits import RECOVERY4D_TAU_SECURE

TAU_SECURE = float(RECOVERY4D_TAU_SECURE)  # -18, unchanged
XML_CTRL_ABS = 50.0  # panda_torque.xml actuator8
OPEN_CANDIDATES = (2.0, 5.0, 10.0, 18.0)


def grip_tau_legacy(a_grip: float, *, tau_open: float = 2.0) -> float:
    """Historical asymmetric map with configurable open endpoint."""
    a = float(np.clip(a_grip, -1.0, 1.0))
    t_open = float(tau_open)
    return t_open + 0.5 * (a + 1.0) * (TAU_SECURE - t_open)


def grip_tau_symmetric(a_grip: float, *, tau_abs: float = 18.0) -> float:
    """Symmetric map: tau = -tau_abs * a. Close at +1 → -tau_abs; open at -1 → +tau_abs."""
    a = float(np.clip(a_grip, -1.0, 1.0))
    return float(-float(tau_abs) * a)


def grip_tau_piecewise(a_grip: float, *, tau_open: float = 18.0, tau_secure: float = TAU_SECURE) -> float:
    """Half-space open / half-space close with independent endpoints (same sign convention)."""
    a = float(np.clip(a_grip, -1.0, 1.0))
    if a < 0.0:
        return float(-float(tau_open) * a)
    return float(float(tau_secure) * a)


# Default experimental map for R7 training after diagnostic selects open authority.
def grip_tau_r7(a_grip: float, *, tau_open: float = 18.0) -> float:
    if abs(float(tau_open) - abs(TAU_SECURE)) < 1e-9:
        return grip_tau_symmetric(a_grip, tau_abs=abs(TAU_SECURE))
    return grip_tau_piecewise(a_grip, tau_open=float(tau_open), tau_secure=TAU_SECURE)


MAPS = {
    "legacy": lambda a: grip_tau_legacy(a, tau_open=2.0),
    "symmetric18": lambda a: grip_tau_symmetric(a, tau_abs=18.0),
    "r7": grip_tau_r7,
}
