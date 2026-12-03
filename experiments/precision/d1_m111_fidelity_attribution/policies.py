"""Online intervention policies for M111 vs raw Oracle action mixing.

Policies never edit the Oracle FSM. They only choose which 7-D command is
passed to step_legal after the Oracle proposes its continuous action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet

import numpy as np

DIM_VX, DIM_VY, DIM_VZ = 0, 1, 2
DIM_WX, DIM_WY, DIM_WZ = 3, 4, 5
DIM_GRIP = 6

ANGULAR_DIMS = (DIM_WX, DIM_WY, DIM_WZ)
VY_GRIP = (DIM_VY, DIM_GRIP)

# Coarse phases used by D0 instrumentation.
DX_PHASES = frozenset({"CORRECT_DX", "DX1", "DX2", "DX3", "DX4", "DX5_BRAKE", "DX6"})
DZ_PHASES = frozenset(
    {"CORRECT_DZ_INWARD", "CORRECT_DZ_OUTWARD", "DZ_INWARD_SLIP", "DZ_OUTWARD_SLIP"}
)
SLIP_PHASES = frozenset(
    {"DZ_INWARD_SLIP", "DZ_OUTWARD_SLIP", "GOAL_AWARE_SLIP", "DX4"}
)
ENTRY_SETTLE = frozenset({"ENTRY_HOLD", "SETTLE_HOLD", "RESTORE_DOWN", "FINAL_DOWN_GATE"})
DTHETA_PHASES = frozenset({"CORRECT_DTHETA"})


@dataclass(frozen=True)
class InterventionPolicy:
    name: str
    use_raw: bool = False
    use_m111: bool = True
    keep_raw_dims: tuple[int, ...] = ()
    keep_raw_if_outside: bool = False
    keep_raw_phases: FrozenSet[str] = field(default_factory=frozenset)
    rho: float | None = None  # None → frozen baseline 0.35
    log_physics: bool = True

    def describe(self) -> dict:
        return {
            "name": self.name,
            "use_raw": self.use_raw,
            "use_m111": self.use_m111,
            "keep_raw_dims": list(self.keep_raw_dims),
            "keep_raw_if_outside": self.keep_raw_if_outside,
            "keep_raw_phases": sorted(self.keep_raw_phases),
            "rho": self.rho,
        }


def apply_policy(
    *,
    policy: InterventionPolicy,
    raw: np.ndarray,
    recon: np.ndarray | None,
    outside_all_balls: bool,
    phase_coarse: str,
) -> np.ndarray:
    """Return the action that will be executed under ``policy``."""
    a = np.asarray(raw, np.float32).reshape(7).copy()
    if policy.use_raw or not policy.use_m111:
        return a
    if recon is None:
        raise RuntimeError(f"policy {policy.name} requires M111 recon")
    exec_a = np.asarray(recon, np.float32).reshape(7).copy()

    if phase_coarse in policy.keep_raw_phases:
        return a
    if policy.keep_raw_if_outside and outside_all_balls:
        return a
    for d in policy.keep_raw_dims:
        exec_a[int(d)] = a[int(d)]
    return exec_a


def channel_arms(rho: float | None = None) -> list[InterventionPolicy]:
    """Part 2 arms A–G."""
    r = rho
    return [
        InterventionPolicy(name="A_raw", use_raw=True, use_m111=False, rho=r),
        InterventionPolicy(name="B_m111", use_m111=True, rho=r),
        InterventionPolicy(name="C_m111_raw_vy", keep_raw_dims=(DIM_VY,), rho=r),
        InterventionPolicy(name="D_m111_raw_grip", keep_raw_dims=(DIM_GRIP,), rho=r),
        InterventionPolicy(name="E_m111_raw_vy_grip", keep_raw_dims=VY_GRIP, rho=r),
        InterventionPolicy(name="F_m111_raw_angular", keep_raw_dims=ANGULAR_DIMS, rho=r),
        InterventionPolicy(name="G_m111_raw_outside_ball", keep_raw_if_outside=True, rho=r),
    ]


def phase_arms(rho: float | None = None) -> list[InterventionPolicy]:
    """Part 3 phase-bypass arms (raw only during named phases)."""
    r = rho
    return [
        InterventionPolicy(
            name="P_raw_CORRECT_DTHETA",
            keep_raw_phases=DTHETA_PHASES,
            rho=r,
        ),
        InterventionPolicy(
            name="P_raw_CORRECT_DX",
            keep_raw_phases=DX_PHASES,
            rho=r,
        ),
        InterventionPolicy(
            name="P_raw_CORRECT_DZ",
            keep_raw_phases=DZ_PHASES,
            rho=r,
        ),
        InterventionPolicy(
            name="P_raw_SLIP",
            keep_raw_phases=SLIP_PHASES,
            rho=r,
        ),
        InterventionPolicy(
            name="P_raw_ENTRY_SETTLE",
            keep_raw_phases=ENTRY_SETTLE,
            rho=r,
        ),
    ]


def rho_arms(rhos: tuple[float, ...] = (0.35, 0.45, 0.50)) -> list[InterventionPolicy]:
    return [
        InterventionPolicy(name=f"RHO_{r:.2f}", use_m111=True, rho=float(r))
        for r in rhos
    ]
