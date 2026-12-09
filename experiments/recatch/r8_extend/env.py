"""R8 env: R7 architecture without silent finger qpos clipping."""

from __future__ import annotations

from envs.outcomes.ground_drop import arm, restore_state as restore_drop
from experiments.recatch.r6_intercept.snap import restore_r6_snap
from experiments.recatch.r7_open_audit.env import InterceptEnvR7
from experiments.recatch.r8_extend.paths import (
    CLEAR_CLOSE_LATCH,
    GRIP_MAP,
    LEGALIZE_FINGERS,
    TAU_OPEN,
)


class InterceptEnvR8(InterceptEnvR7):
    """Same as R7 but default: no qpos clip; optional close-latch clear only."""

    def __init__(self, sim, **kwargs):
        kwargs.setdefault("grip_map", GRIP_MAP)
        kwargs.setdefault("tau_open", TAU_OPEN)
        kwargs.setdefault("legalize_fingers", LEGALIZE_FINGERS)
        self.clear_close_latch = bool(kwargs.pop("clear_close_latch", CLEAR_CLOSE_LATCH))
        super().__init__(sim, **kwargs)

    def restore_entry(self, entry: dict):
        snap = entry["snap"]
        restore_r6_snap(self.sim, snap)
        restore_drop(self.sim, None)
        arm(self.sim)
        self._finger_proj_info = None
        # Causal controller handoff only — do not clip finger qpos.
        if self.clear_close_latch and self.sim.data.ctrl.size > 7:
            if float(self.sim.data.ctrl[7]) < -1e-9:
                self.sim.data.ctrl[7] = 0.0
                self._finger_proj_info = {"latch_cleared": True, "projected": False}
