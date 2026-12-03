"""Exogenous object wrench injection while production Oracle FSM stays alive.

Does NOT:
- reset or overwrite Precision FSM locals
- create a new Oracle mid-episode
- teleport qpos
- modify production decision logic

Applies bounded xfrc_applied on the free object body via a step_legal wrapper
(same patch pattern as D2 record_expert).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

import numpy as np

from experiments.precision.d2_d_only_imitation_setup.record_expert import (
    _patch_step_legal,
    _restore_step_legal,
)
from experiments.precision.d9_perturbed_oracle_imitation.paths import DT, OBJECT_WEIGHT_N


@dataclass
class PerturbationSpec:
    """Fixed exogenous wrench pulse on the object COM."""

    force_N: tuple[float, float, float]  # world-frame force
    torque_Nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    n_legal_steps: int = 5  # duration in 20ms legal steps
    start_after: int = 0  # legal steps after episode start before pulse
    # Optional: start when coarse phase first matches (overrides start_after if set)
    trigger_phase_coarse: str | None = None
    label: str = "object_xfrc_pulse"

    def impulse_Ns(self) -> float:
        f = np.linalg.norm(np.asarray(self.force_N, float))
        return float(f * self.n_legal_steps * DT)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["impulse_Ns"] = self.impulse_Ns()
        d["force_over_weight"] = float(np.linalg.norm(self.force_N) / max(1e-9, OBJECT_WEIGHT_N))
        return d


@dataclass
class PerturbationLog:
    applied_steps: list[int] = field(default_factory=list)
    trigger_legal_t: int | None = None
    phases_at_apply: list[str] = field(default_factory=list)


@contextmanager
def perturbing_oracle(
    env,
    spec: PerturbationSpec | None,
    *,
    phase_fn=None,
) -> Iterator[PerturbationLog]:
    """Wrap step_legal to inject object wrench for a finite pulse.

    If spec is None or force/torque are zero and n_legal_steps==0, acts as identity
    (still clears xfrc) — used for no-perturbation equivalence.
    """
    import envs.step_legal as sl

    real = sl.step_legal
    log = PerturbationLog()
    ctr = {"i": 0}
    armed = {"started": False, "remaining": 0}

    F = np.zeros(3, float)
    T = np.zeros(3, float)
    use = False
    if spec is not None:
        F = np.asarray(spec.force_N, float).reshape(3)
        T = np.asarray(spec.torque_Nm, float).reshape(3)
        use = bool(spec.n_legal_steps > 0 and (np.linalg.norm(F) > 0 or np.linalg.norm(T) > 0))

    def hooked(sim, action, *args, **kwargs):
        i = int(ctr["i"])
        obj = int(sim.ids.object_body)
        active = False
        if use and spec is not None:
            if not armed["started"]:
                if spec.trigger_phase_coarse and phase_fn is not None:
                    try:
                        ph = str(phase_fn() or "")
                    except Exception:
                        ph = ""
                    if ph == spec.trigger_phase_coarse or spec.trigger_phase_coarse in ph:
                        armed["started"] = True
                        armed["remaining"] = int(spec.n_legal_steps)
                        log.trigger_legal_t = i
                elif i >= int(spec.start_after):
                    armed["started"] = True
                    armed["remaining"] = int(spec.n_legal_steps)
                    log.trigger_legal_t = i
            if armed["started"] and armed["remaining"] > 0:
                active = True
                sim.data.xfrc_applied[obj, 0:3] = F
                sim.data.xfrc_applied[obj, 3:6] = T
                log.applied_steps.append(i)
                if phase_fn is not None:
                    try:
                        log.phases_at_apply.append(str(phase_fn() or "?"))
                    except Exception:
                        log.phases_at_apply.append("?")
                armed["remaining"] -= 1
            else:
                sim.data.xfrc_applied[:] = 0.0
        else:
            sim.data.xfrc_applied[:] = 0.0
        try:
            return real(sim, action, *args, **kwargs)
        finally:
            # Never leave residual wrench for subsequent DualLoop/Oracle steps
            sim.data.xfrc_applied[:] = 0.0
            if active:
                # wrench was applied for this legal window; already cleared
                pass
            ctr["i"] += 1

    _patch_step_legal(hooked)
    try:
        yield log
    finally:
        _restore_step_legal(real)
        try:
            env.sim.data.xfrc_applied[:] = 0.0
        except Exception:
            pass


def feasibility_audit() -> dict[str, Any]:
    return {
        "injection": "data.xfrc_applied[object_body] via step_legal monkeypatch",
        "body": "object (sim.ids.object_body)",
        "oracle_fsm_touched": False,
        "oracle_decision_logic_modified": False,
        "teleport_used": False,
        "new_oracle_mid_episode": False,
        "controller_memory": "DualLoop evolves normally on perturbed contacts",
        "clear_residual_xfrc": True,
        "risks": [
            "Large force can destroy bilateral contact",
            "Impulse overshoot if n_legal_steps too large",
            "Table/GROUND_DROP if Fz excessive",
        ],
        "object_weight_N": OBJECT_WEIGHT_N,
        "legal_dt_s": DT,
    }
