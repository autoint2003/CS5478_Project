"""Non-invasive step_legal wrapping with physics logging + intervention policies."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from experiments.precision.d1_m111_fidelity_attribution.policies import (
    InterventionPolicy,
    apply_policy,
)

# Reuse D0 stack-phase tagging (imported, not copied into Oracle sources).
from experiments.precision.d0_m111_oracle_expressivity.phase_instrumentation import (
    _coarsen,
    current_phase,
)


@dataclass
class StepRecord:
    t: int
    phase: str
    phase_coarse: str
    raw: np.ndarray
    recon: np.ndarray | None = None
    executed: np.ndarray | None = None
    token: int | None = None
    residual: np.ndarray | None = None
    err: np.ndarray | None = None
    linf: float | None = None
    wlinf: float | None = None
    outside_all_balls: bool | None = None
    saturated_dims: list[str] = field(default_factory=list)
    used_raw_bypass: bool = False
    physics: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepLog:
    records: list[StepRecord] = field(default_factory=list)
    policy_name: str = "raw"

    def clear(self) -> None:
        self.records.clear()


def _patch_step_legal(hook: Callable) -> Callable:
    import envs.step_legal as sl

    original = sl.step_legal
    sl.step_legal = hook  # type: ignore[assignment]
    for _name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            if getattr(mod, "step_legal", None) is original:
                setattr(mod, "step_legal", hook)
        except Exception:
            continue
    return original


def _restore_step_legal(original: Callable) -> None:
    import envs.step_legal as sl

    current = sl.step_legal
    sl.step_legal = original  # type: ignore[assignment]
    for _name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            if getattr(mod, "step_legal", None) is current:
                setattr(mod, "step_legal", original)
        except Exception:
            continue


def _physics_snapshot(sim) -> dict[str, Any]:
    s = sample_state(sim)
    return {
        "e_signed_mm": [float(x) for x in s["e_signed_mm"]],
        "e_pos_mm": float(s["e_pos_mm"]),
        "dtheta_deg": float(s["e_theta_deg"]),
        "bilateral": bool(s["bilateral"]),
        "fn_L": float(s["fn_L"]),
        "fn_R": float(s["fn_R"]),
        "fn_tot": float(s["fn_tot"]),
        "ft_tot": float(s["ft_tot"]),
        "v_rel_h": [float(x) for x in s["v_rel_h"]],
        "v_rel_norm": float(s["v_rel_norm"]),
        "w_rel_norm": float(s["w_rel_norm"]),
        "nL": int(s["nL"]),
        "nR": int(s["nR"]),
        "grip_ctrl": float(s["grip_ctrl"]),
        "obj_z": float(s.get("obj_z") or 0.0) if "obj_z" in s else None,
    }


@contextmanager
def instrumented_oracle(
    *,
    policy: InterventionPolicy,
    codec: Any | None,
    log: StepLog | None = None,
):
    """Wrap step_legal for one Oracle call under an InterventionPolicy."""
    log = log or StepLog(policy_name=policy.name)
    log.policy_name = policy.name
    log.clear()
    t = {"i": 0}

    import envs.step_legal as sl

    real = sl.step_legal
    need_codec = (not policy.use_raw) and policy.use_m111

    def hooked(sim, action):
        a = np.asarray(action, np.float32).reshape(7).copy()
        phase = current_phase()
        coarse = _coarsen(phase)
        rec = StepRecord(t=t["i"], phase=phase, phase_coarse=coarse, raw=a)
        info = None
        recon = None
        outside = False
        if codec is not None and (need_codec or True):
            # Always encode for diagnostics when codec present, even on raw arm.
            info = codec.encode_decode(a)
            recon = info["recon"]
            outside = bool(info["outside_all_balls"])
            rec.token = info["token"]
            rec.residual = info["residual"]
            rec.recon = recon
            rec.err = info["err"]
            rec.linf = info["linf"]
            rec.wlinf = info["wlinf"]
            rec.outside_all_balls = outside
            rec.saturated_dims = list(info["saturated_dims"])

        if policy.use_raw or not policy.use_m111:
            exec_a = a
            used_raw = True
        else:
            if recon is None:
                raise RuntimeError("M111 recon missing for hybrid policy")
            exec_a = apply_policy(
                policy=policy,
                raw=a,
                recon=recon,
                outside_all_balls=outside,
                phase_coarse=coarse,
            )
            used_raw = bool(np.allclose(exec_a, a))
        rec.executed = exec_a.copy()
        rec.used_raw_bypass = used_raw and (not policy.use_raw)
        out = real(sim, exec_a)
        if policy.log_physics:
            try:
                rec.physics = _physics_snapshot(sim)
            except Exception as exc:  # pragma: no cover
                rec.physics = {"error": str(exc)}
        log.records.append(rec)
        t["i"] += 1
        return out

    _patch_step_legal(hooked)
    try:
        yield log
    finally:
        _restore_step_legal(real)


def phase_sequence(log: StepLog) -> list[str]:
    seq: list[str] = []
    for r in log.records:
        if not seq or seq[-1] != r.phase_coarse:
            seq.append(r.phase_coarse)
    return seq


def transition_events(log: StepLog) -> list[dict[str, Any]]:
    ev: list[dict[str, Any]] = []
    prev = None
    for r in log.records:
        if prev is None:
            prev = r.phase_coarse
            continue
        if r.phase_coarse != prev:
            ev.append({"t": r.t, "from": prev, "to": r.phase_coarse})
            prev = r.phase_coarse
    return ev
