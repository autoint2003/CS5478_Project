"""Non-invasive phase tagging + optional M111 action wrapping around step_legal.

Does not edit Oracle source files. Patches already-imported bindings and late
imports via envs.step_legal.step_legal.
"""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

_TLS = threading.local()

# Ordered: first matching frame name wins (more specific first).
_STACK_PHASES: list[tuple[str, str]] = [
    ("correct_dx_support_transfer", "CORRECT_DX"),
    ("correct_dx_horizontal_attempt", "CORRECT_DX_HORIZONTAL"),
    ("correct_dx_verified", "CORRECT_DX_VERIFIED"),
    ("correct_dz_inward", "CORRECT_DZ_INWARD"),
    ("correct_dz_outward", "CORRECT_DZ_OUTWARD"),
    ("correct_dtheta", "CORRECT_DTHETA"),
    ("restore_fingertips_down", "RESTORE_DOWN"),
    ("run_goal_aware_axial_slip", "GOAL_AWARE_SLIP"),
    ("run_staged_axial_slip", "STAGED_SLIP"),
    ("run_tilt_phase", "TILT_PHASE"),
    ("run_roll_phase", "ROLL_PHASE"),
    ("settle_hold", "SETTLE_HOLD"),
    ("hold_and_confirm_stable", "ENTRY_HOLD"),
    ("run_final_down_handoff_gate", "FINAL_DOWN_GATE"),
    ("primitive_contact_pivot", "CONTACT_PIVOT"),
    ("run_precision", "RUN_PRECISION"),
]


def set_phase_override(name: str | None) -> None:
    _TLS.phase_override = name


def current_phase() -> str:
    ov = getattr(_TLS, "phase_override", None)
    if ov:
        return str(ov)
    matches: list[str] = []
    tilt_roll_tag: str | None = None
    outer: str | None = None
    # Fast frame walk (inspect.stack is too slow at Oracle step rates).
    frame = sys._getframe(1)
    lookup = {name: label for name, label in _STACK_PHASES}
    for _ in range(50):
        if frame is None:
            break
        fn = frame.f_code.co_name
        label = lookup.get(fn)
        if label is not None:
            if fn in ("run_tilt_phase", "run_roll_phase"):
                ph = frame.f_locals.get("phase")
                tag = f"{label}:{ph}" if ph else label
                tilt_roll_tag = tilt_roll_tag or tag
                matches.append(tag)
            else:
                matches.append(label)
                if label.startswith("CORRECT_") or label.startswith("RESTORE_"):
                    outer = outer or label
        frame = frame.f_back
    # Prefer outer skill; attach DX sub-phase tag when available.
    if outer == "CORRECT_DX" and tilt_roll_tag:
        return f"CORRECT_DX|{tilt_roll_tag}"
    if outer:
        # If slip is nested under DX/DZ, label the slip under the outer skill.
        if "GOAL_AWARE_SLIP" in matches:
            return f"{outer}|GOAL_AWARE_SLIP"
        if "SETTLE_HOLD" in matches and outer.startswith("CORRECT_"):
            return f"{outer}|SETTLE_HOLD"
        return outer
    if matches:
        return matches[0]
    return "UNKNOWN"


def _coarsen(phase: str) -> str:
    p = phase
    if "CORRECT_DX" in p:
        if "DX1" in p or "dxST_DX1" in p:
            return "DX1"
        if "DX2" in p or "dxST_DX2" in p:
            return "DX2"
        if "DX3" in p or "dxST_DX3" in p:
            return "DX3"
        if "GOAL_AWARE_SLIP" in p or "DX4" in p or "dxST_DX4" in p:
            return "DX4"
        if "DX5" in p or ("SETTLE_HOLD" in p and "CORRECT_DX" in p):
            return "DX5_BRAKE"
        if "DX6" in p or "dxST_DX6" in p:
            return "DX6"
        return "CORRECT_DX"
    if "CORRECT_DZ_INWARD" in p:
        if "GOAL_AWARE_SLIP" in p:
            return "DZ_INWARD_SLIP"
        return "CORRECT_DZ_INWARD"
    if "CORRECT_DZ_OUTWARD" in p:
        if "GOAL_AWARE_SLIP" in p:
            return "DZ_OUTWARD_SLIP"
        return "CORRECT_DZ_OUTWARD"
    if "CORRECT_DTHETA" in p or "CONTACT_PIVOT" in p:
        return "CORRECT_DTHETA"
    if "RESTORE_DOWN" in p:
        return "RESTORE_DOWN"
    if "GOAL_AWARE_SLIP" in p:
        return "GOAL_AWARE_SLIP"
    if "SETTLE_HOLD" in p:
        return "SETTLE_HOLD"
    if "ENTRY_HOLD" in p:
        return "ENTRY_HOLD"
    if "FINAL_DOWN" in p:
        return "FINAL_DOWN_GATE"
    return p


@dataclass
class StepRecord:
    t: int
    phase: str
    phase_coarse: str
    raw: np.ndarray
    recon: np.ndarray | None = None
    token: int | None = None
    residual: np.ndarray | None = None
    err: np.ndarray | None = None
    linf: float | None = None
    wlinf: float | None = None
    outside_all_balls: bool | None = None
    saturated_dims: list[str] = field(default_factory=list)


@dataclass
class StepLog:
    records: list[StepRecord] = field(default_factory=list)
    mode: str = "raw"  # raw | m111_encode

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


@contextmanager
def instrumented_oracle(
    *,
    mode: str = "raw",
    codec: Any | None = None,
    log: StepLog | None = None,
):
    """Wrap step_legal for the duration of one Oracle call.

    mode='raw': execute Oracle action as-is; log raw + offline recon if codec given.
    mode='m111_encode': encode→decode→execute decoded; log both.
    """
    log = log or StepLog(mode=mode)
    log.mode = mode
    log.clear()
    t = {"i": 0}

    import envs.step_legal as sl

    real = sl.step_legal

    def hooked(sim, action):
        a = np.asarray(action, np.float32).reshape(7).copy()
        phase = current_phase()
        coarse = _coarsen(phase)
        rec = StepRecord(t=t["i"], phase=phase, phase_coarse=coarse, raw=a)
        exec_a = a
        if codec is not None:
            info = codec.encode_decode(a)
            rec.token = info["token"]
            rec.residual = info["residual"]
            rec.recon = info["recon"]
            rec.err = info["err"]
            rec.linf = info["linf"]
            rec.wlinf = info["wlinf"]
            rec.outside_all_balls = info["outside_all_balls"]
            rec.saturated_dims = list(info["saturated_dims"])
            if mode == "m111_encode":
                exec_a = info["recon"]
        log.records.append(rec)
        t["i"] += 1
        return real(sim, exec_a)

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
