"""Part B1 — Experimental action interception + DualLoop propose instrumentation.

Does NOT modify production Oracle decision logic.
Hook only sees proposed action at step_legal and may substitute execution.
DualLoop instrumentation proves propose-before-execute mutation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal

import numpy as np

Mode = Literal["identity", "encoded", "scripted", "learner"]


@dataclass
class InterceptLog:
    proposed: list[np.ndarray] = field(default_factory=list)
    executed: list[np.ndarray] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)
    dualloop_pre_exec: list[dict] = field(default_factory=list)
    n_mismatch: int = 0
    substitute_steps: list[int] = field(default_factory=list)


@dataclass
class InterceptConfig:
    mode: Mode = "identity"
    # scripted: fixed action or additive delta
    scripted_action: np.ndarray | None = None
    scripted_delta: np.ndarray | None = None
    # which legal steps to substitute (None = all after start)
    substitute_after: int = 0
    substitute_n: int | None = None  # None = until end once started
    substitute_every: int = 1
    # learner callback: (t, proposed) -> action
    learner_fn: Callable[[int, np.ndarray], np.ndarray] | None = None
    # encoded: M111 codec
    codec: Any | None = None
    rho: float = 0.45


@contextmanager
def instrument_dualloop(log: InterceptLog) -> Iterator[None]:
    """Wrap DualLoopController.step to record propose-time mutations."""
    from data_generation.oracles.precision.mechanics import dual_loop as dl

    real = dl.DualLoopController.step

    def wrapped(self, state, *, fn_target_override=None):
        # snapshot before
        before = {
            "a": float(self.force.a),
            "fn_filt": float(self.force.fn_filt),
            "fn_target": float(self.slip.fn_target),
            "stick": int(self.slip.stick_count),
            "slip": int(self.slip.slip_count),
        }
        action, meta = real(self, state, fn_target_override=fn_target_override)
        after = {
            "a": float(self.force.a),
            "fn_filt": float(self.force.fn_filt),
            "fn_target": float(self.slip.fn_target),
            "stick": int(self.slip.stick_count),
            "slip": int(self.slip.slip_count),
        }
        log.dualloop_pre_exec.append(
            {
                "before": before,
                "after": after,
                "proposed_grip_a": float(meta.get("a", after["a"])),
                "mutated_before_step_legal": (
                    before["a"] != after["a"]
                    or before["fn_filt"] != after["fn_filt"]
                    or before["fn_target"] != after["fn_target"]
                    or before["stick"] != after["stick"]
                    or before["slip"] != after["slip"]
                ),
            }
        )
        return action, meta

    dl.DualLoopController.step = wrapped  # type: ignore[assignment]
    try:
        yield
    finally:
        dl.DualLoopController.step = real  # type: ignore[assignment]


@contextmanager
def intercepting_step_legal(cfg: InterceptConfig) -> Iterator[InterceptLog]:
    """Replace step_legal execution action according to cfg.mode."""
    import envs.step_legal as sl
    import sys

    real = sl.step_legal
    log = InterceptLog()
    ctr = {"i": 0}
    sub_left = {"n": cfg.substitute_n}

    def choose(t: int, proposed: np.ndarray) -> tuple[np.ndarray, str]:
        prop = np.asarray(proposed, np.float32).reshape(7).copy()
        do_sub = t >= cfg.substitute_after and (
            sub_left["n"] is None or sub_left["n"] > 0
        )
        if do_sub and cfg.substitute_every > 1 and ((t - cfg.substitute_after) % cfg.substitute_every) != 0:
            do_sub = False
        if not do_sub or cfg.mode == "identity":
            return prop, "identity"
        if cfg.mode == "encoded":
            if cfg.codec is None:
                raise RuntimeError("encoded mode requires codec")
            info = cfg.codec.encode_decode(prop)
            exe = np.asarray(info["recon"], np.float32).reshape(7)
            return exe, "encoded"
        if cfg.mode == "scripted":
            if cfg.scripted_action is not None:
                exe = np.asarray(cfg.scripted_action, np.float32).reshape(7).copy()
            elif cfg.scripted_delta is not None:
                exe = prop + np.asarray(cfg.scripted_delta, np.float32).reshape(7)
            else:
                # open grip slightly / zero wrist rates — bounded substitution
                exe = prop.copy()
                exe[3:6] *= 0.0
                exe[6] = float(np.clip(exe[6] - 0.15, 0.0, 1.0))
            if sub_left["n"] is not None:
                sub_left["n"] -= 1
            return exe.astype(np.float32), "scripted"
        if cfg.mode == "learner":
            if cfg.learner_fn is None:
                raise RuntimeError("learner mode requires learner_fn")
            exe = np.asarray(cfg.learner_fn(t, prop), np.float32).reshape(7)
            if sub_left["n"] is not None:
                sub_left["n"] -= 1
            return exe, "learner"
        return prop, "identity"

    def hooked(sim, action):
        t = ctr["i"]
        proposed = np.asarray(action, np.float32).reshape(7).copy()
        executed, mode = choose(t, proposed)
        log.proposed.append(proposed)
        log.executed.append(executed.copy())
        log.modes.append(mode)
        if not np.allclose(proposed, executed, atol=1e-8):
            log.n_mismatch += 1
            log.substitute_steps.append(t)
        ctr["i"] += 1
        return real(sim, executed)

    # Patch module + aliases (same pattern as D2)
    sl.step_legal = hooked  # type: ignore[assignment]
    for _name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            if getattr(mod, "step_legal", None) is real:
                setattr(mod, "step_legal", hooked)
        except Exception:
            continue
    try:
        yield log
    finally:
        sl.step_legal = real  # type: ignore[assignment]
        for _name, mod in list(sys.modules.items()):
            if mod is None:
                continue
            try:
                if getattr(mod, "step_legal", None) is hooked:
                    setattr(mod, "step_legal", real)
            except Exception:
                continue
