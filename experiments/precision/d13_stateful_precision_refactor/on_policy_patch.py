"""Monkeypatch DualLoop/HoldMode to propose→commit_on_policy (identity path).

When every executed action equals the proposed action, this must reproduce
production DualLoopController.step / HoldModeGrip.step bit-for-bit.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import numpy as np

import data_generation.oracles.precision.mechanics.dual_loop as dl
import data_generation.oracles.precision.mechanics.reverse_rotation as rr
from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    TransactionalDualLoop,
)
from experiments.precision.d13_stateful_precision_refactor.hold_mode_tx import (
    TransactionalHoldMode,
)


def _dualloop_step_tx(self, state: dict, *, fn_target_override: float | None = None):
    wrap = TransactionalDualLoop(ctl=self)
    prop = wrap.propose(state, fn_target_override=fn_target_override)
    wrap.commit_on_policy(prop)
    return prop.action, prop.meta


def _hold_step_tx(self, state: dict):
    wrap = TransactionalHoldMode(hold=self)
    prop = wrap.propose(state)
    wrap.commit_on_policy(prop)
    return prop.a, prop.fn_tgt, prop.meta


@contextmanager
def patched_on_policy_controllers() -> Iterator[dict]:
    """Replace production .step with transactional on-policy commit."""
    real_dl = dl.DualLoopController.step
    real_hold = rr.HoldModeGrip.step
    dl.DualLoopController.step = _dualloop_step_tx  # type: ignore[assignment]
    rr.HoldModeGrip.step = _hold_step_tx  # type: ignore[assignment]
    stats = {"active": True}
    try:
        yield stats
    finally:
        dl.DualLoopController.step = real_dl  # type: ignore[assignment]
        rr.HoldModeGrip.step = real_hold  # type: ignore[assignment]
        stats["active"] = False


def assert_dualloop_unit_equivalence(n: int = 40, seed: int = 0) -> dict:
    """Synthetic obs stream: production step vs propose+commit_on_policy."""
    rng = np.random.default_rng(seed)
    prod = dl.DualLoopController()
    prod.reset(a0=0.9, fn0=8.0, fn_target=6.0)
    tx_ctl = dl.DualLoopController()
    tx_ctl.reset(a0=0.9, fn0=8.0, fn_target=6.0)
    wrap = TransactionalDualLoop(ctl=tx_ctl)

    max_a = 0.0
    max_mem = 0.0
    for _ in range(n):
        state = {
            "fn_tot": float(rng.uniform(3.0, 14.0)),
            "v_x": float(rng.uniform(-0.01, 0.01)),
            "v_y": 0.0,
            "v_z": float(rng.uniform(-0.005, 0.005)),
            "bilateral": bool(rng.random() > 0.05),
        }
        state["v_rel_h"] = [state["v_x"], state["v_y"], state["v_z"]]
        a0, m0 = prod.step(state)
        prop = wrap.propose(state)
        # Propose must not mutate wrap.ctl relative to pre-propose... commit applies
        wrap.commit_on_policy(prop)
        a1 = prop.action
        d = float(np.max(np.abs(np.asarray(a0) - np.asarray(a1))))
        max_a = max(max_a, d)
        max_mem = max(
            max_mem,
            abs(prod.force.a - tx_ctl.force.a),
            abs(prod.force.fn_filt - tx_ctl.force.fn_filt),
            abs(prod.slip.fn_target - tx_ctl.slip.fn_target),
            abs(prod.slip.stick_count - tx_ctl.slip.stick_count),
            abs(prod.slip.slip_count - tx_ctl.slip.slip_count),
        )

    # Repeated propose without commit
    wrap2 = TransactionalDualLoop()
    wrap2.ctl.reset(a0=1.0, fn0=5.0, fn_target=6.0)
    snap = wrap2.snapshot()
    st = {
        "fn_tot": 7.0,
        "v_x": -0.001,
        "v_y": 0.0,
        "v_z": 0.0,
        "v_rel_h": [-0.001, 0.0, 0.0],
        "bilateral": True,
    }
    p1 = wrap2.propose(st)
    p2 = wrap2.propose(st)
    assert abs(wrap2.ctl.force.a - snap["force"]["a"]) < 1e-12
    assert abs(wrap2.ctl.slip.fn_target - snap["slip"]["fn_target"]) < 1e-12
    assert np.allclose(p1.action, p2.action)

    return {
        "pass": max_a < 1e-9 and max_mem < 1e-9,
        "max_action_abs": max_a,
        "max_memory_abs": max_mem,
        "n_steps": n,
        "repeated_propose_no_commit_ok": True,
    }
