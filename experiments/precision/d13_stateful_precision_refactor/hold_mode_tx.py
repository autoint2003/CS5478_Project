"""Transactional HoldModeGrip: propose without mutating; commit once."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import ForcePController
from data_generation.oracles.precision.mechanics.reverse_rotation import HoldModeGrip
from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    _apply_force,
    _force_snap,
)


@dataclass
class HoldProposal:
    a: float
    fn_tgt: float
    meta: dict
    tentative_force: dict
    tentative_fn_tgt: float
    tentative_inited: bool
    pre_force: dict
    pre_fn_tgt: float
    pre_inited: bool
    committed: bool = False


@dataclass
class TransactionalHoldMode:
    hold: HoldModeGrip = field(default_factory=HoldModeGrip)
    pending: HoldProposal | None = None
    n_propose: int = 0
    n_commit: int = 0

    def snapshot(self) -> dict:
        return {
            "force": _force_snap(self.hold.ctl),
            "fn_tgt": float(self.hold._fn_tgt),
            "inited": bool(self.hold._inited),
            "fn_hold": float(self.hold.fn_hold),
            "fn_min": float(self.hold.fn_min),
            "fn_max": float(self.hold.fn_max),
            "v_slip_boost": float(self.hold.v_slip_boost),
            "a0": float(self.hold._a0),
        }

    def restore(self, snap: dict) -> None:
        _apply_force(self.hold.ctl, snap["force"])
        self.hold._fn_tgt = float(snap["fn_tgt"])
        self.hold._inited = bool(snap["inited"])
        self.pending = None

    def clone(self) -> "TransactionalHoldMode":
        other = TransactionalHoldMode(
            hold=HoldModeGrip(
                fn_hold=self.hold.fn_hold,
                fn_min=self.hold.fn_min,
                fn_max=self.hold.fn_max,
                v_slip_boost=self.hold.v_slip_boost,
                a0=self.hold._a0,
            )
        )
        other.restore(self.snapshot())
        other.n_propose = self.n_propose
        other.n_commit = self.n_commit
        return other

    def propose(self, state: dict) -> HoldProposal:
        if self.pending is not None and not self.pending.committed:
            self.pending = None
        pre_f = _force_snap(self.hold.ctl)
        pre_tgt = float(self.hold._fn_tgt)
        pre_inited = bool(self.hold._inited)

        # Work on clones
        force = ForcePController(
            kp=self.hold.ctl.kp,
            a_min=self.hold.ctl.a_min,
            a_max=self.hold.ctl.a_max,
            da_max=self.hold.ctl.da_max,
            fn_filter=self.hold.ctl.fn_filter,
            a=self.hold.ctl.a,
            fn_filt=self.hold.ctl.fn_filt,
            saturated=self.hold.ctl.saturated,
        )
        fn_tgt = pre_tgt
        inited = pre_inited
        if not inited:
            force.reset(self.hold._a0, state["fn_tot"])
            fn_tgt = float(self.hold.fn_hold)
            inited = True
        v = float(state["v_rel_norm"])
        if not state["bilateral"]:
            fn_tgt = min(self.hold.fn_max, fn_tgt + 1.0)
        elif v > self.hold.v_slip_boost:
            fn_tgt = min(self.hold.fn_max, fn_tgt + 0.35)
        elif v < 0.5 * self.hold.v_slip_boost:
            fn_tgt = max(self.hold.fn_min, 0.95 * fn_tgt + 0.05 * self.hold.fn_hold)
        a, meta = force.step(state["fn_tot"], fn_tgt)

        assert abs(self.hold.ctl.a - pre_f["a"]) < 1e-12
        assert abs(self.hold._fn_tgt - pre_tgt) < 1e-12

        prop = HoldProposal(
            a=float(a),
            fn_tgt=float(fn_tgt),
            meta={**meta, "hold_fn_tgt": fn_tgt, "v_rel_norm": v},
            tentative_force=_force_snap(force),
            tentative_fn_tgt=float(fn_tgt),
            tentative_inited=True,
            pre_force=pre_f,
            pre_fn_tgt=pre_tgt,
            pre_inited=pre_inited,
        )
        self.pending = prop
        self.n_propose += 1
        return prop

    def commit_on_policy(self, proposal: HoldProposal) -> None:
        if proposal.committed:
            raise RuntimeError("double commit")
        _apply_force(self.hold.ctl, proposal.tentative_force)
        self.hold._fn_tgt = float(proposal.tentative_fn_tgt)
        self.hold._inited = bool(proposal.tentative_inited)
        proposal.committed = True
        self.pending = None
        self.n_commit += 1

    def commit_off_policy(
        self,
        proposal: HoldProposal,
        executed_grip_a: float,
        post_obs: dict,
    ) -> dict[str, Any]:
        """NEW off-policy: update hold memory from post-obs + executed grip."""
        if proposal.committed:
            raise RuntimeError("double commit")
        _apply_force(self.hold.ctl, proposal.pre_force)
        self.hold._fn_tgt = float(proposal.pre_fn_tgt)
        self.hold._inited = bool(proposal.pre_inited)
        if not self.hold._inited:
            self.hold.reset(float(post_obs["fn_tot"]))
        v = float(post_obs.get("v_rel_norm", 0.0))
        if not post_obs.get("bilateral", True):
            self.hold._fn_tgt = min(self.hold.fn_max, self.hold._fn_tgt + 1.0)
        elif v > self.hold.v_slip_boost:
            self.hold._fn_tgt = min(self.hold.fn_max, self.hold._fn_tgt + 0.35)
        elif v < 0.5 * self.hold.v_slip_boost:
            self.hold._fn_tgt = max(
                self.hold.fn_min, 0.95 * self.hold._fn_tgt + 0.05 * self.hold.fn_hold
            )
        self.hold.ctl.step(float(post_obs["fn_tot"]), float(self.hold._fn_tgt))
        self.hold.ctl.a = float(
            np.clip(executed_grip_a, self.hold.ctl.a_min, self.hold.ctl.a_max)
        )
        proposal.committed = True
        self.pending = None
        self.n_commit += 1
        return {"mode": "off_policy", "executed_grip": float(executed_grip_a)}
