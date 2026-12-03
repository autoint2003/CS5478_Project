"""Transactional DualLoop: propose does not mutate; commit applies once.

On-policy commit (executed==proposed) reproduces production DualLoopController.step
memory updates (pre-obs based).

Off-policy commit uses newly defined semantics (executed grip + post-obs feedback).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import (
    DualLoopController,
    ForcePController,
    SlipOuterLoop,
    make_action,
)


def _force_snap(f: ForcePController) -> dict:
    return {
        "a": float(f.a),
        "fn_filt": float(f.fn_filt),
        "saturated": bool(f.saturated),
        "kp": float(f.kp),
        "a_min": float(f.a_min),
        "a_max": float(f.a_max),
        "da_max": float(f.da_max),
        "fn_filter": float(f.fn_filter),
    }


def _slip_snap(s: SlipOuterLoop) -> dict:
    return {
        "fn_target": float(s.fn_target),
        "stick_count": int(s.stick_count),
        "slip_count": int(s.slip_count),
        "vx_target": float(s.vx_target),
        "fn_min": float(s.fn_min),
        "fn_max": float(s.fn_max),
        "kn": float(s.kn),
        "hysteresis_n": float(s.hysteresis_n),
        "slip_axis": tuple(s.slip_axis),
    }


def _apply_force(f: ForcePController, snap: dict) -> None:
    f.a = float(snap["a"])
    f.fn_filt = float(snap["fn_filt"])
    f.saturated = bool(snap["saturated"])


def _apply_slip(s: SlipOuterLoop, snap: dict) -> None:
    s.fn_target = float(snap["fn_target"])
    s.stick_count = int(snap["stick_count"])
    s.slip_count = int(snap["slip_count"])
    s.slip_axis = tuple(snap["slip_axis"])


@dataclass
class DualLoopProposal:
    """Immutable proposal; does not share mutable controller state."""

    action: np.ndarray
    meta: dict
    tentative_force: dict
    tentative_slip: dict
    pre_force: dict
    pre_slip: dict
    committed: bool = False


@dataclass
class TransactionalDualLoop:
    """Wrapper around DualLoopController with propose/commit semantics."""

    ctl: DualLoopController = field(default_factory=DualLoopController)
    pending: DualLoopProposal | None = None
    n_propose: int = 0
    n_commit: int = 0
    n_abort: int = 0

    def snapshot(self) -> dict:
        return {
            "force": _force_snap(self.ctl.force),
            "slip": _slip_snap(self.ctl.slip),
            "use_slip": bool(self.ctl.use_slip),
            "pending": None if self.pending is None else "pending",
        }

    def restore(self, snap: dict) -> None:
        _apply_force(self.ctl.force, snap["force"])
        _apply_slip(self.ctl.slip, snap["slip"])
        self.ctl.use_slip = bool(snap.get("use_slip", True))
        self.pending = None

    def clone(self) -> "TransactionalDualLoop":
        other = TransactionalDualLoop(ctl=DualLoopController(use_slip=self.ctl.use_slip))
        other.restore(self.snapshot())
        other.n_propose = self.n_propose
        other.n_commit = self.n_commit
        other.n_abort = self.n_abort
        return other

    def propose(self, state: dict, *, fn_target_override: float | None = None) -> DualLoopProposal:
        """Compute action without mutating committed controller memory."""
        if self.pending is not None and not self.pending.committed:
            # repeated propose: discard prior tentative (must not advance committed)
            self.n_abort += 1
            self.pending = None

        pre_f = _force_snap(self.ctl.force)
        pre_s = _slip_snap(self.ctl.slip)

        # Work on clones
        force = ForcePController(
            kp=self.ctl.force.kp,
            a_min=self.ctl.force.a_min,
            a_max=self.ctl.force.a_max,
            da_max=self.ctl.force.da_max,
            fn_filter=self.ctl.force.fn_filter,
            a=self.ctl.force.a,
            fn_filt=self.ctl.force.fn_filt,
            saturated=self.ctl.force.saturated,
        )
        slip = SlipOuterLoop(
            vx_target=self.ctl.slip.vx_target,
            fn_min=self.ctl.slip.fn_min,
            fn_max=self.ctl.slip.fn_max,
            kn=self.ctl.slip.kn,
            hysteresis_n=self.ctl.slip.hysteresis_n,
            fn_target=self.ctl.slip.fn_target,
            stick_count=self.ctl.slip.stick_count,
            slip_count=self.ctl.slip.slip_count,
            slip_axis=tuple(self.ctl.slip.slip_axis),
        )

        if fn_target_override is not None:
            fn_tgt = float(fn_target_override)
            slip_meta = {"mode": "override", "fn_target": fn_tgt}
        elif self.ctl.use_slip:
            axis = np.asarray(slip.slip_axis, float)
            v = np.asarray(
                state.get("v_rel_h", [state["v_x"], state.get("v_y", 0.0), state.get("v_z", 0.0)]),
                float,
            )
            v_along = float(np.dot(v, axis))
            fn_tgt, slip_meta = slip.step(v_along, state["bilateral"])
        else:
            fn_tgt = slip.fn_target
            slip_meta = {"mode": "force_only", "fn_target": fn_tgt}

        a, fmeta = force.step(state["fn_tot"], fn_tgt)
        action = make_action([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], a)
        meta = {"force": fmeta, "slip": slip_meta, "a": a, "fn_target": fn_tgt}

        # Verify committed controller unchanged
        assert abs(self.ctl.force.a - pre_f["a"]) < 1e-12
        assert abs(self.ctl.force.fn_filt - pre_f["fn_filt"]) < 1e-12
        assert abs(self.ctl.slip.fn_target - pre_s["fn_target"]) < 1e-12
        assert self.ctl.slip.stick_count == pre_s["stick_count"]

        prop = DualLoopProposal(
            action=np.asarray(action, np.float32).copy(),
            meta=meta,
            tentative_force=_force_snap(force),
            tentative_slip=_slip_snap(slip),
            pre_force=pre_f,
            pre_slip=pre_s,
        )
        self.pending = prop
        self.n_propose += 1
        return prop

    def commit_on_policy(self, proposal: DualLoopProposal) -> None:
        """Apply pre-obs tentative memory — bit-equivalent to production .step()."""
        if proposal.committed:
            raise RuntimeError("double commit")
        _apply_force(self.ctl.force, proposal.tentative_force)
        _apply_slip(self.ctl.slip, proposal.tentative_slip)
        proposal.committed = True
        self.pending = None
        self.n_commit += 1

    def commit_off_policy(
        self,
        proposal: DualLoopProposal,
        executed_action: np.ndarray,
        post_obs: dict,
    ) -> dict[str, Any]:
        """NEW off-policy semantics (documented, not production-equivalent).

        - grip memory a ← executed a[6]
        - fn_filt updated from post_obs.fn_tot toward current fn_target
        - slip loop stepped on post_obs v_along / bilateral
        - does NOT mark proposal.action as having been executed
        """
        if proposal.committed:
            raise RuntimeError("double commit")
        exe = np.asarray(executed_action, np.float32).reshape(7)
        # Start from pre-commit snapshot (not tentative proposed path)
        _apply_force(self.ctl.force, proposal.pre_force)
        _apply_slip(self.ctl.slip, proposal.pre_slip)

        # Slip update from POST observation
        if self.ctl.use_slip:
            axis = np.asarray(self.ctl.slip.slip_axis, float)
            v = np.asarray(
                post_obs.get(
                    "v_rel_h",
                    [post_obs.get("v_x", 0.0), post_obs.get("v_y", 0.0), post_obs.get("v_z", 0.0)],
                ),
                float,
            )
            v_along = float(np.dot(v, axis))
            self.ctl.slip.step(v_along, bool(post_obs.get("bilateral", True)))

        # Force update from POST Fn, then override a with executed grip channel
        self.ctl.force.step(float(post_obs["fn_tot"]), float(self.ctl.slip.fn_target))
        self.ctl.force.a = float(np.clip(exe[6], self.ctl.force.a_min, self.ctl.force.a_max))

        proposal.committed = True
        self.pending = None
        self.n_commit += 1
        return {
            "mode": "off_policy",
            "executed_grip": float(exe[6]),
            "proposed_grip": float(proposal.action[6]),
            "post_fn_tot": float(post_obs["fn_tot"]),
        }

    def abort_pending(self) -> None:
        if self.pending is not None and not self.pending.committed:
            self.n_abort += 1
        self.pending = None


def production_step_equivalent(ctl: DualLoopController, state: dict, **kw) -> tuple[np.ndarray, dict]:
    """Reference: call production DualLoopController.step (mutates)."""
    return ctl.step(state, **kw)
