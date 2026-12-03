"""Part 1 — Explicit PrecisionState (all persistent controller memory)."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    TransactionalDualLoop,
)


@dataclass
class HoldModeSnap:
    fn_hold: float = 13.0
    fn_min: float = 10.0
    fn_max: float = 16.0
    v_slip_boost: float = 0.0015
    _fn_tgt: float = 13.0
    _a0: float = 0.85
    _inited: bool = False
    force: dict = field(default_factory=dict)


@dataclass
class PrecisionState:
    """Explicit persistent Precision Oracle memory.

    FSM fields mirror run_precision locals. DualLoop is transactional.
    Off-policy updates to done_* are gated by observed completion (Part 4).
    """

    # Episode identity
    plan_id: str = "D"
    legal_t: int = 0

    # FSM flags (run_precision locals)
    done_dtheta: bool = False
    done_dx: bool = False
    done_dz: bool = False
    dtheta_attempts: int = 0
    reconfigure_attempts: int = 0
    reconfigure_done: bool = False
    s1_state: dict | None = None
    stagnant: bool = False
    last_signature: Any = None
    cycle: int = 0
    action_budget: int = 2500
    n_actions: int = 0

    fsm_planned: list = field(default_factory=list)
    fsm_executed: list = field(default_factory=list)
    phase_coarse: str | None = None

    # Controllers
    dualloop: TransactionalDualLoop = field(default_factory=TransactionalDualLoop)
    holdmode: HoldModeSnap | None = None

    # Capture pointer (physics restored separately)
    capture_blob: Any = None

    # Bookkeeping
    open_proposal: bool = False
    last_proposed_action: np.ndarray | None = None
    last_executed_action: np.ndarray | None = None
    semantics_mode: str = "on_policy"  # or off_policy

    def clone(self) -> "PrecisionState":
        other = PrecisionState(
            plan_id=self.plan_id,
            legal_t=self.legal_t,
            done_dtheta=self.done_dtheta,
            done_dx=self.done_dx,
            done_dz=self.done_dz,
            dtheta_attempts=self.dtheta_attempts,
            reconfigure_attempts=self.reconfigure_attempts,
            reconfigure_done=self.reconfigure_done,
            s1_state=deepcopy(self.s1_state),
            stagnant=self.stagnant,
            last_signature=deepcopy(self.last_signature),
            cycle=self.cycle,
            action_budget=self.action_budget,
            n_actions=self.n_actions,
            fsm_planned=list(self.fsm_planned),
            fsm_executed=list(self.fsm_executed),
            phase_coarse=self.phase_coarse,
            dualloop=self.dualloop.clone(),
            holdmode=deepcopy(self.holdmode),
            capture_blob=self.capture_blob,
            open_proposal=False,
            last_proposed_action=(
                None
                if self.last_proposed_action is None
                else np.asarray(self.last_proposed_action).copy()
            ),
            last_executed_action=(
                None
                if self.last_executed_action is None
                else np.asarray(self.last_executed_action).copy()
            ),
            semantics_mode=self.semantics_mode,
        )
        return other

    def to_serializable(self) -> dict[str, Any]:
        d = {
            "plan_id": self.plan_id,
            "legal_t": self.legal_t,
            "done_dtheta": self.done_dtheta,
            "done_dx": self.done_dx,
            "done_dz": self.done_dz,
            "dtheta_attempts": self.dtheta_attempts,
            "reconfigure_attempts": self.reconfigure_attempts,
            "reconfigure_done": self.reconfigure_done,
            "s1_state": self.s1_state,
            "stagnant": self.stagnant,
            "cycle": self.cycle,
            "action_budget": self.action_budget,
            "n_actions": self.n_actions,
            "fsm_planned": list(self.fsm_planned),
            "fsm_executed": list(self.fsm_executed),
            "phase_coarse": self.phase_coarse,
            "dualloop": self.dualloop.snapshot(),
            "holdmode": asdict(self.holdmode) if self.holdmode else None,
            "semantics_mode": self.semantics_mode,
            "open_proposal": self.open_proposal,
        }
        return d

    @staticmethod
    def from_serializable(d: dict) -> "PrecisionState":
        st = PrecisionState()
        for k in (
            "plan_id",
            "legal_t",
            "done_dtheta",
            "done_dx",
            "done_dz",
            "dtheta_attempts",
            "reconfigure_attempts",
            "reconfigure_done",
            "stagnant",
            "cycle",
            "action_budget",
            "n_actions",
            "phase_coarse",
            "semantics_mode",
        ):
            if k in d:
                setattr(st, k, d[k])
        st.s1_state = deepcopy(d.get("s1_state"))
        st.fsm_planned = list(d.get("fsm_planned") or [])
        st.fsm_executed = list(d.get("fsm_executed") or [])
        if d.get("dualloop"):
            st.dualloop.restore(d["dualloop"])
        if d.get("holdmode"):
            st.holdmode = HoldModeSnap(**{k: v for k, v in d["holdmode"].items() if k in HoldModeSnap.__dataclass_fields__})
        return st


def initialize_precision_state(
    *,
    plan_id: str = "D",
    action_budget: int = 2500,
    capture_blob: Any = None,
) -> PrecisionState:
    return PrecisionState(
        plan_id=plan_id,
        action_budget=int(action_budget),
        capture_blob=capture_blob,
    )


def clone_precision_state(state: PrecisionState) -> PrecisionState:
    return state.clone()


def serialize_precision_state(state: PrecisionState, path) -> None:
    path = __import__("pathlib").Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_serializable(), indent=2, default=str), encoding="utf-8")


def restore_precision_state_from_file(path) -> PrecisionState:
    d = json.loads(__import__("pathlib").Path(path).read_text(encoding="utf-8"))
    return PrecisionState.from_serializable(d)
