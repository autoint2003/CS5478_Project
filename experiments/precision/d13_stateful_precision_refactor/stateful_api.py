"""Public transactional Precision expert API (D13).

Conceptual surface from D11 STATEFUL_REFACTOR_PLAN. DualLoop/HoldMode are
fully transactional. Full skill-loop FSM propose/commit is not complete —
off-policy done_*/s1 remain AMBIGUOUS (see dependency audit).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    DualLoopProposal,
    TransactionalDualLoop,
)
from experiments.precision.d13_stateful_precision_refactor.hold_mode_tx import (
    HoldProposal,
    TransactionalHoldMode,
)
from experiments.precision.d13_stateful_precision_refactor.precision_state import (
    PrecisionState,
    clone_precision_state,
    initialize_precision_state,
    restore_precision_state_from_file,
    serialize_precision_state,
)


def propose_dualloop(
    state: PrecisionState, observation: dict, *, fn_target_override: float | None = None
) -> DualLoopProposal:
    """Proposal must not mutate committed DualLoop memory."""
    prop = state.dualloop.propose(observation, fn_target_override=fn_target_override)
    state.open_proposal = True
    state.last_proposed_action = np.asarray(prop.action, np.float32).copy()
    return prop


def commit_dualloop_transition(
    state: PrecisionState,
    proposal: DualLoopProposal,
    executed_action: np.ndarray,
    next_observation: dict,
    *,
    dt: float = 0.02,
) -> PrecisionState:
    """Commit exactly once per physical transition.

    On-policy (executed≈proposed): production-equivalent memory update.
    Off-policy: NEW semantics (executed grip + post-obs) — not historical Oracle.
    """
    exe = np.asarray(executed_action, np.float32).reshape(7)
    prop_a = np.asarray(proposal.action, np.float32).reshape(7)
    if np.allclose(exe, prop_a, atol=1e-5, rtol=1e-4):
        state.dualloop.commit_on_policy(proposal)
        state.semantics_mode = "on_policy"
    else:
        state.dualloop.commit_off_policy(proposal, exe, next_observation)
        state.semantics_mode = "off_policy"
    state.last_executed_action = exe.copy()
    state.open_proposal = False
    state.n_actions += 1
    state.legal_t += 1
    _ = dt  # elapsed-time hooks reserved
    return state


def propose_hold(state: PrecisionState, observation: dict) -> HoldProposal:
    if state.holdmode is None:
        from experiments.precision.d13_stateful_precision_refactor.precision_state import (
            HoldModeSnap,
        )
        from data_generation.oracles.precision.mechanics.reverse_rotation import HoldModeGrip

        state.holdmode = HoldModeSnap()
        # Attach live transactional hold on demand
        if not hasattr(state, "_hold_tx"):
            state._hold_tx = TransactionalHoldMode(hold=HoldModeGrip())  # type: ignore[attr-defined]
    hold_tx: TransactionalHoldMode = state._hold_tx  # type: ignore[attr-defined]
    return hold_tx.propose(observation)


__all__ = [
    "PrecisionState",
    "initialize_precision_state",
    "clone_precision_state",
    "serialize_precision_state",
    "restore_precision_state_from_file",
    "propose_dualloop",
    "commit_dualloop_transition",
    "propose_hold",
    "TransactionalDualLoop",
    "TransactionalHoldMode",
]
