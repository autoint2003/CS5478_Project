"""Part E — Explicit stateful Oracle API refactor plan (+ optional thin prototype stub)."""

from __future__ import annotations

from typing import Any

from experiments.precision.d11_stateful_oracle_interface.io_util import write_json
from experiments.precision.d11_stateful_oracle_interface.paths import OUT


def write_refactor_plan() -> dict[str, Any]:
    plan = {
        "status": "plan_only_no_production_change",
        "why_not_full_prototype_in_d11": (
            "DualLoop/HoldModeGrip and run_precision skill loop require coordinated "
            "propose/commit splits across many primitives. A partial prototype that "
            "only wraps step_legal cannot validate off-policy FSM semantics. "
            "D11 delivers a concrete API + validation checklist; implementation is "
            "a dedicated engineering experiment after GO."
        ),
        "conceptual_api": {
            "initialize_precision_state": {
                "args": ["env", "blob", "PrecisionConfig"],
                "returns": "PrecisionState",
                "must_include": [
                    "done_dtheta/done_dx/done_dz",
                    "dtheta_attempts/reconfigure_*",
                    "s1_state",
                    "stagnant/last_signature/cycle/action_budget",
                    "fsm_planned/fsm_executed",
                    "cur capture",
                    "active DualLoop/HoldModeGrip snapshots or None",
                    "skill_cursor / plan index",
                ],
            },
            "propose_action": {
                "args": ["state", "observation"],
                "returns": ["proposed_action", "proposal_meta"],
                "constraint": "MUST NOT mutate controller memory that assumes execution",
            },
            "commit_transition": {
                "args": [
                    "state",
                    "proposed_action",
                    "executed_action",
                    "next_observation",
                    "elapsed_time",
                ],
                "returns": "updated PrecisionState",
                "constraint": (
                    "Controller/FSM updates must use executed_action and observed "
                    "physical transition, not assumed proposed tape completion"
                ),
            },
            "clone_precision_state": {"returns": "deep copy including DualLoop memory"},
            "restore_precision_state": {"args": ["env", "state"]},
        },
        "minimal_refactor_steps": [
            "1. Split DualLoopController.step into propose(obs)->(a,meta) and commit(executed_a, post_obs)",
            "2. Same split for HoldModeGrip",
            "3. Lift run_precision locals into PrecisionState dataclass",
            "4. Make skill primitives iterate propose→hook→commit instead of fused step",
            "5. Gate done_*/s1_state updates on executed-tape progress predicates",
            "6. Preserve identity path: when executed==proposed, bit-identical to production",
            "7. Add clone/restore tests before any DAgger collection",
        ],
        "validation_required_before_dagger": [
            "Stepwise action equivalence (identity)",
            "FSM-state transition equivalence",
            "Controller-memory equivalence",
            "Full-trajectory equivalence (4 families)",
            "State clone/restore equivalence",
            "Controlled off-policy substitution with valid commit semantics",
        ],
        "do_not_accept": "Terminal SUCCESS_NEW equivalence alone",
        "prototype_implemented": False,
    }
    write_json(OUT / "STATEFUL_REFACTOR_PLAN.json", plan)
    return plan
