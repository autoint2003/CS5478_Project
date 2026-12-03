"""A1 — Production Precision Oracle mutable-state semantics audit."""

from __future__ import annotations

from typing import Any

from experiments.precision.d8_state_consistent_dagger.io_util import write_json
from experiments.precision.d8_state_consistent_dagger.paths import OUT


def build_semantics_audit() -> dict[str, Any]:
    """Document stateful dependencies. Production API has no propose/commit."""
    inventory = [
        {
            "name": "done_dtheta / done_dx / done_dz",
            "storage": "locals inside run_precision (state_machine.py ~478–480)",
            "when_changes": (
                "Set True after Oracle primitive returns ok; done_dx may clear on "
                "dz-deferral / coupling retry."
            ),
            "depends_on_obs": True,
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": "Indirectly via primitive progress",
            "exact_restore": False,
            "note": "Not in take_capture; reset to False on every fresh run_precision.",
        },
        {
            "name": "dtheta_attempts / reconfigure_attempts / reconfigure_done",
            "storage": "locals (~481–483)",
            "when_changes": "Incremented/set along skill-selection path",
            "depends_on_obs": True,
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": False,
            "exact_restore": False,
        },
        {
            "name": "s1_state",
            "storage": "local dict (~485); partially physics-derived via make_s1_state",
            "when_changes": "Set after ST dx; cleared on DOWN/dθ/dz/handoff",
            "depends_on_obs": True,
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": False,
            "exact_restore": "Partial dict copy only; not production-persisted",
        },
        {
            "name": "stagnant / last_signature / cycle / action_budget",
            "storage": "locals (~471–497)",
            "when_changes": "Each correction cycle",
            "depends_on_obs": True,
            "depends_on_commanded_action": False,
            "assumes_command_executed": False,
            "depends_on_elapsed_time": True,
            "exact_restore": False,
        },
        {
            "name": "fsm_planned / fsm_executed",
            "storage": "locals (~486–487); FSMTrace in fsm.py unused by production loop",
            "when_changes": "Plan once; append on skill execute",
            "depends_on_obs": True,
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": False,
            "exact_restore": False,
        },
        {
            "name": "DualLoop / ForcePController / SlipOuterLoop",
            "storage": "ephemeral objects inside primitives (dual_loop.py, axial_sliding.py)",
            "when_changes": "Every 20ms ctl.step → step_legal(own action)",
            "depends_on_obs": True,
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": True,
            "exact_restore": False,
            "note": "capture.py docstring: restore does not change the controller.",
        },
        {
            "name": "HoldModeGrip nested force state",
            "storage": "reverse_rotation.py HoldModeGrip",
            "when_changes": "During restore/tilt/hold phases",
            "depends_on_obs": True,
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": True,
            "exact_restore": False,
        },
        {
            "name": "MuJoCo physics + recovery sim.fsm + obs hist + _prev",
            "storage": "take_capture / restore_capture",
            "when_changes": "Every step_legal",
            "depends_on_obs": "N/A (is the physical state)",
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": True,
            "exact_restore": True,
        },
        {
            "name": "HANDOFF readiness / evaluate_handoff",
            "storage": "handoff helpers + PrecisionResult; driven by cfg + measured errors",
            "when_changes": "Terminal decision after corrections",
            "depends_on_obs": True,
            "depends_on_commanded_action": True,
            "assumes_command_executed": True,
            "depends_on_elapsed_time": True,
            "exact_restore": False,
        },
    ]

    api = {
        "primary_entry": "data_generation/oracles/precision/state_machine.py::run_precision",
        "propose_api": None,
        "commit_api": None,
        "query_api": None,
        "step_api": None,
        "precision_oracle_class": None,
        "exports": "run_precision, PrecisionConfig, PrecisionResult (monolithic episode runner)",
        "indisible_unit": (
            "Skill selection from locals+obs → multi-step primitive that both proposes "
            "and executes Oracle actions via step_legal → updates done_* from Oracle outcome."
        ),
    }

    off_policy = {
        "can_update_fsm_with_executed_neq_proposed": False,
        "reason": (
            "No propose/commit split. FSM flags live as stack locals reset on every "
            "run_precision. Mid-primitive DualLoop state assumes controller's own "
            "actions executed. Feeding learner actions has no defined FSM transition."
        ),
        "fresh_run_precision_at_learner_state": (
            "Resets done_*=False, s1_state=None, attempts=0 — fabricates a new episode "
            "schedule, not a continuation of the teacher FSM that generated D2 labels."
        ),
        "valid_protocols_remaining": [
            "On-policy recording (D2-style hooked run_precision)",
            "Frozen action-tape replay from IC (D6/D7)",
            "Optional Oracle-twin takeover on a parallel env where Oracle always executes "
            "its own actions (labels apply to Oracle trajectory, not diverged learner state)",
        ],
    }

    verdict = {
        "part_a_verdict": "INVALID",
        "meaning": (
            "Cannot define semantically valid per-step off-policy Oracle labels at "
            "learner-visited states without fabricating Precision FSM / controller state."
        ),
        "mandatory_stop": True,
        "stop_condition_ids": [1, 2, 3],
        "stop_text": (
            "STOP before DAgger training: Oracle hidden state cannot be maintained "
            "consistently under learner actions; no valid off-policy state update; "
            "expert labels would depend on fabricated/reset FSM state."
        ),
    }

    payload = {
        "experiment": "D8_state_consistent_dagger",
        "api": api,
        "mutable_state_inventory": inventory,
        "off_policy_semantics": off_policy,
        "verdict": verdict,
        "code_evidence": [
            "state_machine.py:287 run_precision — sole episode entry",
            "state_machine.py:478–490 done_* / s1_state locals initialized False/None",
            "envs/simulation/capture.py:1–5 restore does not change the controller",
            "mechanics/axial_sliding.py:159–164 ctl.step → step_legal(own action)",
            "No propose/commit/query under data_generation/oracles/precision/",
        ],
    }
    write_json(OUT / "ORACLE_STATE_SEMANTICS.json", payload)
    return payload
