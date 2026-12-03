"""Part A — Oracle action/state coupling audit (extends D8 semantics)."""

from __future__ import annotations

from typing import Any

from experiments.precision.d11_stateful_oracle_interface.io_util import write_json
from experiments.precision.d11_stateful_oracle_interface.paths import OUT


def build_coupling_audit() -> dict[str, Any]:
    """Explicit state-transition audit for D11."""
    execution_loop = [
        {
            "order": 1,
            "stage": "observe",
            "where": "run_precision cycle: restore_capture → measure_errors → assess_need",
            "file": "data_generation/oracles/precision/state_machine.py",
        },
        {
            "order": 2,
            "stage": "propose_skill",
            "where": "next_skill_from_plan / legacy priority → skill name",
            "file": "data_generation/oracles/precision/fsm.py::next_skill_from_plan",
        },
        {
            "order": 3,
            "stage": "fsm_bookkeeping_pre_primitive",
            "where": "fsm_executed.append; dtheta_attempts += 1 BEFORE correct_dtheta",
            "file": "state_machine.py ~783–784",
            "assumes_execution": True,
            "pre_execution": True,
        },
        {
            "order": 4,
            "stage": "primitive_inner_propose",
            "where": "DualLoopController.step / HoldModeGrip.step mutates force.a, fn_filt, fn_target, stick/slip",
            "file": "mechanics/dual_loop.py::DualLoopController.step; axial_sliding.py",
            "pre_execution": True,
        },
        {
            "order": 5,
            "stage": "physical_execute",
            "where": "step_legal(sim, proposed_action)",
            "file": "envs/step_legal.py",
        },
        {
            "order": 6,
            "stage": "post_step_observe",
            "where": "sample_state / stop checks inside primitive",
            "file": "axial_sliding.py / reverse_rotation.py",
        },
        {
            "order": 7,
            "stage": "fsm_commit_from_oracle_ok",
            "where": "done_*=True, s1_state set/clear after primitive returns ok",
            "file": "state_machine.py ~812–1107",
            "assumes_oracle_actions_executed": True,
        },
    ]

    mutable = [
        {
            "name": "done_dtheta/done_dx/done_dz",
            "update_timing": "after Oracle primitive ok (not per-action)",
            "depends_on": ["oracle_primitive_ok", "obs_after_oracle_tape"],
            "depends_on_executed_action": "Only if executed==proposed (implicit)",
            "pre_execution_mutation": False,
            "offpolicy_break": True,
        },
        {
            "name": "dtheta_attempts",
            "update_timing": "BEFORE correct_dtheta body",
            "depends_on": ["skill_selection"],
            "depends_on_executed_action": False,
            "pre_execution_mutation": True,
            "offpolicy_break": True,
        },
        {
            "name": "fsm_executed list",
            "update_timing": "BEFORE primitive body",
            "depends_on": ["proposed_skill"],
            "pre_execution_mutation": True,
            "offpolicy_break": True,
        },
        {
            "name": "reconfigure_attempts/reconfigure_done",
            "update_timing": "control-flow branch; may have no physics",
            "pre_execution_mutation": True,
            "offpolicy_break": True,
        },
        {
            "name": "s1_state",
            "update_timing": "after ST dx primitive; cleared on other skills",
            "depends_on": ["oracle_ST_trajectory_physics"],
            "offpolicy_break": True,
        },
        {
            "name": "DualLoop ForcePController.a / fn_filt",
            "update_timing": "ctl.step BEFORE step_legal",
            "depends_on": ["pre_step_obs", "proposed_grip_path"],
            "pre_execution_mutation": True,
            "offpolicy_break": True,
            "critical": True,
        },
        {
            "name": "SlipOuterLoop.fn_target / stick_count / slip_count",
            "update_timing": "ctl.step BEFORE step_legal",
            "depends_on": ["v_along", "bilateral", "proposed_loop"],
            "pre_execution_mutation": True,
            "offpolicy_break": True,
            "critical": True,
        },
        {
            "name": "HoldModeGrip nested ForcePController",
            "update_timing": "hold.step BEFORE step_legal",
            "pre_execution_mutation": True,
            "offpolicy_break": True,
            "critical": True,
        },
        {
            "name": "MuJoCo + recovery sim.fsm + capture",
            "update_timing": "step_legal",
            "depends_on": ["executed_action"],
            "offpolicy_break": False,
            "note": "Physics follows executed; FSM locals do not.",
        },
        {
            "name": "stagnant / last_signature",
            "update_timing": "each cycle from measured errors",
            "depends_on": ["obs"],
            "offpolicy_break": "Indirect",
        },
    ]

    invalid_if_substituted = [
        "DualLoop memory advanced as if Oracle grip executed, while learner grip ran",
        "done_* / s1_state reflect Oracle primitive ok, not learner tape outcome",
        "dtheta_attempts / fsm_executed advanced for skills whose proposed tape was not executed",
        "Primitive stop/milestone logic mixes proposed-controller dynamics with learner physics",
        "No access to stack locals from step_legal hook → cannot repair FSM after substitution",
    ]

    interception_feasibility = {
        "identity_hook_via_step_legal": {
            "safe": True,
            "reason": "executed==proposed; DualLoop+FSM remain consistent (D2/D9 pattern)",
        },
        "encoded_oracle_substitution": {
            "safe": "Partial / unverified for DualLoop grip channel",
            "reason": "M111 recon may alter a[6]; DualLoop still commits proposed before exec",
        },
        "learner_substitution_via_step_legal": {
            "safe": False,
            "reason": (
                "Controller memory mutates on propose before step_legal; "
                "FSM done_* commits from Oracle ok. Hook cannot rewrite those updates."
            ),
        },
        "supports_propose_commit": False,
        "can_update_fsm_with_executed_neq_proposed": False,
    }

    out = {
        "experiment": "D11",
        "execution_loop": execution_loop,
        "mutable_variables": mutable,
        "invalid_assumptions_under_substitution": invalid_if_substituted,
        "interception_feasibility": interception_feasibility,
        "indivisible_unit": (
            "Skill select → multi-step primitive (propose+execute fused) → "
            "FSM flags from Oracle ok"
        ),
        "recommendation_preview": "B_explicit_stateful_refactor_required",
        "d8_alignment": (
            "Confirms D8: supports_propose_commit=False; "
            "valid_for_dagger_labels=False without refactor"
        ),
    }
    write_json(OUT / "ORACLE_ACTION_STATE_COUPLING_AUDIT.json", out)
    return out
