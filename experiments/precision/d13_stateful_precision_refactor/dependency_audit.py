"""Part 4 — Classify every persistent state update by dependency class."""

from __future__ import annotations

from typing import Any

from experiments.precision.d13_stateful_precision_refactor.io_util import write_json
from experiments.precision.d13_stateful_precision_refactor.paths import OUT

# Dependency classes:
# A Observation-dependent
# B Proposed-action-dependent
# C Executed-action-dependent
# D Physical-transition-dependent
# E Elapsed-time-dependent


def build_dependency_audit() -> dict[str, Any]:
    rows = [
        {
            "variable": "DualLoop.force.a / fn_filt / saturated",
            "classes": ["A", "B"],
            "production_timing": "BEFORE step_legal (propose-time)",
            "on_policy_valid": True,
            "off_policy_rule": (
                "NEW: commit_off_policy resets to pre-propose, steps force from "
                "POST fn_tot toward current fn_target, then sets a ← executed a[6]"
            ),
            "off_policy_defined": True,
            "notes": "Production path is A+B (pre-obs + proposed grip). Off-policy uses C+D.",
        },
        {
            "variable": "DualLoop.slip.fn_target / stick_count / slip_count",
            "classes": ["A"],
            "production_timing": "BEFORE step_legal from pre-obs v_along/bilateral",
            "on_policy_valid": True,
            "off_policy_rule": (
                "NEW: step SlipOuterLoop on POST observation (v_along, bilateral); "
                "do not use proposed-path tentative slip counts"
            ),
            "off_policy_defined": True,
        },
        {
            "variable": "HoldModeGrip._fn_tgt / nested force.a",
            "classes": ["A", "B"],
            "production_timing": "BEFORE step_legal",
            "on_policy_valid": True,
            "off_policy_rule": (
                "NEW: update _fn_tgt from post-obs bilateral/v_rel; force.step(post); "
                "a ← executed grip"
            ),
            "off_policy_defined": True,
        },
        {
            "variable": "done_dtheta / done_dx / done_dz",
            "classes": ["B", "D"],
            "production_timing": "AFTER primitive returns Oracle ok",
            "on_policy_valid": True,
            "off_policy_rule": None,
            "off_policy_defined": False,
            "ambiguity": (
                "Oracle ok assumes the proposed action tape produced the measured "
                "geometry/contact outcome. Under substitution, primitive ok is not "
                "a valid completion predicate for the Oracle's intended correction. "
                "Observed geometry may look 'done' by accident or fail while Oracle "
                "proposed a completing action. No non-invented rule maps "
                "(proposed_ok, executed_tape, post_errors) → done_* without new policy."
            ),
        },
        {
            "variable": "dtheta_attempts",
            "classes": ["B"],
            "production_timing": "BEFORE correct_dtheta body",
            "on_policy_valid": True,
            "off_policy_rule": (
                "Increment only when a CORRECT_DTHETA skill is actually entered "
                "(skill selection), independent of action values — still valid off-policy "
                "as an attempt counter. Do NOT increment on mere propose without skill entry."
            ),
            "off_policy_defined": True,
            "notes": "Pre-execution bookkeeping tied to skill selection, not action channels.",
        },
        {
            "variable": "fsm_executed list",
            "classes": ["B"],
            "production_timing": "BEFORE primitive",
            "on_policy_valid": True,
            "off_policy_rule": (
                "Append skill name when skill body begins. Does not imply primitive success."
            ),
            "off_policy_defined": True,
        },
        {
            "variable": "s1_state (support-transfer cursor)",
            "classes": ["B", "D"],
            "production_timing": "after ST dx primitive ok / cleared on other skills",
            "on_policy_valid": True,
            "off_policy_rule": None,
            "off_policy_defined": False,
            "ambiguity": (
                "s1_state encodes progress along Oracle ST trajectory. Learner actions "
                "break the correspondence between cursor and physical contact geometry. "
                "Cannot advance/clear from observation alone without inventing a new ST FSM."
            ),
        },
        {
            "variable": "reconfigure_attempts / reconfigure_done",
            "classes": ["B", "E"],
            "production_timing": "control-flow branch",
            "on_policy_valid": True,
            "off_policy_rule": None,
            "off_policy_defined": False,
            "ambiguity": "Tied to Oracle control-flow that assumes prior Oracle corrections.",
        },
        {
            "variable": "stagnant / last_signature / cycle",
            "classes": ["A", "E"],
            "production_timing": "per FSM cycle from measured errors",
            "on_policy_valid": True,
            "off_policy_rule": (
                "Update from measured error signature after physical transitions — "
                "observation/time based; remains valid off-policy."
            ),
            "off_policy_defined": True,
        },
        {
            "variable": "n_actions / action_budget",
            "classes": ["C", "E"],
            "production_timing": "each step_legal",
            "on_policy_valid": True,
            "off_policy_rule": "Increment once per actual physical step (executed).",
            "off_policy_defined": True,
        },
        {
            "variable": "Primitive internal progress (slip distance, tilt index, …)",
            "classes": ["B", "C", "D"],
            "production_timing": "inside primitive loops",
            "on_policy_valid": True,
            "off_policy_rule": None,
            "off_policy_defined": False,
            "ambiguity": (
                "Many primitives accumulate progress from commanded slip/tilt under "
                "Oracle grip. Substituted motion breaks the progress=commanded assumption. "
                "Where stop checks use measured geometry only, those checks remain A/D; "
                "where they assume Oracle tape completion, mark AMBIGUOUS."
            ),
        },
        {
            "variable": "HANDOFF / SUCCESS_NEW terminal",
            "classes": ["A", "D", "E"],
            "production_timing": "final gate after Oracle-driven corrections",
            "on_policy_valid": True,
            "off_policy_rule": (
                "Must use actual final_down_gate / physical SUCCESS_NEW — never fabricate "
                "from rollout truncation or proposed HANDOFF token."
            ),
            "off_policy_defined": True,
            "notes": "Terminal from physical criteria only.",
        },
    ]

    defined = [r for r in rows if r.get("off_policy_defined")]
    ambiguous = [r for r in rows if not r.get("off_policy_defined")]

    out = {
        "dependency_classes": {
            "A": "Observation-dependent",
            "B": "Proposed-action-dependent",
            "C": "Executed-action-dependent",
            "D": "Physical-transition-dependent",
            "E": "Elapsed-time-dependent",
        },
        "variables": rows,
        "n_defined_off_policy": len(defined),
        "n_ambiguous_off_policy": len(ambiguous),
        "ambiguous_names": [r["variable"] for r in ambiguous],
        "distinction": {
            "original_oracle_on_policy": (
                "Historical production run_precision: propose-time DualLoop mutation; "
                "done_* from Oracle primitive ok; identity executed==proposed."
            ),
            "newly_defined_off_policy_expert": (
                "DualLoop/HoldMode commit_off_policy uses executed grip + post-obs. "
                "FSM done_*/s1_state/reconfigure/primitive-progress remain AMBIGUOUS — "
                "not automatically equivalent to production Oracle."
            ),
        },
        "verdict": (
            "PARTIAL — DualLoop/HoldMode/n_actions/stagnant/HANDOFF physical gate defined; "
            "done_*/s1_state/reconfigure/primitive progress AMBIGUOUS"
        ),
    }
    write_json(OUT / "STATE_VARIABLE_DEPENDENCY_AUDIT.json", out)
    write_json(OUT / "OFF_POLICY_TRANSITION_SEMANTICS.json", {
        "status": "partial",
        "dualloop": {
            "propose": "clone controllers; no committed mutation; deterministic",
            "commit_on_policy": "apply tentative (pre-obs) memory — production-equivalent",
            "commit_off_policy": (
                "restore pre; slip.step(post); force.step(post); a←executed[6]"
            ),
        },
        "holdmode": {
            "commit_off_policy": "post-obs fn_tgt/force; a←executed grip",
        },
        "fsm_done_flags": "AMBIGUOUS — do not invent",
        "s1_state": "AMBIGUOUS — do not invent",
        "no_phantom_completion": (
            "Never set done_* merely because Oracle proposed a completing action"
        ),
        "no_fabricated_handoff": True,
        "source_plan": "results/experiments/d11_stateful_oracle_interface/STATEFUL_REFACTOR_PLAN.json",
    })
    return out
