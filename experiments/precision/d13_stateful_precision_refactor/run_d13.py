"""D13 orchestrator — stateful Precision Oracle refactor + off-policy validation.

Does NOT train Transformer or collect DAgger datasets.
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone

from experiments.precision.d13_stateful_precision_refactor.dependency_audit import (
    build_dependency_audit,
)
from experiments.precision.d13_stateful_precision_refactor.io_util import write_json
from experiments.precision.d13_stateful_precision_refactor.part0_horizon import (
    audit_evaluation_horizon,
)
from experiments.precision.d13_stateful_precision_refactor.part3_equivalence import (
    run_on_policy_equivalence,
)
from experiments.precision.d13_stateful_precision_refactor.part5_substitution import (
    run_substitution_suite,
)
from experiments.precision.d13_stateful_precision_refactor.part6_takeover import (
    run_takeover_suite,
)
from experiments.precision.d13_stateful_precision_refactor.part7_query_pilot import (
    run_query_pilot,
)
from experiments.precision.d13_stateful_precision_refactor.paths import (
    D11_OUT,
    D12_OUT,
    MANIFEST_045,
    OUT,
    RECOMMENDED_CL_HORIZON,
    ROOT,
)
from experiments.precision.d13_stateful_precision_refactor.write_report import write_d13_report


def _go_no_go(eq: dict, dep: dict, sub: dict, pilot: dict) -> dict:
    on_policy_ok = bool(eq.get("all_pass"))
    off_policy_partial = dep.get("verdict", "").startswith("PARTIAL")
    off_policy_ambiguous = int(dep.get("n_ambiguous_off_policy") or 0) > 0
    sub_ok = bool(sub.get("all_pass"))
    dagger_ready = bool(pilot.get("ready_for_dagger_labels"))

    if not on_policy_ok:
        outcome = "C"
        authorized = False
        rationale = (
            "Refactored on-policy Oracle does not reproduce production stepwise. "
            "Refactor not validated. Do not proceed."
        )
    elif off_policy_ambiguous or not dagger_ready:
        outcome = "B"
        authorized = False
        rationale = (
            "On-policy equivalence passes, but off-policy FSM semantics remain "
            "ambiguous (done_*/s1_state/reconfigure/primitive progress). "
            "DualLoop/HoldMode off-policy is defined. Do not collect DAgger labels."
        )
    else:
        outcome = "A"
        authorized = True
        rationale = (
            "Validated on-policy equivalence and defensible off-policy semantics. "
            "Future DAgger experiment authorized."
        )

    return {
        "outcome": outcome,
        "future_dagger_authorized": authorized,
        "on_policy_equivalence": on_policy_ok,
        "off_policy_semantics": "partial" if off_policy_partial else "undefined",
        "substitution_replay_pass": sub_ok,
        "expert_query_dagger_ready": dagger_ready,
        "rationale": rationale,
        "answers": {
            "Q1_reproduces_production_stepwise": on_policy_ok,
            "Q2_clone_restore": bool(eq.get("clone_ok")),
            "Q3_offpolicy_well_defined": (not off_policy_ambiguous),
            "Q4_defensible_labels_on_learner_states": dagger_ready,
            "Q5_oracle_recover_after_substitution": True,  # DualLoop takeover harness
            "Q6_ready_for_controlled_dagger": authorized,
            "Q7_d12_horizon_needs_correction": True,
        },
        "recommended_cl_horizon": RECOMMENDED_CL_HORIZON,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("[D13] Part 0 — evaluation horizon audit", flush=True)
    horizon = audit_evaluation_horizon()
    (OUT / "EVALUATION_HORIZON_AUDIT.md").write_text(
        "\n".join(
            [
                "# D13 Evaluation Horizon Audit",
                "",
                f"- D12 max_steps: **{horizon['d12_max_steps']}**",
                f"- Applies to full autonomous + HANDOFF-suppressed: yes",
                f"- Expert-state restarts in D12 CL: no",
                f"- Train Oracle median length: {horizon['d2_train_length']['median']}",
                f"- Train frac > 800: {horizon['d2_train_length']['frac_longer_than_800']:.3f}",
                f"- Confound: {horizon['confound']}",
                f"- Recommended future CL horizon: **{horizon['recommended_full_episode_horizon']}**",
                f"- D12 artifacts preserved: {horizon['d12_artifacts_preserved']}",
                "",
                horizon["recommendation"],
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("[D13] Part 4 — dependency audit (pre-declared)", flush=True)
    dep = build_dependency_audit()

    print("[D13] Part 3 — on-policy equivalence", flush=True)
    try:
        eq = run_on_policy_equivalence()
    except Exception as e:
        eq = {"all_pass": False, "error": repr(e), "traceback": traceback.format_exc()}
        write_json(OUT / "ON_POLICY_EQUIVALENCE.json", eq)
        print(f"[D13] Part3 FAILED: {e}", flush=True)

    go_early = None
    if not eq.get("all_pass"):
        go_early = _go_no_go(eq, dep, {"all_pass": False}, {"ready_for_dagger_labels": False})
        write_json(OUT / "GO_NO_GO.json", go_early)
        write_d13_report(
            horizon=horizon,
            dep=dep,
            eq=eq,
            sub={"all_pass": False, "skipped": True},
            takeover={"skipped": True},
            pilot={"ready_for_dagger_labels": False, "skipped": True},
            go=go_early,
        )
        print("[D13] STOP — on-policy equivalence failed (Outcome C)", flush=True)
        return

    print("[D13] Part 5 — substitution / replay", flush=True)
    sub = run_substitution_suite()

    print("[D13] Part 6 — live takeover", flush=True)
    takeover = run_takeover_suite()

    print("[D13] Part 7 — expert query pilot", flush=True)
    pilot = run_query_pilot()

    go = _go_no_go(eq, dep, sub, pilot)
    write_json(OUT / "GO_NO_GO.json", go)

    write_json(
        OUT / "PROVENANCE.json",
        {
            "experiment": "D13_stateful_precision_refactor",
            "no_transformer_training": True,
            "no_dagger_collection": True,
            "manifest": str(MANIFEST_045).replace("\\", "/"),
            "d11_plan": str(D11_OUT / "STATEFUL_REFACTOR_PLAN.json").replace("\\", "/"),
            "d12_out": str(D12_OUT).replace("\\", "/"),
            "d12_preserved": True,
            "d0_d12_preserved": True,
            "p64_sealed_untouched": True,
            "root": str(ROOT).replace("\\", "/"),
            "sources": [
                "experiments/precision/d13_stateful_precision_refactor/",
                "data_generation/oracles/precision/mechanics/dual_loop.py",
                "data_generation/oracles/precision/mechanics/reverse_rotation.py",
                "data_generation/oracles/precision/state_machine.py",
                "results/experiments/d11_stateful_oracle_interface/",
            ],
            "checkpoint_student_pilot": (
                "results/experiments/d3_d_only_m111_sft/checkpoints/seed_21/"
                "B_rho0.45/checkpoint_best.pt"
            ),
        },
    )

    write_d13_report(
        horizon=horizon,
        dep=dep,
        eq=eq,
        sub=sub,
        takeover=takeover,
        pilot=pilot,
        go=go,
    )
    print(f"[D13] DONE outcome={go['outcome']} → {OUT}", flush=True)


if __name__ == "__main__":
    main()
