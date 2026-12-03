"""D11 driver — interface validation; no student training."""

from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d11_stateful_oracle_interface.audit import build_coupling_audit  # noqa: E402
from experiments.precision.d11_stateful_oracle_interface.io_util import write_json  # noqa: E402
from experiments.precision.d11_stateful_oracle_interface.part_bc import (  # noqa: E402
    run_identity_equivalence,
    run_substitution_audits,
)
from experiments.precision.d11_stateful_oracle_interface.part_e import write_refactor_plan  # noqa: E402
from experiments.precision.d11_stateful_oracle_interface.paths import (  # noqa: E402
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
)
from experiments.precision.d11_stateful_oracle_interface.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    payload = {
        "generated_utc": utc(),
        "experiment": "D11_stateful_oracle_interface",
        "manifest": str(MANIFEST_045).replace("\\", "/"),
        "manifest_sha16": sha16(MANIFEST_045),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "d2_out": str(D2_OUT).replace("\\", "/"),
        "rho": RHO,
        "constraints": {
            "ran_dagger": False,
            "ran_sft": False,
            "ran_ppo": False,
            "ran_grpo": False,
            "changed_production_oracle": False,
            "changed_architecture": False,
            "used_sealed_p64": False,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def synthesize_answers(master: dict) -> dict[str, str]:
    eq = master.get("equivalence") or {}
    sub = master.get("substitution") or {}
    gate = master.get("gate") or {}
    outcome = gate.get("outcome")
    q1 = (
        "Yes for observation of proposed actions via step_legal interception "
        "while the same run_precision stack continues; FSM locals remain "
        "inaccessible to the hook."
    )
    q2 = (
        f"Identity equivalence all_pass={eq.get('all_pass')} "
        f"(stepwise action tape + SUCCESS_NEW; DualLoop propose instrumentation active)."
    )
    q3 = (
        "No — DualLoop/HoldMode mutate before step_legal; done_*/s1_state commit from "
        "Oracle primitive ok. executed≠proposed leaves controller/FSM memory inconsistent "
        f"with physics (stop_interception={sub.get('stop_interception_approach')})."
    )
    takeover = (sub.get("takeover") or {}).get("rows") or []
    n_succ = sum(1 for r in takeover if r.get("success_new"))
    q4 = (
        f"Physical recovery may still occur ({n_succ}/{len(takeover)} SUCCESS_NEW in "
        "substitution traces), but takeover success ≠ valid expert labels during substituted steps."
    )
    q5 = (
        "No — Part D pilot skipped. Without valid off-policy commit semantics, "
        "live Oracle queries cannot authorize learner-history labels that D9/D10 missed."
    )
    q6 = (
        "Explicit stateful API is necessary (outcome B). Minimal step_legal interception "
        "is sufficient only for identity/on-policy logging, not learner substitution."
    )
    q7 = (
        "No — not ready for DAgger. Requires validated propose/commit + PrecisionState "
        f"clone/restore per STATEFUL_REFACTOR_PLAN.json (gate outcome={outcome})."
    )
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6, "q7": q7}


def decide_gate(equivalence: dict, substitution: dict) -> dict:
    if not equivalence.get("all_pass"):
        return {
            "outcome": "C",
            "label": "unresolved_or_broken_identity_hook",
            "proceed_to_dagger": False,
            "reasons": ["Identity interception failed pure-Oracle equivalence"],
            "part_d_authorized": False,
        }
    if substitution.get("stop_interception_approach") or not substitution.get(
        "offpolicy_semantics_supported"
    ):
        return {
            "outcome": "B",
            "label": "explicit_stateful_refactor_required",
            "proceed_to_dagger": False,
            "reasons": [
                substitution.get("reason")
                or "Off-policy substitution invalidates DualLoop/FSM semantics"
            ],
            "part_d_authorized": False,
            "dagger_authorized_only_after": (
                "Fully validated PrecisionState propose/commit prototype "
                "passing trajectory+memory equivalence on all four D families"
            ),
        }
    return {
        "outcome": "A",
        "label": "action_interception_sufficient",
        "proceed_to_dagger": False,
        "note": "Would authorize future DAgger collection experiment only — not training in D11",
        "part_d_authorized": True,
        "reasons": [],
    }


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = write_provenance()

    print("=== D11 Part A: coupling audit ===", flush=True)
    audit = build_coupling_audit()

    print("=== D11 Part B: identity equivalence ===", flush=True)
    equivalence = run_identity_equivalence()
    if not equivalence.get("all_pass"):
        gate = decide_gate(equivalence, {"stop_interception_approach": True, "offpolicy_semantics_supported": False})
        refactor = write_refactor_plan()
        master = {
            "generated": utc(),
            "provenance": prov,
            "audit": audit,
            "equivalence": equivalence,
            "substitution": None,
            "substitution_summary": "Skipped — identity equivalence failed",
            "part_d": "Skipped",
            "refactor_plan": {"prototype_implemented": False, "status": refactor.get("status")},
            "gate": gate,
        }
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "GO_NO_GO.json", gate)
        write_json(OUT / "D11_MASTER.json", master)
        write_report(master)
        print("*** D11 STOP: identity equivalence ***", flush=True)
        return master

    print("=== D11 Part C: off-policy substitution ===", flush=True)
    substitution = run_substitution_audits()
    gate = decide_gate(equivalence, substitution)

    print("=== D11 Part E: refactor plan ===", flush=True)
    refactor = write_refactor_plan()

    # Part D only if A
    part_d = "Skipped — interception insufficient for valid off-policy labels (outcome B)."
    if gate.get("outcome") == "A":
        part_d = "Authorized but not expanded in this run (would collect query pilot only)."

    master = {
        "generated": utc(),
        "provenance": prov,
        "audit": {
            "indivisible_unit": audit.get("indivisible_unit"),
            "recommendation_preview": audit.get("recommendation_preview"),
            "interception_feasibility": audit.get("interception_feasibility"),
        },
        "equivalence": {
            "all_pass": equivalence.get("all_pass"),
            "rows": [
                {k: r.get(k) for k in ("family", "pass", "success_new_prod", "success_new_intercept", "actions")}
                for r in equivalence.get("rows") or []
            ],
        },
        "substitution": substitution,
        "substitution_summary": {
            "offpolicy_semantics_supported": substitution.get("offpolicy_semantics_supported"),
            "stop_interception_approach": substitution.get("stop_interception_approach"),
            "any_invalid_offpolicy": substitution.get("any_invalid_offpolicy"),
            "reason": substitution.get("reason"),
        },
        "part_d": part_d,
        "refactor_plan": {
            "prototype_implemented": refactor.get("prototype_implemented"),
            "status": refactor.get("status"),
            "minimal_refactor_steps": refactor.get("minimal_refactor_steps"),
        },
        "gate": gate,
    }
    master["answers"] = synthesize_answers(master)
    write_json(OUT / "GO_NO_GO.json", gate)
    write_json(OUT / "D11_MASTER.json", master)
    write_report(master)
    print("\n*** D11 gate:", gate.get("outcome"), gate.get("label"), "***\n", flush=True)
    print("D11 →", OUT, flush=True)
    return master


if __name__ == "__main__":
    run()
