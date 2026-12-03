"""D8 driver — Part A first; Parts B/C only if state-consistency gates pass."""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d8_state_consistent_dagger.io_util import write_json  # noqa: E402
from experiments.precision.d8_state_consistent_dagger.part_a_tests import run_part_a  # noqa: E402
from experiments.precision.d8_state_consistent_dagger.paths import (  # noqa: E402
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
)
from experiments.precision.d8_state_consistent_dagger.semantics import (  # noqa: E402
    build_semantics_audit,
)
from experiments.precision.d8_state_consistent_dagger.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    payload = {
        "generated_utc": utc(),
        "experiment": "D8_state_consistent_dagger",
        "manifest": str(MANIFEST_045).replace("\\", "/"),
        "manifest_sha16": sha16(MANIFEST_045),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "d2_out": str(D2_OUT).replace("\\", "/"),
        "rho": RHO,
        "constraints": {
            "ran_ppo": False,
            "ran_grpo": False,
            "ran_dagger_training": False,
            "changed_architecture": False,
            "changed_codebook": False,
            "changed_rho": False,
            "used_val_or_sealed_donors_for_collection": False,
            "naive_oracle_reset_labels": False,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def synthesize_answers(master: dict) -> dict[str, str]:
    gate = master.get("gate") or {}
    cons = master.get("consistency") or {}
    eq = master.get("equivalence") or {}
    stopped = bool(gate.get("stop"))

    q1 = (
        "No. Production Oracle has no propose/commit API; FSM flags are stack locals "
        "reset by every fresh run_precision. Executed≠proposed has no defined FSM update. "
        f"A2 status={gate.get('a2_status')}."
    )
    q2 = (
        f"Physical recoverability under a RESET FSM takeover was measured "
        f"(SUCCESS_NEW frac={cons.get('frac_takeover_success_new')}), but this does NOT "
        "validate off-policy labels. Without consistent FSM, 'recovery' is not a defensible "
        "expert label at the learner state."
    )
    if stopped:
        q3 = "Not evaluated — stopped before DAgger collection/training (Part A gate)."
        q4 = "Not evaluated — stopped before DAgger training."
        q5 = "Not evaluated — stopped before DAgger training."
        q6 = (
            "Dominant limitation: expert coverage / state-consistency of the production "
            "Oracle API (cannot maintain hidden FSM under learner actions). Secondary: "
            "closed-loop compounding (D7 mode C) remains unaddressable by valid DAgger "
            "until a propose/commit + FSM checkpoint interface exists. Not primarily "
            "action representation or model generalization at this gate."
        )
    else:
        q3 = "See Part C evaluation artifacts."
        q4 = "See Part C evaluation artifacts."
        q5 = "See Part C evaluation artifacts."
        q6 = "See Part C failure analysis."

    q1 += f" A3 pure-Oracle determinism all_pass={eq.get('all_pass')}."
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6}


def run(*, force_part_bc: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = write_provenance()

    print("=== D8 A1: Oracle state semantics ===", flush=True)
    semantics = build_semantics_audit()

    print("=== D8 A2–A4: adapter + equivalence + consistency ===", flush=True)
    part_a = run_part_a()
    gate = part_a["gate"]

    master = {
        "generated": utc(),
        "provenance": prov,
        "semantics": semantics,
        "capability": part_a["capability"],
        "equivalence": part_a["equivalence"],
        "consistency": part_a["consistency"],
        "gate": gate,
        "parts_b_c_executed": False,
    }

    if gate.get("stop") and not force_part_bc:
        print("\n*** D8 STOP: Part A gate failed — no DAgger collection/training ***\n", flush=True)
        master["stop_reason"] = gate.get("reasons")
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "D8_MASTER.json", master)
        write_json(OUT / "INVALID_LABEL_AUDIT.json", {
            "valid_labels": 0,
            "rejected_or_invalid": part_a["consistency"].get("n_invalid_label_states"),
            "rejection_reasons": [
                "fresh_run_precision_resets_fsm",
                "no_propose_commit_api",
                "controllers_not_in_capture",
            ],
            "note": "No DAgger dataset collected.",
        })
        write_report(master)
        print("D8 stopped after Part A →", OUT, flush=True)
        return master

    if force_part_bc:
        print("force_part_bc=True but Parts B/C are intentionally not implemented under INVALID A2.", flush=True)
        master["parts_b_c_executed"] = False
        master["force_part_bc_note"] = "Refused: would require inventing invalid expert labels."

    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D8_MASTER.json", master)
    write_report(master)
    return master


def main():
    ap = argparse.ArgumentParser(description="D8 state-consistent DAgger (Part A gated)")
    ap.add_argument(
        "--force-part-bc",
        action="store_true",
        help="Ignored if Part A INVALID — will not invent labels.",
    )
    args = ap.parse_args()
    run(force_part_bc=args.force_part_bc)


if __name__ == "__main__":
    main()
