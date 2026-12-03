"""D7 driver — supervised learnability audit. No RL / DAgger / sampling interventions."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d7_d_only_learnability.analyze import (  # noqa: E402
    classify_failure_mode,
    synthesize_answers,
)
from experiments.precision.d7_d_only_learnability.audit import run_audit  # noqa: E402
from experiments.precision.d7_d_only_learnability.io_util import write_json  # noqa: E402
from experiments.precision.d7_d_only_learnability.observability import scan_observability  # noqa: E402
from experiments.precision.d7_d_only_learnability.paths import (  # noqa: E402
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    SEED,
)
from experiments.precision.d7_d_only_learnability.restart_insample import (  # noqa: E402
    run_insample_restarts,
)
from experiments.precision.d7_d_only_learnability.subset import (  # noqa: E402
    select_memorize_trajectories,
    select_overfit_windows,
)
from experiments.precision.d7_d_only_learnability.train_diag import (  # noqa: E402
    run_memorize,
    run_overfit,
)
from experiments.precision.d7_d_only_learnability.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    payload = {
        "generated_utc": utc(),
        "experiment": "D7_d_only_learnability",
        "manifest": str(MANIFEST_045).replace("\\", "/"),
        "manifest_sha16": sha16(MANIFEST_045),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "d2_out": str(D2_OUT).replace("\\", "/"),
        "seed": SEED,
        "rho": RHO,
        "constraints": {
            "ran_ppo": False,
            "ran_grpo": False,
            "ran_dagger": False,
            "changed_architecture": False,
            "changed_codebook": False,
            "changed_rho": False,
            "new_sampling_strategy": False,
            "optimized_for_heldout_SUCCESS_NEW": False,
            "train_split_only": True,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def run(*, skip_restart: bool = False, force_memorize: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("overfit", "memorize", "restart", "checkpoints"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    prov = write_provenance()
    print("=== D7 Part1: supervision + coverage audit ===", flush=True)
    audit = run_audit()

    print("=== D7 Part2: fixed-minibatch overfit ===", flush=True)
    windows, overfit_meta = select_overfit_windows()
    overfit = run_overfit(windows)

    master: dict = {
        "generated": utc(),
        "provenance": prov,
        "audit": audit,
        "overfit_panel": overfit_meta,
        "overfit": overfit,
        "limitations": [
            "In-sample diagnostics only; not held-out SUCCESS_NEW.",
            "Encoded targets have nonzero raw-action reconstruction floor.",
            "Restart uses encoded-Oracle recon replay + NPZ history; FSM not fed to Transformer.",
            "Observability scan uses quantized short histories — suggestive, not proof.",
        ],
    }

    gate_ok = bool((overfit.get("gate") or {}).get("passed"))
    if not gate_ok and not force_memorize:
        print("STOP: Part2 overfit gate failed — skip Part3–4.", flush=True)
        master["stopped_after_overfit"] = True
        master["stop_reason"] = (
            f"Fixed minibatch did not meet gates "
            f"(acc>={overfit['gate']['token_acc_gate']}, "
            f"resid_mse<={overfit['gate']['resid_mse_gate']}). "
            f"Got acc={overfit['gate']['token_acc']}, resid={overfit['gate']['resid_mse']}."
        )
        master["observability"] = scan_observability()
        master["failure_mode"] = classify_failure_mode(master)
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "D7_MASTER.json", master)
        write_report(master)
        print("D7 stopped after Part2 →", OUT, flush=True)
        return master

    print("=== D7 Part3: full-trajectory memorization ===", flush=True)
    traj_rows, mem_windows, mem_meta = select_memorize_trajectories()
    master["memorize_panel"] = mem_meta
    memorize = run_memorize(mem_windows)
    master["memorize"] = memorize

    print("=== D7 Part5E: observability scan (memorize trajs) ===", flush=True)
    master["observability"] = scan_observability(mem_meta.get("traj_ids"))

    if not skip_restart:
        print("=== D7 Part4: in-sample expert-state restarts ===", flush=True)
        ckpt = OUT / "memorize" / "checkpoint_best.pt"
        master["insample_restart"] = run_insample_restarts(traj_rows, ckpt)
    else:
        master["insample_restart"] = {}

    master["failure_mode"] = classify_failure_mode(master)
    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D7_MASTER.json", master)
    write_report(master)
    write_json(OUT / "FAILURE_MODE_CLASSIFICATION.json", master["failure_mode"])
    write_json(OUT / "RECOMMENDED_NEXT.json", {
        "step": master["failure_mode"].get("recommended_next_step"),
        "text": master["failure_mode"].get("recommended_next_text"),
    })
    print("\nD7 complete →", OUT, flush=True)
    print("Primary mode:", master["failure_mode"].get("primary"), flush=True)
    print(json.dumps(master["answers"], indent=2), flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D7 supervised learnability audit")
    ap.add_argument("--skip-restart", action="store_true")
    ap.add_argument("--force-memorize", action="store_true", help="Run Part3 even if overfit gate fails")
    args = ap.parse_args()
    run(skip_restart=args.skip_restart, force_memorize=args.force_memorize)


if __name__ == "__main__":
    main()
