"""R8 pipeline: audit → ablation → fix/generate → regress → train → eval."""

from __future__ import annotations

import json
import time

from experiments.recatch.r8_extend.audit_qpos import run_audit
from experiments.recatch.r8_extend.evaluate import evaluate
from experiments.recatch.r8_extend.generate import build_r8_pools
from experiments.recatch.r8_extend.opening_ablation import run_ablation
from experiments.recatch.r8_extend.paths import MAIN_STEPS, R8_OUT
from experiments.recatch.r8_extend.tests_regression import run_all
from experiments.recatch.r8_extend.train import train


def main():
    R8_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    audit = run_audit()
    abl = run_ablation()
    # Critical: if we cannot proceed without silent qpos clip, stop after documenting.
    # Proceed with corrected reset (no clip) + regenerated legal-finger donors.
    pools = build_r8_pools()
    reg = run_all()
    if not reg["all_ok"]:
        raise SystemExit("regression failed")
    if not audit["checkpoint"]["complete_for_resume"]:
        raise SystemExit("checkpoint incomplete")

    train_out = train(total_steps=MAIN_STEPS, clear_replay=True)
    eval_dev = evaluate(panel="phys_dev", survival=True)
    eval_test = evaluate(panel="phys_test", survival=True)

    summary = {
        "wall_s": time.time() - t0,
        "audit_origin": audit.get("negative_qpos_origin"),
        "legalize_changes_task": audit.get("r7_legalize_changes_physical_task"),
        "ablation_isolation": abl.get("isolation"),
        "pools": pools,
        "regression": reg,
        "train_best": train_out.get("best"),
        "eval_dev": {
            "R7": (eval_dev.get("R7_100k") or {}).get("capture"),
            "R8_legacy": ((eval_dev.get("R8") or {}).get("legacy_protocol_legalize") or {}).get("capture"),
            "R8_native": ((eval_dev.get("R8") or {}).get("native_protocol_no_clip") or {}).get("capture"),
            "paired": eval_dev.get("paired_R7_R8_capture_legacy"),
        },
        "eval_test": {
            "n": eval_test.get("n"),
            "R8_legacy": ((eval_test.get("R8") or {}).get("legacy_protocol_legalize") or {}).get("capture"),
            "R8_native": ((eval_test.get("R8") or {}).get("native_protocol_no_clip") or {}).get("capture"),
        },
    }
    (R8_OUT / "r8_results.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return summary


if __name__ == "__main__":
    main()
