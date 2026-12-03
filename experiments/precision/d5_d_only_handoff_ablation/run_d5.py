"""D5 driver — HANDOFF audit + frozen-checkpoint inference ablation. No training."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d5_d_only_handoff_ablation.ablation import run_ablation  # noqa: E402
from experiments.precision.d5_d_only_handoff_ablation.analyze import (  # noqa: E402
    classify_pairs,
    summarize_ablation,
    synthesize_answers,
)
from experiments.precision.d5_d_only_handoff_ablation.io_util import write_json  # noqa: E402
from experiments.precision.d5_d_only_handoff_ablation.paths import (  # noqa: E402
    D4_OUT,
    MODELS,
    OUT,
    SEEDS,
)
from experiments.precision.d5_d_only_handoff_ablation.supervision_audit import (  # noqa: E402
    run_supervision_audit,
)
from experiments.precision.d5_d_only_handoff_ablation.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    import hashlib
    import inspect

    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    ckpts = []
    for seed in SEEDS:
        for name in MODELS:
            p = D4_OUT / "checkpoints" / f"seed_{seed}" / name / "checkpoint_best.pt"
            ckpts.append(
                {
                    "seed": seed,
                    "model": name,
                    "path": str(p).replace("\\", "/"),
                    "exists": p.is_file(),
                    "sha16": sha16(p),
                }
            )
    payload = {
        "generated_utc": utc(),
        "experiment": "D5_d_only_handoff_ablation",
        "d4_root": str(D4_OUT).replace("\\", "/"),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "checkpoints": ckpts,
        "constraints": {
            "trained_new_model": False,
            "ran_ppo": False,
            "ran_grpo": False,
            "ran_dagger": False,
            "modified_oracle": False,
            "modified_codebook": False,
            "changed_architecture": False,
            "used_hist_test_for_tuning": False,
            "touched_sealed_p64": False,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def run(*, seeds=SEEDS, models=MODELS, skip_ablation: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rollouts").mkdir(parents=True, exist_ok=True)
    prov = write_provenance()

    print("=== D5 Step1: HANDOFF supervision audit ===", flush=True)
    audit = run_supervision_audit()
    if not audit.get("proceed"):
        master = {
            "generated": utc(),
            "provenance": prov,
            "supervision_audit": audit,
            "stopped": True,
            "reason": "critical_HANDOFF_bug",
        }
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "D5_MASTER.json", master)
        write_report(master)
        print("STOP: critical HANDOFF bug — no ablation.", flush=True)
        return master

    rows = []
    if not skip_ablation:
        print("=== D5 Steps2-4: frozen inference ablation (val) ===", flush=True)
        abl = run_ablation(seeds=seeds, models=models, split="val")
        rows = abl["rows"]
    else:
        p = OUT / "ABLATION_ALL_VAL.json"
        if p.is_file():
            rows = json.loads(p.read_text(encoding="utf-8"))

    print("=== D5 Steps5-6: classification ===", flush=True)
    summary = summarize_ablation(rows)
    classification = classify_pairs(rows)

    master = {
        "generated": utc(),
        "provenance": prov,
        "supervision_audit": audit,
        "ablation_summary": summary,
        "classification": classification,
        "limitations": [
            "Val n=9 ICs × 3 seeds × 2 D4 models; diagnostic readiness ≠ autonomous success.",
            "Historical D3/D4 test panel not used for tuning.",
            "No new training; suppression is inference-only.",
            "Positional correlations are descriptive, not causal proofs.",
        ],
    }
    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D5_MASTER.json", master)
    write_report(master)
    print("\nD5 complete →", OUT, flush=True)
    print("Class counts:", classification.get("class_counts"), flush=True)
    print("Ablation summary:", json.dumps(summary, indent=2), flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D5 HANDOFF ablation (no training)")
    ap.add_argument("--seeds", type=str, default="20,21,22")
    ap.add_argument("--models", type=str, default="A_uniform,B_transition")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    models = tuple(x for x in args.models.split(",") if x.strip())
    run(seeds=seeds, models=models, skip_ablation=args.skip_ablation)


if __name__ == "__main__":
    main()
