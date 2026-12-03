"""D2 driver — prepare D-only imitation setup. Does NOT train.

Parts:
  1 full-panel rho comparison on D0+D1 ICs
  2-3 pinned D-only dataset + dual-rho encodings
  4 model compatibility audit
  5-6 eval protocol + SFT spec
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec  # noqa: E402
from experiments.precision.d2_d_only_imitation_setup.build_dataset import (  # noqa: E402
    build_d_only_dataset,
)
from experiments.precision.d2_d_only_imitation_setup.eval_protocol import (  # noqa: E402
    propose_eval_protocol,
)
from experiments.precision.d2_d_only_imitation_setup.io_util import write_json  # noqa: E402
from experiments.precision.d2_d_only_imitation_setup.model_audit import (  # noqa: E402
    audit_m111_rho_compatibility,
)
from experiments.precision.d2_d_only_imitation_setup.panel import (  # noqa: E402
    load_dev_panel_20,
    write_panel,
)
from experiments.precision.d2_d_only_imitation_setup.part1_rho_compare import (  # noqa: E402
    run_part1,
)
from experiments.precision.d2_d_only_imitation_setup.paths import OUT  # noqa: E402
from experiments.precision.d2_d_only_imitation_setup.provenance import (  # noqa: E402
    build_provenance,
)
from experiments.precision.d2_d_only_imitation_setup.sft_spec import (  # noqa: E402
    propose_sft_experiment,
)
from experiments.precision.d2_d_only_imitation_setup.write_report import (  # noqa: E402
    write_report,
)


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def readiness_gate(master: dict) -> dict:
    p1 = (master.get("part1") or {}).get("summary") or {}
    data = master.get("dataset") or {}
    audit = master.get("audit") or {}
    protocol = master.get("protocol") or {}
    sm = data.get("split_manifest") or {}
    n_train = (sm.get("train") or {}).get("n") or 0
    n_val = (sm.get("val") or {}).get("n") or 0
    n_test = (sm.get("test") or {}).get("n") or 0
    provisional = p1.get("provisional_rho")
    reasons = []
    blockers = []

    if p1.get("n_ics") == 20 and all(
        (p1.get("arms") or {}).get(a, {}).get("n") == 20
        for a in ("A_raw", "RHO_0.35", "RHO_0.45", "RHO_0.50")
    ):
        reasons.append("Part1 covers all 20 development ICs for raw + three rho arms")
    else:
        blockers.append("Part1 incomplete arm coverage")

    if provisional in (0.45, 0.50):
        reasons.append(f"provisional rho selected on development panel: {provisional}")
    else:
        blockers.append("provisional rho not selected")

    if int(data.get("n_raw_success") or 0) >= 30 and n_train >= 15 and n_val >= 5 and n_test >= 5:
        reasons.append(
            f"D-only SUCCESS_NEW corpus ready: train/val/test={n_train}/{n_val}/{n_test}"
        )
    else:
        blockers.append(
            f"dataset too small or unbalanced: success={data.get('n_raw_success')} "
            f"splits={n_train}/{n_val}/{n_test}"
        )

    if data.get("manifests"):
        reasons.append(f"dual-rho manifests present: {list((data.get('manifests') or {}).keys())}")
    else:
        blockers.append("missing encoding manifests")

    if audit.get("compatible_independent_training"):
        reasons.append("M111 architecture can train independently at either rho without codebook edits")
    else:
        blockers.append("model audit failed")

    if protocol.get("name"):
        reasons.append("D-only eval protocol specified (rejects P64 80-step)")
    else:
        blockers.append("eval protocol missing")

    limitations = [
        "Dataset reuses existing P33/P34 D IC captures (same generation procedure) rather than regenerating new donors from scratch in D2.",
        "Phase labels are stack-inferred diagnostics, not Oracle-exported enums.",
        "Provisional rho is development-panel only; sealed P64 panel untouched and unused for selection.",
        "SFT/PPO not run — closed-loop Transformer results remain unknown.",
        "Expert-state imitation success will not automatically imply encoded-Oracle closed-loop match.",
    ]

    verdict = "YES" if not blockers else "NOT YET"
    return {
        "verdict": verdict,
        "reasons": reasons,
        "blockers": blockers,
        "limitations": limitations,
        "question": (
            "Is the D-only dataset and evaluation protocol ready for a controlled "
            f"comparison of M111 Transformer imitation at rho=0.35 vs {provisional}?"
        ),
    }


def run(
    *,
    parts: set[str],
    max_per_family: int | None,
    limit_corpus: int | None,
) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    codec = M111Codec.load()
    prov = build_provenance({"parts": sorted(parts), "book_shape": list(codec.book.shape)})
    write_json(OUT / "PROVENANCE.json", prov)

    master: dict = {"generated": utc(), "parts": sorted(parts)}

    panel = load_dev_panel_20()
    write_panel("IC_DEV_PANEL_20.json", panel, extra={"role": "d0_plus_d1_robustness"})

    if "1" in parts:
        print("\n======== PART 1: rho comparison ========", flush=True)
        p1 = run_part1(panel, codec=codec)
        master["part1"] = {
            "summary": p1["summary"],
            "paired_path": "PART1_PAIRED.csv",
        }
        # keep paired lightweight in master
        write_json(OUT / "PART1_SUMMARY.json", p1["summary"])

    if "2" in parts or "3" in parts:
        print("\n======== PART 2–3: dataset + encoding ========", flush=True)
        # Determine rhos: always 0.35 and 0.45; include 0.50 if Part1 selected it or requested
        provisional = 0.45
        if (OUT / "PART1_SUMMARY.json").is_file():
            provisional = float(
                json.loads((OUT / "PART1_SUMMARY.json").read_text(encoding="utf-8")).get(
                    "provisional_rho", 0.45
                )
            )
        rhos = [0.35, 0.45]
        if provisional >= 0.50 - 1e-9:
            rhos.append(0.50)
        elif "include_rho050" in parts:
            rhos.append(0.50)
        # Always compute 0.50 encoding stats if Part1 suggested close call — include by default for completeness when Part1 done
        if "1" in parts or (OUT / "PART1_SUMMARY.json").is_file():
            if 0.50 not in rhos:
                # Include 0.50 only if Part1 shows it uniquely helps without new failures
                s = json.loads((OUT / "PART1_SUMMARY.json").read_text(encoding="utf-8"))
                if int((s.get("new_failures_vs_035") or {}).get("RHO_0.50") or 0) == 0 and int(
                    (s.get("arms") or {}).get("RHO_0.50", {}).get("success_new") or 0
                ) > int((s.get("arms") or {}).get("RHO_0.45", {}).get("success_new") or 0):
                    rhos.append(0.50)
        data = build_d_only_dataset(
            codec=codec,
            rhos=rhos,
            max_per_family=max_per_family,
            require_success=True,
            limit=limit_corpus,
        )
        master["dataset"] = {
            "n_raw_success": data["n_raw_success"],
            "n_skipped": data["n_skipped"],
            "manifests": data["manifests"],
            "encode_stats": data["encode_stats"],
            "split_manifest": data["split_manifest"],
        }

    if "4" in parts:
        print("\n======== PART 4: model audit ========", flush=True)
        master["audit"] = audit_m111_rho_compatibility()

    # Load summary pieces for protocol/sft even if parts skipped this invocation
    if "part1" not in master and (OUT / "PART1_SUMMARY.json").is_file():
        master["part1"] = {"summary": json.loads((OUT / "PART1_SUMMARY.json").read_text(encoding="utf-8"))}
    if "dataset" not in master and (OUT / "SPLIT_MANIFEST.json").is_file():
        sm = json.loads((OUT / "SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
        manifests = {}
        for rho in (0.35, 0.45, 0.50):
            p = OUT / f"SFT_MANIFEST_rho_{rho:.2f}.json"
            if p.is_file():
                manifests[f"rho_{rho:.2f}"] = p.name
        est = {}
        for rho in (0.35, 0.45, 0.50):
            p = OUT / f"ENCODE_STATS_rho_{rho:.2f}.json"
            if p.is_file():
                est[f"rho_{rho:.2f}"] = json.loads(p.read_text(encoding="utf-8"))
        cov = {}
        if (OUT / "RAW_COVERAGE.json").is_file():
            cov = json.loads((OUT / "RAW_COVERAGE.json").read_text(encoding="utf-8"))
        master["dataset"] = {
            "n_raw_success": cov.get("n_recorded_success"),
            "n_skipped": cov.get("n_skipped"),
            "manifests": manifests,
            "encode_stats": est,
            "split_manifest": sm,
        }
    if "audit" not in master and (OUT / "PART4_MODEL_COMPATIBILITY_AUDIT.json").is_file():
        master["audit"] = json.loads(
            (OUT / "PART4_MODEL_COMPATIBILITY_AUDIT.json").read_text(encoding="utf-8")
        )

    provisional = float(((master.get("part1") or {}).get("summary") or {}).get("provisional_rho") or 0.45)
    sm = (master.get("dataset") or {}).get("split_manifest") or {}
    n_train = int((sm.get("train") or {}).get("n") or 0)
    n_val = int((sm.get("val") or {}).get("n") or 0)
    n_test = int((sm.get("test") or {}).get("n") or 0)

    if "5" in parts:
        print("\n======== PART 5: eval protocol ========", flush=True)
        master["protocol"] = propose_eval_protocol(provisional_rho=provisional)

    if "6" in parts:
        print("\n======== PART 6: SFT spec ========", flush=True)
        master["sft_spec"] = propose_sft_experiment(
            provisional_rho=provisional,
            n_train=n_train,
            n_val=n_val,
            n_test=n_test,
        )

    if "protocol" not in master and (OUT / "PART5_EVAL_PROTOCOL.json").is_file():
        master["protocol"] = json.loads((OUT / "PART5_EVAL_PROTOCOL.json").read_text(encoding="utf-8"))
    if "sft_spec" not in master and (OUT / "PART6_SFT_EXPERIMENT_SPEC.json").is_file():
        master["sft_spec"] = json.loads(
            (OUT / "PART6_SFT_EXPERIMENT_SPEC.json").read_text(encoding="utf-8")
        )

    master["readiness"] = readiness_gate(master)
    write_json(OUT / "D2_MASTER.json", master)
    write_report(master)
    print("\nD2 complete →", OUT, flush=True)
    print("READINESS:", master["readiness"]["verdict"], flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D2 D-only imitation setup (no training)")
    ap.add_argument("--parts", type=str, default="1,2,3,4,5,6")
    ap.add_argument(
        "--max-per-family",
        type=int,
        default=None,
        help="Optional cap on corpus ICs per family before live Oracle recording",
    )
    ap.add_argument("--limit-corpus", type=int, default=None, help="Hard cap on corpus ICs")
    args = ap.parse_args()
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    run(parts=parts, max_per_family=args.max_per_family, limit_corpus=args.limit_corpus)


if __name__ == "__main__":
    main()
