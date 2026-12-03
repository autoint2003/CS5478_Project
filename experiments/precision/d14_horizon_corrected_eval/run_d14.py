"""D14 orchestrator — horizon-corrected CL eval. No training / no DAgger."""

from __future__ import annotations

from datetime import datetime, timezone

from experiments.precision.d14_horizon_corrected_eval.analyze import (
    analyze_failure_times,
    build_answers,
    paired_comparisons,
)
from experiments.precision.d14_horizon_corrected_eval.context_audit import (
    audit_context_capacity,
)
from experiments.precision.d14_horizon_corrected_eval.evaluate import (
    evaluate_oracles,
    evaluate_students,
    reproduce_d12_horizon_spotcheck,
)
from experiments.precision.d14_horizon_corrected_eval.io_util import write_json
from experiments.precision.d14_horizon_corrected_eval.part_a_audit import (
    audit_d12_protocol,
)
from experiments.precision.d14_horizon_corrected_eval.paths import (
    ARMS,
    CORRECTED_HORIZON,
    D12_OUT,
    OUT,
    RHO,
    ROOT,
    SEEDS,
)
from experiments.precision.d14_horizon_corrected_eval.write_report import write_d14_report


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("[D14] Part A — protocol audit", flush=True)
    audit = audit_d12_protocol()

    print("[D14] Part C — context capacity audit", flush=True)
    ctx = audit_context_capacity()

    print("[D14] Part A — reproduce D12 H=800 spot-check (seed20 A)", flush=True)
    spot = reproduce_d12_horizon_spotcheck()
    print(
        f"  status_match={spot.get('all_status_match')} "
        f"steps_match={spot.get('all_steps_match')} "
        f"sn_match={spot.get('all_sn_match')}",
        flush=True,
    )

    print("[D14] Part B — Oracle baselines (raw + encoded ρ=0.45)", flush=True)
    oracle_rows = evaluate_oracles()

    print(f"[D14] Part B — Student corrected horizon H={CORRECTED_HORIZON}", flush=True)
    student_rows = evaluate_students(horizon=CORRECTED_HORIZON)
    # analysis continues only after all student rows complete

    print("[D14] Part D/E — failure-time + paired analysis", flush=True)
    fail = analyze_failure_times(student_rows)
    paired = paired_comparisons(student_rows, oracle_rows)
    answers = build_answers(audit, ctx, oracle_rows, student_rows, fail, paired)

    write_json(
        OUT / "PROVENANCE.json",
        {
            "experiment": "D14_horizon_corrected_eval",
            "no_training": True,
            "no_dagger": True,
            "rho": RHO,
            "corrected_horizon": CORRECTED_HORIZON,
            "seeds": list(SEEDS),
            "arms": [{"label": a, "max_pos": m} for a, m in ARMS],
            "d12_checkpoints_root": str(D12_OUT / "checkpoints").replace("\\", "/"),
            "exact_checkpoints": [
                str(D12_OUT / "checkpoints" / f"seed_{s}" / lab / "checkpoint_best.pt").replace(
                    "\\", "/"
                )
                for s in SEEDS
                for lab, _ in ARMS
            ],
            "val_panel": "traj_rows(rho=0.45, split=val) — same D12/D3 panel",
            "d0_d13_unmodified": True,
            "p64_sealed_not_accessed": True,
            "architecture_unchanged": True,
            "handoff_behavior": "autonomous (no suppression in primary metric)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "root": str(ROOT).replace("\\", "/"),
        },
    )

    write_d14_report(
        audit=audit, ctx=ctx, paired=paired, fail=fail, answers=answers, spot=spot
    )
    write_json(OUT / "D14_MASTER.json", {"answers": answers, "oracle": paired.get("oracle_summary"), "models": paired.get("per_model_summary")})
    print(f"[D14] DONE → {OUT}", flush=True)


if __name__ == "__main__":
    main()
