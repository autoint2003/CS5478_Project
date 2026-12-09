"""Write c21_results.json + repro config."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c21_recovery_handoff.audit import PART_A  # noqa: E402
from experiments.precision.c21_recovery_handoff.paths import C21_OUT, SEED22_CKPT  # noqa: E402
from experiments.precision.c21_recovery_handoff.train_recovery import should_train  # noqa: E402


def _answers(summary: dict, train_blob: dict | None, decision: dict) -> dict:
    live = summary.get("live_integrated") or {}
    dev = summary.get("train_side_dev_primary") or {}
    reg = summary.get("c2_bank_regression") or {}
    fresh = summary.get("fresh_unselected") or {}

    def u(block, arm, key):
        return ((block.get(arm) or {}).get("unconditional") or {}).get(key)

    def c(block, arm, key):
        return ((block.get(arm) or {}).get("conditional_on_recatch") or {}).get(key)

    return {
        "Q1_sac_fails_after_stable": {
            "B_drop_during_lift_live": u(live, "B", "drop_during_lift_rate"),
            "C_drop_during_lift_live": u(live, "C", "drop_during_lift_rate"),
            "D_drop_during_lift_live": u(live, "D", "drop_during_lift_rate"),
            "B_residual_lift_phase": ((live.get("B") or {}).get("residual_by_phase") or {}).get("lift"),
            "answer": "Compare B/D lift drops vs C (SAC off after handoff).",
        },
        "Q2_recovery_only_vs_full": {
            "live_C_surv": c(live, "C", "survival_12s_rate"),
            "live_B_surv": c(live, "B", "survival_12s_rate"),
            "dev_C_surv": u(dev, "C", "survival_12s_rate"),
            "dev_B_surv": u(dev, "B", "survival_12s_rate"),
            "paired_C_vs_B_live": live.get("paired_C_vs_B_survival"),
        },
        "Q3_vs_native_P": {
            "live_O_surv_cond": c(live, "O", "survival_12s_rate"),
            "live_C_surv_cond": c(live, "C", "survival_12s_rate"),
            "paired_C_vs_O": live.get("paired_C_vs_O_survival"),
        },
        "Q4_transfer": {
            "fresh_C": fresh.get("C"),
            "regression_C": reg.get("C"),
            "dev_C": dev.get("C"),
        },
        "Q5_which_stabilizer": {
            "decision_train": decision,
            "train_ran": bool(train_blob),
            "recommendation_rule": (
                "Prefer recovery-only SAC (C) if it beats B and is competitive with O/A on live+fresh; "
                "else retain strongest causal analytic (A) or native P (O)."
            ),
        },
    }


def main():
    summary = json.loads((C21_OUT / "eval_summary.json").read_text()) if (C21_OUT / "eval_summary.json").is_file() else {}
    decision = should_train(summary) if summary else {"train": False, "reason": "no_eval"}
    train_path = C21_OUT / "train_recovery.json"
    train_blob = json.loads(train_path.read_text()) if train_path.is_file() else None
    decision_path = C21_OUT / "train_decision.json"
    if decision_path.is_file():
        decision = json.loads(decision_path.read_text())

    results = {
        "part_a_audit": PART_A,
        "checkpoint": str(SEED22_CKPT).replace("\\", "/"),
        "evaluation": summary,
        "train_decision": decision,
        "conditional_training": train_blob,
        "answers_Q1_Q5": _answers(summary, train_blob, decision),
        "no_c3": True,
        "preserved": ["C0", "C1", "C2", "sealed P64"],
    }
    (C21_OUT / "c21_results.json").write_text(json.dumps(results, indent=1, default=str))
    repro = {
        "experiment": "C2.1 recovery-only SAC and nominal handoff",
        "commands": [
            "python -m experiments.precision.c21_recovery_handoff.evaluate",
            "python -m experiments.precision.c21_recovery_handoff.train_recovery",
            "python -m experiments.precision.c21_recovery_handoff.finalize",
        ],
        "frozen_checkpoint": str(SEED22_CKPT).replace("\\", "/"),
        "arms": {
            "O": "native P catch + Stage-1",
            "A": "C2 analytic stabilize/lift",
            "B": "full SAC residual",
            "C": "SAC recovery then analytic lift/hold",
            "D": "analytic stabilize then SAC lift/hold",
        },
    }
    (C21_OUT / "c21_repro_config.json").write_text(json.dumps(repro, indent=1))
    print("wrote", C21_OUT / "c21_results.json")


if __name__ == "__main__":
    main()
