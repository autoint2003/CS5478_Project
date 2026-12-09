"""Write c2_results.json + c2_repro_config.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c2_stabilize_sac.audit import PART_A_AUDIT, load_discrepancy_numbers  # noqa: E402
from experiments.precision.c2_stabilize_sac.env_stab import OBS_DIM, ACT_DIM, SIM_ONLY_FEATURES, _GYM_OK  # noqa: E402
from experiments.precision.c2_stabilize_sac.paths import (  # noqa: E402
    C2_BANK,
    C2_CKPT,
    C2_OUT,
    RESIDUAL_SCALE,
    SEEDS,
    TRAIN_STEPS,
)


def _answers(results: dict) -> dict:
    matched = results.get("matched_locked_eval") or {}
    a = (matched.get("A_primary_only") or {}).get("snapshot_primary") or {}
    b = (matched.get("B_primary_only") or {}).get("snapshot_primary") or {}
    integ = results.get("integrated") or {}
    ia = integ.get("A_analytic") or {}
    ib = integ.get("B_sac") or {}
    return {
        "Q1_sac_improves_unstable": {
            "A_primary_stable": a.get("stable_recatch_rate"),
            "B_primary_stable": b.get("stable_recatch_rate"),
            "answer": "Compare B vs A on first_bilateral+early_unstable locked eval.",
        },
        "Q2_lift_and_survival": {
            "A_lift": a.get("lift_success_rate"),
            "B_lift": b.get("lift_success_rate"),
            "A_surv": a.get("survival_12s_rate"),
            "B_surv": b.get("survival_12s_rate"),
        },
        "Q3_integrated_transfer": {
            "A": ia,
            "B": ib,
        },
        "Q4_hard_states": {
            "by_phase_B": (matched.get("B_sac") or {}).get("snapshot_by_phase"),
        },
        "Q5_failure_dominance": {
            "A_drops": {k: a.get(k) for k in (
                "drop_before_stabilize_rate", "drop_during_lift_rate", "drop_during_hold_rate")},
            "B_drops": {k: b.get(k) for k in (
                "drop_before_stabilize_rate", "drop_during_lift_rate", "drop_during_hold_rate")},
            "residual_norm_B": b.get("residual_norm_mean"),
            "sat_frac_B": b.get("sat_frac_mean"),
        },
        "Q6_ready_to_freeze": {
            "selected_seed": results.get("selected_seed"),
            "criterion": "Physical survival/lift on primary phases; freeze only if B clearly beats A on locked primary and integrated conditional survival.",
        },
    }


def main():
    C2_OUT.mkdir(parents=True, exist_ok=True)
    eval_path = C2_OUT / "eval_summary.json"
    train_path = C2_OUT / "train_train.json"
    smoke_path = C2_OUT / "train_smoke.json"
    eval_blob = json.loads(eval_path.read_text()) if eval_path.is_file() else {}
    train_blob = json.loads(train_path.read_text()) if train_path.is_file() else []
    smoke_blob = json.loads(smoke_path.read_text()) if smoke_path.is_file() else []
    bank_meta = {}
    for name in ("bank_train_meta.json", "bank_eval_locked_meta.json", "events_train.json"):
        p = C2_BANK / name
        if p.is_file() and name.endswith("meta.json"):
            bank_meta[name] = json.loads(p.read_text())
        elif p.is_file() and name == "events_train.json":
            ev = json.loads(p.read_text())
            bank_meta["n_events_train"] = len(ev)

    results = {
        "part_a_audit": PART_A_AUDIT,
        "discrepancy_numbers": load_discrepancy_numbers(),
        "env": {
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "control_hz": 50,
            "gymnasium_importable": _GYM_OK,
            "sim_only_features": list(SIM_ONLY_FEATURES),
            "residual_scale": RESIDUAL_SCALE.tolist(),
            "action": "a_exec = clip(a_base + scale * a_RL), AIRBORNE_V3",
            "no_pose_restore": True,
        },
        "state_bank": bank_meta,
        "training": {
            "seeds": list(SEEDS),
            "budget_steps": TRAIN_STEPS,
            "smoke": smoke_blob,
            "train": train_blob,
        },
        "evaluation": eval_blob,
        "answers_Q1_Q6": _answers(eval_blob),
        "no_c3": True,
        "no_sft_dagger_transformer": True,
    }
    (C2_OUT / "c2_results.json").write_text(json.dumps(results, indent=1, default=str))
    repro = {
        "experiment": "C2 continuous RL post-recatch stabilization",
        "commands": [
            "python -m experiments.precision.c2_stabilize_sac.bank_expand",
            "python -m experiments.precision.c2_stabilize_sac.train smoke",
            "python -m experiments.precision.c2_stabilize_sac.train train",
            "python -m experiments.precision.c2_stabilize_sac.evaluate",
            "python -m experiments.precision.c2_stabilize_sac.finalize",
        ],
        "seeds": list(SEEDS),
        "checkpoints": str(C2_CKPT).replace("\\", "/"),
        "state_bank": str(C2_BANK).replace("\\", "/"),
        "preserved": ["C0", "C1", "sealed P64", "historical experiments"],
    }
    (C2_OUT / "c2_repro_config.json").write_text(json.dumps(repro, indent=1))
    print("wrote", C2_OUT / "c2_results.json")


if __name__ == "__main__":
    main()
