"""Write c1_results.json + c1_repro_config.json (no Markdown reports, no training)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c1_causal_interception.audit import ORACLE_AUDIT, audit_c0_counting  # noqa: E402
from experiments.precision.c1_causal_interception.evaluate import summarize  # noqa: E402
from experiments.precision.c1_causal_interception.paths import C1_OUT, C1_TMP  # noqa: E402
from experiments.precision.c1_causal_interception.step_hz import supported_frequencies  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402


def _answers(summary: dict) -> dict:
    ab = summary.get("ablation_c0_panel") or {}
    o = ab.get("O") or {}
    f = ab.get("F") or {}
    p = ab.get("P") or {}
    c0 = ab.get("C0") or {}
    hz = summary.get("control_frequency") or {}
    timing = summary.get("timing") or {}
    pred = summary.get("prediction") or {}
    bank = summary.get("state_bank") or {}

    def rate(d, k):
        return d.get(k)

    # Q1: future info vs search — gap O→F vs F→P
    o_air = rate(o, "airborne_recatch_rate")
    f_air = rate(f, "airborne_recatch_rate")
    p_air = rate(p, "airborne_recatch_rate")
    c0_air = rate(c0, "airborne_recatch_rate")

    return {
        "Q1_future_vs_search": {
            "O_airborne": o_air,
            "F_airborne": f_air,
            "P_airborne": p_air,
            "search_advantage_O_minus_F": None if o_air is None or f_air is None else o_air - f_air,
            "future_tape_advantage_F_minus_P": None if f_air is None or p_air is None else f_air - p_air,
            "answer": (
                "O uses future tape + counterfactual multi-rollout hindsight search. "
                "F keeps the future tape but replaces search with deterministic scoring + one execution. "
                "P replaces the tape with causal P2. Compare O−F (search) vs F−P (future observations)."
            ),
        },
        "Q2_causal_prediction_sufficient": {
            "pred_table_free_flight_P2_100ms_grasp_m": (
                ((pred.get("free_flight") or {}).get("P2") or {}).get("100ms") or {}
            ).get("grasp_m_mean"),
            "P_vs_F_airborne": None if p_air is None or f_air is None else p_air - f_air,
            "answer": "See prediction table and F vs P ablation; sufficiency judged by interception gap F−P.",
        },
        "Q3_dominant_online_failure": {
            "C0_failure_stages": (c0.get("failure_stage_counts") or {}),
            "P_failure_stages": (p.get("failure_stage_counts") or {}),
            "timing": {
                "closure_latency_s_mean": timing.get("gripper_closure_latency_s_mean"),
                "intercept_window_s_mean": timing.get("available_intercept_window_s_mean"),
                "t_ground_s_mean": timing.get("t_ground_drop_s_mean"),
            },
            "answer": "Dominated by pre-recatch TRACK/CATCH failures when prediction/plan cannot close the O/F gap.",
        },
        "Q4_higher_control_frequency": {
            "rates": {k: {kk: (hz.get(k) or {}).get(kk) for kk in (
                "airborne_recatch_rate", "stable_recatch_rate", "survival_12s_rate"
            )} for k in ("50", "100", "250")},
            "200Hz": supported_frequencies()["200Hz"],
            "answer": "Compare 50 vs 100 vs 250 (nearest to unsupported exact 200 Hz).",
        },
        "Q5_learned_interception_params": {
            "recommend": [
                "Δt_c residual on planned catch time",
                "axial grasp offset s",
                "approach_gain / velocity-match blend residual",
                "close trigger residual (geometry/v_rel threshold)",
                "wrist alignment residual",
            ],
            "do_not_learn": ["pose restoration / DX-DZ-DTHETA", "multi-skill routing", "hindsight search"],
        },
        "Q6_state_bank_sufficient": {
            "bank": {k: {kk: vv for kk, vv in (bank.get(k) or {}).items() if kk != "samples"}
                     for k in bank},
            "restore_ok": (bank.get("restore_validation") or {}).get("all_ok"),
            "answer": "Sufficient if restore validation preserves object velocity and both train/eval donors exist.",
        },
        "Q7_strongest_causal_baseline": {
            "candidates": {
                "C0_airborne": c0_air,
                "P_airborne": p_air,
                "P_stable": rate(p, "stable_recatch_rate"),
                "P_survival": rate(p, "survival_12s_rate"),
            },
            "answer": (
                "Strongest causal (no privileged future / no hindsight search) baseline is P "
                "(causal P2 planner + shared catch FSM), else C0 if P does not dominate."
            ),
        },
    }


def main() -> None:
    C1_OUT.mkdir(parents=True, exist_ok=True)
    summary = summarize() if (C1_TMP / "runs").exists() else {}
    panel_meta = {}
    if (C1_TMP / "panel_meta.json").exists():
        panel_meta = json.loads((C1_TMP / "panel_meta.json").read_text(encoding="utf-8"))

    counting = audit_c0_counting()
    answers = _answers(summary)
    results = {
        "oracle_audit": ORACLE_AUDIT,
        "c0_counting_audit": counting,
        "panel": panel_meta,
        "sealed_p64_c_excluded": list(SEALED_P64_C_TAGS),
        "supported_control_frequencies": supported_frequencies(),
        "results": summary,
        "answers_Q1_Q7": answers,
        "confounders": [
            "O's catch_param_grid still random-shuffles a large discrete space; F/P use a fixed CatchParams template — not only information differs.",
            "dynamic_catch_sequence may still call pose_correct internally before capture_actions trim; Stage-1 path uses capture_actions only.",
            "Privileged future tape is hold-closed dynamics, not guaranteed pure free-flight.",
            "Fresh panel is smaller and unselected; variance is higher.",
        ],
        "no_training": True,
        "c2_not_launched": True,
    }
    (C1_OUT / "c1_results.json").write_text(json.dumps(results, indent=1, default=str))
    repro = {
        "experiment": "C1 causal interception and catch feasibility",
        "commands": [
            "python -m experiments.precision.c1_causal_interception.evaluate N_WORKERS N_PANEL MAX_ROLLOUTS N_FRESH",
            "python -m experiments.precision.c1_causal_interception.finalize",
        ],
        "controllers": {
            "O": "privileged Stage-1 Oracle search_catch + lift",
            "F": "privileged future tape + deterministic plan + single dynamic_catch_sequence",
            "P": "causal P2 plan + same selection/execution as F",
            "C0": "online C0 state machine",
        },
        "sealed_p64_tags": list(SEALED_P64_C_TAGS),
        "state_bank": "results/experiments/c1_causal_interception/state_bank/",
        "no_training": True,
        "preserved": ["historical experiments", "sealed P64", "C0 artifacts"],
    }
    (C1_OUT / "c1_repro_config.json").write_text(json.dumps(repro, indent=1))
    print("wrote", C1_OUT / "c1_results.json", (C1_OUT / "c1_results.json").stat().st_size)


if __name__ == "__main__":
    main()
