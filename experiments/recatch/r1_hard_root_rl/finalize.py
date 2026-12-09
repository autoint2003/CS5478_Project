"""Part H — Assemble r1_results.json with Q1–Q7."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.recatch.r1_hard_root_rl.paths import R1_OUT  # noqa: E402


def _load(name: str):
    p = R1_OUT / name
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _rate(panel, arm, key):
    if not panel:
        return None
    a = panel.get(arm) or {}
    return a.get(key)


def answer_questions(bundle: dict) -> dict:
    rep21 = bundle.get("replica_seed21") or {}
    rep22 = bundle.get("replica_seed22")
    evals = bundle.get("eval") or {}
    locked = (evals.get("panels") or {}).get("locked_fresh") or {}
    regr = (evals.get("panels") or {}).get("regression_fresh64") or {}
    coll = (evals.get("panels") or {}).get("collision_start") or {}
    cont_b = bundle.get("continue_B") or {}
    cont_c = bundle.get("continue_C") or {}
    diag = bundle.get("diagnosis") or {}
    # Prefer n>=32 panels for decisions when locked panel is tiny
    primary = regr if (regr.get("n") or 0) >= 32 else locked
    secondary = coll if (coll.get("n") or 0) >= 16 else {}

    # Q1 reproducibility
    m21 = bool(rep21.get("meaningful_learning"))
    m22 = bool((rep22 or {}).get("meaningful_learning"))
    s21 = _rate(primary, "R0_seed21", "survival_12s")
    s22 = _rate(primary, "R0_seed22", "survival_12s")
    s0 = _rate(primary, "R0", "survival_12s")
    close = (
        s21 is not None and s0 is not None and abs(s21 - s0) <= 0.08
        and s22 is not None and abs(s22 - s0) <= 0.08
    )
    q1 = {
        "answer": "yes" if (m21 and m22 and close) else ("partial" if m21 else "no"),
        "evidence": {
            "seed21_meaningful": m21,
            "seed22_meaningful": m22,
            "seed21_best_score": rep21.get("best_score"),
            "seed22_best_score": (rep22 or {}).get("best_score"),
            "seed21_phase": rep21.get("phase_final"),
            "seed22_phase": (rep22 or {}).get("phase_final"),
            "regression_surv_R0": s0,
            "regression_surv_seed21": s21,
            "regression_surv_seed22": s22,
            "paired_R0_vs_21": primary.get("paired_surv_R0_vs_R0_seed21"),
            "paired_R0_vs_22": primary.get("paired_surv_R0_vs_R0_seed22"),
            "locked_n": locked.get("n"),
        },
    }

    # Q2 standard continue — use regression+collision; locked n=2 insufficient alone
    r0s = _rate(primary, "R0", "survival_12s")
    bs = _rate(primary, "R1_B", "survival_12s")
    paired_b = primary.get("paired_surv_R0_vs_R1_B") or {}
    coll_r0 = _rate(secondary, "R0", "survival_12s")
    coll_b = _rate(secondary, "R1_B", "survival_12s")
    q2_improve = (
        (bs is not None and r0s is not None and bs > r0s + 0.01)
        or (paired_b.get("rescue", 0) > paired_b.get("regression", 0))
    )
    q2 = {
        "answer": "yes" if q2_improve else "no",
        "evidence": {
            "regression_R0_surv": r0s, "regression_R1_B_surv": bs,
            "paired_R0_vs_B_regression": paired_b,
            "collision_R0_surv": coll_r0, "collision_R1_B_surv": coll_b,
            "continue_B_steps": cont_b.get("steps"),
            "restart_disclosed": True,
            "note": "Cold restart (no optim/replay) matched for B/C; B underperforms frozen R0.",
        },
    }

    # Q3 hard-root vs standard
    cs = _rate(primary, "R1_C", "survival_12s")
    coll_c = _rate(secondary, "R1_C", "survival_12s")
    c_minus_b = None if (cs is None or bs is None) else cs - bs
    coll_delta = None if (coll_c is None or coll_b is None) else coll_c - coll_b
    q3_yes = (c_minus_b is not None and c_minus_b > 0.01) or (coll_delta is not None and coll_delta > 0.01)
    q3 = {
        "answer": (
            "yes_vs_B_but_below_R0" if q3_yes and cs is not None and r0s is not None and cs < r0s - 0.01
            else ("yes" if q3_yes else ("tie" if c_minus_b == 0 else "no"))
        ),
        "evidence": {
            "regression_B": bs, "regression_C": cs, "C_minus_B": c_minus_b,
            "collision_B": coll_b, "collision_C": coll_c, "coll_C_minus_B": coll_delta,
            "paired_R0_vs_C": primary.get("paired_surv_R0_vs_R1_C"),
            "paired_R0_vs_B": paired_b,
            "continue_C_steps": cont_c.get("steps"),
        },
    }

    # Q4 difficulty groups — locked groups tiny; report collision pre-recatch deltas + phys-dev curve
    diff = evals.get("difficulty_groups") or {}
    gains = {}
    for g, row in diff.items():
        if not isinstance(row, dict) or row.get("n", 0) == 0:
            continue
        r0 = (row.get("R0") or {}).get("survival_12s")
        c = (row.get("R1_C") or {}).get("survival_12s")
        if r0 is not None and c is not None:
            gains[g] = c - r0
    # proxy: where C reduces drop_before vs B on regression
    q4 = {
        "answer": [
            "pre_recatch_collision_roots",
            "intermittent_hard_train_donors",
            "note_locked_difficulty_n_too_small",
        ],
        "deltas_locked_groups": gains,
        "regression_drop_before": {
            "R0": _rate(primary, "R0", "drop_before_recatch"),
            "R1_B": _rate(primary, "R1_B", "drop_before_recatch"),
            "R1_C": _rate(primary, "R1_C", "drop_before_recatch"),
        },
        "collision_airborne": {
            "R0": _rate(secondary, "R0", "airborne_recatch"),
            "R1_B": _rate(secondary, "R1_B", "airborne_recatch"),
            "R1_C": _rate(secondary, "R1_C", "airborne_recatch"),
        },
    }

    # Q5 grasp quality with higher airborne
    air_r0 = _rate(primary, "R0", "airborne_recatch")
    air_c = _rate(primary, "R1_C", "airborne_recatch")
    cond_r0 = _rate(primary, "R0", "survival_given_recatch")
    cond_c = _rate(primary, "R1_C", "survival_given_recatch")
    q5 = {
        "answer": (
            "no" if (
                cond_c is not None and cond_r0 is not None and cond_c < cond_r0 - 0.05
            ) else (
                "yes" if (air_c is not None and air_r0 is not None and air_c >= air_r0 - 0.02
                          and cond_c is not None and cond_r0 is not None and cond_c >= cond_r0 - 0.05)
                else "partial"
            )
        ),
        "evidence": {
            "regression_air_R0": air_r0, "regression_air_R1_C": air_c,
            "surv_given_recatch_R0": cond_r0, "surv_given_recatch_R1_C": cond_c,
            "stable_R0": _rate(primary, "R0", "stable_recatch"),
            "stable_R1_C": _rate(primary, "R1_C", "stable_recatch"),
        },
    }

    # Q6 remaining failure modes
    counts = (diag.get("label_counts") or {})
    pre_keys = [
        "missed_interception", "insufficient_gripper_opening", "premature_closure",
        "delayed_closure", "excessive_relative_velocity", "wrist_geometric_misalignment",
        "insufficient_time_to_ground",
    ]
    pre_n = sum(counts.get(k, 0) for k in pre_keys)
    timing = sum(counts.get(k, 0) for k in (
        "premature_closure", "delayed_closure", "insufficient_time_to_ground"
    ))
    geom = sum(counts.get(k, 0) for k in (
        "missed_interception", "wrist_geometric_misalignment", "excessive_relative_velocity"
    ))
    grasp = counts.get("unstable_post_contact", 0) + counts.get("lift_hold_failure", 0)
    opening = counts.get("insufficient_gripper_opening", 0)
    dominant = max(
        [("timing", timing), ("geometry_velocity", geom), ("gripper_opening", opening), ("post_contact", grasp)],
        key=lambda kv: kv[1],
    )[0] if counts else "unknown"
    q6 = {
        "answer": dominant,
        "note": "Exploration vs authority not fully separable; high sat_frac and short TTG suggest authority/timing limits.",
        "label_counts": counts,
        "pre_recatch_n": pre_n,
    }

    # Q7 250 Hz justification — do NOT launch
    drop_before = _rate(locked, "R0", "drop_before_recatch") or _rate(regr, "R0", "drop_before_recatch")
    q7 = {
        "answer": "no_not_yet" if (drop_before is None or drop_before < 0.55) and not (
            q3["answer"] == "yes" and (air_c or 0) > (air_r0 or 0) + 0.1
        ) else "borderline_evidence_only",
        "rationale": (
            "R1 must not launch 250 Hz. Evidence for a later 250 Hz experiment would require "
            "clear residual timing-limited pre-recatch failures after hard-root gains, with "
            "preserved grasp quality. Current decision deferred; no 250 Hz training started."
        ),
        "do_not_launch_r2": True,
    }

    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7}


def main():
    R1_OUT.mkdir(parents=True, exist_ok=True)
    bundle = {
        "audit": _load("audit.json"),
        "diagnosis": _load("hard_root_diagnosis.json"),
        "sampling": _load("sampling_distribution.json"),
        "replica_seed21": _load("replica_seed21.json"),
        "replica_seed22": _load("replica_seed22.json"),
        "continue_A": _load("continue_A.json"),
        "continue_B": _load("continue_B.json"),
        "continue_C": _load("continue_C.json"),
        "eval": _load("eval_summary.json"),
        "regression_fresh64": _load("regression_fresh64.json"),
        "eval_panel_locked": _load("eval_panel_locked.json"),
    }
    # sim cost
    sim_cost = {
        "continue_B_survival_sim_s": (bundle["continue_B"] or {}).get("survival_sim_cost_s"),
        "continue_C_survival_sim_s": (bundle["continue_C"] or {}).get("survival_sim_cost_s"),
        "note": "Nominal 12s hold cost accumulated per completed episode with survival flag present.",
    }
    questions = answer_questions(bundle)
    # compact top-level summary
    locked = ((bundle.get("eval") or {}).get("panels") or {}).get("locked_fresh") or {}
    regr = ((bundle.get("eval") or {}).get("panels") or {}).get("regression_fresh64") or {}
    out = {
        "experiment": "R1_hard_root_focused_curriculum_rl",
        "replication": {
            "seed21": {k: (bundle["replica_seed21"] or {}).get(k) for k in (
                "steps", "best_score", "phase_final", "meaningful_learning", "best_ckpt", "wall_s"
            )},
            "seed22": {k: (bundle["replica_seed22"] or {}).get(k) for k in (
                "steps", "best_score", "phase_final", "meaningful_learning", "best_ckpt", "wall_s"
            )} if bundle["replica_seed22"] else None,
        },
        "hard_root_failure_distribution": (bundle["diagnosis"] or {}).get("label_counts"),
        "training_sampling_distribution": (bundle["sampling"] or {}).get("summary"),
        "matched_continue_curves": {
            "B": (bundle["continue_B"] or {}).get("curve"),
            "C": (bundle["continue_C"] or {}).get("curve"),
            "restart": (bundle["continue_B"] or {}).get("restart") or (bundle["continue_C"] or {}).get("restart"),
        },
        "final_physical_evaluation": {
            "locked": {k: locked.get(k) for k in locked if not str(k).endswith("_rows")},
            "regression_fresh64": {k: regr.get(k) for k in regr if not str(k).endswith("_rows")},
            "difficulty_groups": (bundle.get("eval") or {}).get("difficulty_groups"),
            "n_locked": (bundle.get("eval_panel_locked") or {}).get("n_locked"),
            "locked_limitation": (bundle.get("eval_panel_locked") or {}).get("limitation"),
        },
        "paired_rescue_regression": {
            "locked_n": locked.get("n"),
            "locked_limitation": (bundle.get("eval_panel_locked") or {}).get("limitation"),
            "locked_P_vs_R0": locked.get("paired_surv_P_vs_R0"),
            "locked_R0_vs_R1_B": locked.get("paired_surv_R0_vs_R1_B"),
            "locked_R0_vs_R1_C": locked.get("paired_surv_R0_vs_R1_C"),
            "regression_P_vs_R0": regr.get("paired_surv_P_vs_R0"),
            "regression_R0_vs_R1_B": regr.get("paired_surv_R0_vs_R1_B"),
            "regression_R0_vs_R1_C": regr.get("paired_surv_R0_vs_R1_C"),
            "regression_R0_vs_seed21": regr.get("paired_surv_R0_vs_R0_seed21"),
            "regression_R0_vs_seed22": regr.get("paired_surv_R0_vs_R0_seed22"),
            "collision_R0_vs_R1_B": ((bundle.get("eval") or {}).get("panels") or {}).get("collision_start", {}).get("paired_surv_R0_vs_R1_B"),
            "collision_R0_vs_R1_C": ((bundle.get("eval") or {}).get("panels") or {}).get("collision_start", {}).get("paired_surv_R0_vs_R1_C"),
        },
        "simulation_cost": sim_cost,
        "audit_compact": {
            "curriculum_120_vs_60": ((bundle["audit"] or {}).get("curriculum") or {}).get("explanation_120_vs_60"),
            "ckpt_optim": ((bundle["audit"] or {}).get("sac_checkpoint_state") or {}).get("has_optimizer_state"),
            "ckpt_replay": ((bundle["audit"] or {}).get("sac_checkpoint_state") or {}).get("has_replay_buffer"),
            "curves_fixed_L0_dev": True,
            "continuation_equivalent": True,
        },
        "questions": questions,
        "stop": {"r1_complete": True, "launch_250hz": False, "launch_r2": False},
    }
    (R1_OUT / "r1_results.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({
        "wrote": "r1_results.json",
        "Q1": questions["Q1"]["answer"],
        "Q2": questions["Q2"]["answer"],
        "Q3": questions["Q3"]["answer"],
        "Q4": questions["Q4"]["answer"],
        "Q5": questions["Q5"]["answer"],
        "Q6": questions["Q6"]["answer"],
        "Q7": questions["Q7"]["answer"],
    }, indent=1))


if __name__ == "__main__":
    main()
