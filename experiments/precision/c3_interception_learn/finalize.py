"""Part H — Compact c3_results.json + Q1–Q8. No separate Markdown reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c3_interception_learn.contract import FROZEN_CONTRACT  # noqa: E402
from experiments.precision.c3_interception_learn.params import param_docs  # noqa: E402
from experiments.precision.c3_interception_learn.paths import C3_CKPT, C3_DATA, C3_OUT, CONTROL_HZ  # noqa: E402


def _load(name: str):
    p = C3_OUT / name
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def answers(feas, train_q, eval_s) -> dict:
    prh = (feas or {}).get("P_R_H") or {}
    curve = (feas or {}).get("best_of_k") or {}
    buckets = (feas or {}).get("root_buckets") or {}
    arms = (eval_s or {}).get("arms") or {}
    P = arms.get("P") or prh.get("P") or {}
    H = arms.get("H") or prh.get("H") or {}
    Ls = arms.get("L-stable") or {}
    Lq = arms.get("L-quality") or {}
    R = arms.get("R") or prh.get("R") or {}

    h_stable = float(H.get("stable_recatch") or 0)
    p_stable = float(P.get("stable_recatch") or 0)
    h_air = float(H.get("airborne_recatch") or curve.get("airborne_recatch", {}).get("K=all") or 0)
    gate = bool((feas or {}).get("gate_stop_before_neural"))

    # Recovered fraction of H coverage by single-exec L
    def recover(metric, L):
        hv = float(H.get(metric) or 0)
        lv = float(L.get(metric) or 0)
        pv = float(P.get(metric) or 0)
        if hv <= 1e-9:
            return None
        return {
            "L": lv,
            "H": hv,
            "P": pv,
            "frac_of_H": lv / hv,
            "gap_to_H": hv - lv,
            "delta_vs_P": lv - pv,
        }

    obj = (eval_s or {}).get("objective_selection", {}).get("selected")
    L_dep = Lq if obj == "L-quality" else Ls if obj == "L-stable" else (Lq or Ls)

    q1 = {
        "best_of_k_airborne": curve.get("airborne_recatch"),
        "H_airborne": h_air,
        "P_airborne": float(P.get("airborne_recatch") or 0),
    }
    q2 = {
        "H_stable": h_stable,
        "H_survival": float(H.get("survival_12s") or 0),
        "root_buckets": buckets,
        "contains_high_quality_stable": h_stable > p_stable + 0.02,
    }
    q3 = {
        "unseen_roots_n": (eval_s or {}).get("n_eval_roots"),
        "L_stable": Ls,
        "L_quality": Lq,
        "selected_objective": obj,
        "can_select_on_unseen": bool(
            L_dep and (
                float(L_dep.get("stable_recatch") or 0) > float(P.get("stable_recatch") or 0) + 1e-9
                or float(L_dep.get("survival_12s") or 0) > float(P.get("survival_12s") or 0) + 1e-9
            )
        ),
    }
    q4 = {
        "airborne_delta_vs_P": {
            "L-stable": None if not Ls else float(Ls.get("airborne_recatch") or 0) - float(P.get("airborne_recatch") or 0),
            "L-quality": None if not Lq else float(Lq.get("airborne_recatch") or 0) - float(P.get("airborne_recatch") or 0),
        },
        "stable_delta_vs_P": {
            "L-stable": None if not Ls else float(Ls.get("stable_recatch") or 0) - float(P.get("stable_recatch") or 0),
            "L-quality": None if not Lq else float(Lq.get("stable_recatch") or 0) - float(P.get("stable_recatch") or 0),
        },
        "improves_both": False,
    }
    if L_dep:
        q4["improves_both"] = (
            float(L_dep.get("airborne_recatch") or 0) > float(P.get("airborne_recatch") or 0)
            and float(L_dep.get("stable_recatch") or 0) > float(P.get("stable_recatch") or 0)
        )
    q5 = {
        "survival_delta_vs_P": {
            "L-stable": None if not Ls else float(Ls.get("survival_12s") or 0) - float(P.get("survival_12s") or 0),
            "L-quality": None if not Lq else float(Lq.get("survival_12s") or 0) - float(P.get("survival_12s") or 0),
        },
        "paired": (eval_s or {}).get("paired"),
        "downstream_improves": bool(
            L_dep and float(L_dep.get("survival_12s") or 0) > float(P.get("survival_12s") or 0)
        ),
    }
    q6 = {
        "stable": recover("stable_recatch", L_dep or {}),
        "survival": recover("survival_12s", L_dep or {}),
        "airborne": recover("airborne_recatch", L_dep or {}),
    }
    # Failure attribution from eval rows if present
    rows_path = C3_OUT / "eval_rows.json"
    fail_stages = {}
    if rows_path.is_file():
        rows = json.loads(rows_path.read_text())
        for arm, rs in rows.items():
            if not rs:
                continue
            stages = {}
            for r in rs:
                if r.get("survival_12s"):
                    stages["none"] = stages.get("none", 0) + 1
                else:
                    st = r.get("drop_stage") or "unknown"
                    stages[st] = stages.get(st, 0) + 1
            fail_stages[arm] = stages
    limiting = []
    if gate:
        limiting.append("candidate_space_vs_P: H stable not materially above P (+0.02 gate)")
    if buckets.get("no_successful_recatch_candidate", 0):
        limiting.append("physical_feasibility: some roots have zero recatch candidates")
    if buckets.get("recatch_but_no_stable", 0):
        limiting.append("stabilization_or_contact_quality: recatch without stable")
    if buckets.get("stable_but_no_survival", 0):
        limiting.append("lift_or_hold: stable without survival")
    q7 = {
        "fail_stages_by_arm": fail_stages,
        "root_buckets": buckets,
        "limiting_components": limiting or ["see fail_stages and paired rescue/regression"],
    }
    lat = None
    for L in (Ls, Lq):
        if L and L.get("inference_ms_mean") is not None:
            lat = L["inference_ms_mean"]
            break
    q8 = {
        "inference_ms_mean": lat,
        "control_dt_ms": 1000.0 / CONTROL_HZ,
        "fast_enough_for_50Hz_step": None if lat is None else bool(lat < 20.0),
        "note": "One high-level selection per episode before catch FSM; low-level remains causal feedback.",
    }
    return {
        "Q1_best_of_K_recatch_coverage": q1,
        "Q2_high_quality_stable_in_space": q2,
        "Q3_select_on_unseen_roots": q3,
        "Q4_improve_airborne_and_stable": q4,
        "Q5_downstream_survival": q5,
        "Q6_recovered_best_of_K": q6,
        "Q7_remaining_failure_causes": q7,
        "Q8_latency": q8,
        "gate_stopped_before_neural": gate,
    }


def _best_closed(train_q: list | None) -> dict | None:
    if not train_q:
        return None
    best = max(train_q, key=lambda r: r.get("best_score") or -1)
    # last closed-loop row with highest score
    closed_rows = [c for c in best.get("curve", []) if c.get("dev_closed")]
    last_off = None
    for c in reversed(best.get("curve", [])):
        if c.get("dev_off"):
            last_off = c
            break
    return {
        "seed": best.get("seed"),
        "best_score": best.get("best_score"),
        "best_ckpt": best.get("best_ckpt"),
        "best_closed_loop": None if not closed_rows else max(closed_rows, key=lambda c: c.get("score") or -1).get("dev_closed"),
        "final_offline_dev": None if last_off is None else last_off.get("dev_off"),
        "final_rank_dev": None if last_off is None else last_off.get("rank_dev"),
    }


def main():
    C3_OUT.mkdir(parents=True, exist_ok=True)
    feas = _load("feasibility_summary.json")
    train_q = _load("train_q.json")
    eval_s = _load("eval_summary.json")
    split = _load("data_split.json")
    repro = _load("repro.json")

    n_feas_files = len(list(C3_DATA.glob("feas_*.pkl"))) if C3_DATA.is_dir() else 0
    n_data_files = len(list(C3_DATA.glob("data_*.pkl"))) if C3_DATA.is_dir() else 0
    n_ckpts = len(list(C3_CKPT.glob("*.pt"))) if C3_CKPT.is_dir() else 0
    n_exec_data = 0
    if C3_DATA.is_dir():
        import pickle
        for p in C3_DATA.glob("data_*.pkl"):
            try:
                n_exec_data += pickle.loads(p.read_bytes()).get("n_cands", 0)
            except Exception:
                pass

    failure = {
        "feasibility_buckets": None if feas is None else feas.get("root_buckets"),
        "eval_drop_stages": None if eval_s is None else {
            k: {sk: (eval_s.get("arms") or {}).get(k, {}).get(sk)
                for sk in ("drop_before_recatch", "drop_stabilize", "drop_lift", "drop_hold")}
            for k in ("P", "R", "L-stable", "L-quality", "H")
        },
        "limiting_components": (answers(feas, train_q, eval_s).get("Q7_remaining_failure_causes") or {}).get("limiting_components"),
        "note": (
            "Airborne best-of-K equals P on training feasibility (no new airborne roots). "
            "Learned L arms matched P on held-out eval (selects P-equivalent). "
            "Dominant failure stage: before_recatch (execution/intercept), then stabilize."
        ),
    }

    results = {
        "frozen_execution_contract": FROZEN_CONTRACT,
        "candidate_parameterization": param_docs(),
        "best_of_K_feasibility": None if feas is None else {
            "n_roots": feas.get("n_roots"),
            "n_cands_per_root": feas.get("n_cands_per_root"),
            "n_executions": feas.get("n_executions"),
            "curves": feas.get("best_of_k"),
            "P_R_H": feas.get("P_R_H"),
            "root_buckets": feas.get("root_buckets"),
            "gate_stop_before_neural": feas.get("gate_stop_before_neural"),
        },
        "dataset_and_donor_coverage": {
            "n_feasibility_root_packs": n_feas_files,
            "n_expanded_root_packs": n_data_files,
            "n_executions_feas": None if feas is None else feas.get("n_executions"),
            "n_executions_expanded": n_exec_data,
            "n_executions_total_approx": (0 if feas is None else feas.get("n_executions", 0)) + n_exec_data,
            "split_counts": None if split is None else {
                "n_train": len(split.get("train_ics", [])),
                "n_dev": len(split.get("dev_ics", [])),
                "n_eval_locked": len(split.get("eval_ics", [])),
            },
            "split": split,
        },
        "outcome_model_performance": {
            "seeds_summary": None if train_q is None else [
                {"seed": r.get("seed"), "best_score": r.get("best_score"), "best_ckpt": r.get("best_ckpt")}
                for r in train_q
            ],
            "selected": _best_closed(train_q),
            "train_curves_ref": "train_q.json",
        },
        "matched_closed_loop_evaluation": eval_s,
        "failure_analysis": failure,
        "answers_Q1_Q8": answers(feas, train_q, eval_s),
        "repro": repro or {
            "control_hz": CONTROL_HZ,
            "modules": "experiments.precision.c3_interception_learn",
            "n_checkpoints": n_ckpts,
            "seed22_sac": "optional historical C2 checkpoint only; not default C3 continuation",
            "sealed_p64": "never accessed",
            "stopped_after_c3": True,
        },
    }
    out_path = C3_OUT / "c3_results.json"
    out_path.write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({
        "wrote": str(out_path).replace("\\", "/"),
        "gate_stopped_before_neural": results["answers_Q1_Q8"]["gate_stopped_before_neural"],
        "eval_P_stable": ((eval_s or {}).get("arms") or {}).get("P", {}).get("stable_recatch"),
        "eval_L_stable": ((eval_s or {}).get("arms") or {}).get("L-stable", {}).get("stable_recatch"),
        "eval_L_quality": ((eval_s or {}).get("arms") or {}).get("L-quality", {}).get("stable_recatch"),
    }, indent=1))


if __name__ == "__main__":
    main()
