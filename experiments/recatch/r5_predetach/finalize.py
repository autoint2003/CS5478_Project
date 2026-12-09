"""Compact r5_results.json + Q1–Q7."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.recatch.r5_predetach.paths import R5_OUT


def _load(name: str):
    p = R5_OUT / name
    return json.loads(p.read_text()) if p.is_file() else None


def finalize(
    *,
    analysis: dict | None = None,
    timing: dict | None = None,
    stochastic: dict | None = None,
    arms_meta: dict | None = None,
) -> dict:
    R5_OUT.mkdir(parents=True, exist_ok=True)
    analysis = analysis or _load("analyze.json") or {}
    timing = timing or _load("timing.json") or {}
    stochastic = stochastic or _load("stochastic.json") or {}
    donors_meta = _load("donors_meta.json") or {}
    if arms_meta is None:
        arms_json = _load("arms.json") or {}
        arms_meta = {k: arms_json.get(k) for k in ("n", "wall_s", "device")}
    else:
        arms_meta = {k: arms_meta.get(k) for k in ("n", "wall_s", "device")}

    a = analysis.get("arm_A") or {}
    b = analysis.get("arm_B") or {}
    c = analysis.get("arm_C") or {}
    d = analysis.get("arm_D_by_activation") or {}
    delta = analysis.get("detach_delta_C_minus_A_mean") or {}

    # Timing cliff: survival vs activation order
    order = [
        "first_impact",
        "impact_plus_20ms",
        "impact_plus_40ms",
        "impact_plus_60ms",
        "first_contact_degradation",
        "first_genuine_loss",
        "confirmed_detach",
    ]
    surv_curve = [
        {"activation": lab, "survival_rate": (d.get(lab) or {}).get("survival_rate"),
         "airborne_rate": (d.get(lab) or {}).get("airborne_rate"),
         "stable_rate": (d.get(lab) or {}).get("stable_rate"),
         "n": (d.get(lab) or {}).get("n")}
        for lab in order if lab in d
    ]
    early_surv = (d.get("first_impact") or {}).get("survival_rate")
    late_surv = (d.get("confirmed_detach") or {}).get("survival_rate")
    cliff = None
    if early_surv is not None and late_surv is not None:
        cliff = float(early_surv) - float(late_surv)

    # Q1: Does early R0 from impact succeed on matched donors?
    q1 = {
        "answer": (
            "yes" if (a.get("survival_rate") or 0) > 0.05
            else ("partial_airborne" if (a.get("airborne_rate") or 0) > 0.05 else "no")
        ),
        "arm_A_rates": {
            "airborne": a.get("airborne_rate"),
            "stable": a.get("stable_rate"),
            "survival": a.get("survival_rate"),
            "retention": a.get("retention_rate"),
        },
    }

    # Q2: Does A-shaped detach differ from nominal C detach?
    hard_keys = ("dist_capture", "v_rel_norm", "reach_vreq", "t_ground")
    marked = {k: delta.get(k) for k in hard_keys}
    # C−A: larger dist / v_rel / reach_vreq or smaller t_ground ⇒ harder for C
    harder = (
        (marked.get("dist_capture") or 0) > 0.005
        or (marked.get("v_rel_norm") or 0) > 0.05
        or (marked.get("reach_vreq") or 0) > 0.1
        or (marked.get("t_ground") is not None and marked["t_ground"] < -0.01)
    )
    q2 = {
        "answer": "yes_A_easier_detach" if harder else "no_clear_physical_gap_or_mixed",
        "delta_C_minus_A": marked,
        "full_delta": delta,
        "A_vs_C_survival": {"A": a.get("survival_rate"), "C": c.get("survival_rate")},
    }

    # Q3: Restore equivalence / B label match
    q3 = {
        "answer": (
            "restore_ok_labels_match"
            if (b.get("restore_checked") and b.get("restore_full_match") == b.get("restore_checked")
                and (b.get("label_match_A_rate") or 0) >= 0.9)
            else (
                "restore_ok_label_drift"
                if b.get("restore_checked") and b.get("restore_full_match") == b.get("restore_checked")
                else "restore_issues_or_unchecked"
            )
        ),
        "arm_B": b,
    }

    # Q4: Timing / delayed activation cliff
    q4 = {
        "answer": (
            "early_window_critical" if cliff is not None and cliff >= 0.1
            else ("flat_or_weak_timing" if cliff is not None else "insufficient")
        ),
        "early_minus_confirmed_survival": cliff,
        "survival_by_activation": surv_curve,
    }

    # Q5: Opening/closure latency vs event windows
    open_t = timing.get("open_t_to_0p04_mean")
    close_t = timing.get("gripper_closure_latency_s_mean")
    # Compare to typical impact→confirmed (~tens of ms) — use donor meta if present
    q5 = {
        "answer": (
            "latency_tight_or_exceeds_window"
            if open_t is not None and open_t > 0.08
            else (
                "latency_compatible_if_overlap"
                if open_t is not None
                else "unmeasured"
            )
        ),
        "timing": {
            "open_t_to_0p04_mean": open_t,
            "closure_latency_mean": close_t,
            "note": timing.get("note"),
        },
    }

    # Q6: Post-contact quality early vs late
    pc_a = (a.get("post_contact") or {})
    pc_c = (c.get("post_contact") or {})
    va, vc = pc_a.get("v_rel_mean"), pc_c.get("v_rel_mean")
    if va is not None and vc is not None and float(va) + 0.05 < float(vc):
        q6_ans = "early_contact_gentler"
    elif (pc_a.get("n_with_contact") or 0) > (pc_c.get("n_with_contact") or 0):
        q6_ans = "early_contact_more_frequent"
    else:
        q6_ans = "no_strong_post_contact_gap"
    q6 = {"answer": q6_ans, "A": pc_a, "C": pc_c}

    # Q7: Stochastic coverage on strict D
    bon_s = stochastic.get("best_of_n_survival_rate")
    det_s = stochastic.get("det_survival_rate")
    q7 = {
        "answer": (
            "coverage_nonzero_not_deployable"
            if (bon_s or 0) > 0 and (det_s or 0) == 0
            else (
                "deterministic_or_stochastic_success"
                if (bon_s or 0) > 0 or (det_s or 0) > 0
                else "no_coverage_in_budget_not_impossibility"
            )
        ),
        "stochastic": {
            k: stochastic.get(k)
            for k in (
                "n_roots", "n_rolls",
                "det_airborne_rate", "det_stable_rate", "det_survival_rate",
                "best_of_n_airborne_rate", "best_of_n_stable_rate", "best_of_n_survival_rate",
                "note",
            )
        },
    }

    results = {
        "experiment": "R5_predetach",
        "donors": donors_meta,
        "arms_meta": arms_meta,
        "arm_A": a,
        "arm_B": b,
        "arm_C": c,
        "arm_D_curve": surv_curve,
        "detach_delta_C_minus_A_mean": delta,
        "timing": timing,
        "stochastic_summary": q7["stochastic"],
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "Q5": q5,
        "Q6": q6,
        "Q7": q7,
        "answers": {
            "Q1": q1["answer"],
            "Q2": q2["answer"],
            "Q3": q3["answer"],
            "Q4": q4["answer"],
            "Q5": q5["answer"],
            "Q6": q6["answer"],
            "Q7": q7["answer"],
        },
        "constraints": {
            "no_training": True,
            "frozen_R0": "seed20",
            "sealed_P64_excluded": True,
            "live_physics_only": True,
        },
    }
    (R5_OUT / "r5_results.json").write_text(json.dumps(results, indent=1, default=str))
    # Compact answers-only
    (R5_OUT / "answers.json").write_text(json.dumps(results["answers"], indent=1))
    print(json.dumps(results["answers"], indent=1), flush=True)
    return results


def main():
    finalize()


if __name__ == "__main__":
    main()
