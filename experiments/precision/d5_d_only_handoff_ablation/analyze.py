"""Steps 5–6 — Counterfactual classification and window-position analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from experiments.precision.d5_d_only_handoff_ablation.io_util import write_json
from experiments.precision.d5_d_only_handoff_ablation.paths import OUT
from evaluation.success_criteria import WORKING_POS_MM, WORKING_THETA_DEG


def _pair_key(r: dict) -> tuple:
    return (r["seed"], r["model"], r["traj_id"])


def classify_pairs(rows: list[dict]) -> dict[str, Any]:
    by = defaultdict(dict)
    for r in rows:
        by[_pair_key(r)][r["arm"]] = r

    classes = []
    for key, arms in by.items():
        seed, model, tid = key
        a = arms.get("normal")
        b = arms.get("handoff_suppressed")
        if a is None or b is None:
            continue
        fam = a.get("family")
        auto_a = bool(a.get("autonomous_SUCCESS_NEW"))
        diag_b = bool(b.get("diagnostic_final_SUCCESS_NEW"))
        ever_full = bool(b.get("ever_diagnostic_ready"))
        ever_geom = bool(b.get("ever_geom_ready"))
        first_h = a.get("first_HANDOFF_pred_t")
        g = a.get("first_HANDOFF_geom") or {}
        premature_geom = False
        if first_h is not None and g:
            th = g.get("dtheta_deg")
            ep = g.get("e_pos_mm")
            incomplete = (ep is not None and float(ep) > WORKING_POS_MM) or (
                th is not None and float(th) > WORKING_THETA_DEG
            )
            probe_ok = bool((a.get("first_HANDOFF_probe") or {}).get("SUCCESS_NEW"))
            premature_geom = incomplete or not probe_ok

        reached_under_supp = diag_b or ever_full or ever_geom

        # Classification
        if auto_a:
            code = "D_no_HANDOFF_problem"  # succeeded under normal
        elif first_h is None and a.get("status") == "budget":
            code = "D_no_HANDOFF_problem"  # never predicted HANDOFF
        elif premature_geom and reached_under_supp:
            # Geom-ready alone is first-passage; full SUCCESS_NEW is stronger.
            if diag_b or ever_full:
                code = "A_premature_HANDOFF_only"
            else:
                code = "B_premature_plus_motion_failure"  # geom band hit but no full NEW
        elif premature_geom and not reached_under_supp:
            if (b.get("n_actions") or 0) > (a.get("n_actions") or 0) + 10:
                code = "B_premature_plus_motion_failure"
            else:
                code = "C_motion_failure_before_HANDOFF"
        elif not premature_geom and first_h is not None:
            if not auto_a and bool((a.get("first_HANDOFF_probe") or {}).get("SUCCESS_NEW")):
                code = "E_protocol_or_stability"
            else:
                code = "C_motion_failure_before_HANDOFF"
        else:
            code = "C_motion_failure_before_HANDOFF"

        classes.append(
            {
                "seed": seed,
                "model": model,
                "traj_id": tid,
                "family": fam,
                "class": code,
                "normal_auto_NEW": int(auto_a),
                "normal_status": a.get("status"),
                "normal_first_H": first_h,
                "normal_steps": a.get("n_actions"),
                "supp_diag_NEW": int(diag_b),
                "supp_ever_full_NEW": int(ever_full),
                "supp_ever_geom_ready": int(ever_geom),
                "supp_steps": b.get("n_actions"),
                "supp_reachability": b.get("reachability"),
                "theta_delta_after": (b.get("post_first_HANDOFF_motion") or {}).get("theta_improved"),
                "epos_delta_after": (b.get("post_first_HANDOFF_motion") or {}).get("epos_improved"),
                "shadow_H_frac_after": (b.get("post_first_HANDOFF_motion") or {}).get(
                    "shadow_HANDOFF_argmax_frac_after"
                ),
            }
        )

    counts = Counter(c["class"] for c in classes)
    by_seed = defaultdict(Counter)
    by_fam = defaultdict(Counter)
    by_model = defaultdict(Counter)
    for c in classes:
        by_seed[str(c["seed"])][c["class"]] += 1
        by_fam[str(c["family"])][c["class"]] += 1
        by_model[str(c["model"])][c["class"]] += 1

    # Aggregate physical reachability under suppression
    reach = Counter()
    for key, arms in by.items():
        b = arms.get("handoff_suppressed")
        if b:
            reach[b.get("reachability") or "?"] += 1

    payload = {
        "n_pairs": len(classes),
        "class_counts": dict(counts),
        "by_seed": {k: dict(v) for k, v in by_seed.items()},
        "by_family": {k: dict(v) for k, v in by_fam.items()},
        "by_model": {k: dict(v) for k, v in by_model.items()},
        "suppressed_reachability_counts": dict(reach),
        "pairs": classes,
    }
    write_json(OUT / "FAILURE_CLASSIFICATION.json", payload)
    return payload


def summarize_ablation(rows: list[dict]) -> dict[str, Any]:
    arms = defaultdict(list)
    for r in rows:
        arms[r["arm"]].append(r)
    out = {}
    for arm, rs in arms.items():
        out[arm] = {
            "n": len(rs),
            "autonomous_SUCCESS_NEW": int(sum(int(r.get("autonomous_SUCCESS_NEW") or 0) for r in rs)),
            "diagnostic_final_SUCCESS_NEW": int(
                sum(int(r.get("diagnostic_final_SUCCESS_NEW") or 0) for r in rs)
            ),
            "ever_diagnostic_ready": int(sum(int(r.get("ever_diagnostic_ready") or 0) for r in rs)),
            "ever_geom_ready": int(sum(int(r.get("ever_geom_ready") or 0) for r in rs)),
            "mean_first_HANDOFF_t": float(
                np.nanmean([r["first_HANDOFF_pred_t"] for r in rs if r.get("first_HANDOFF_pred_t") is not None])
            ),
            "mean_steps": float(np.mean([r.get("n_actions") or 0 for r in rs])),
            "n_policy_handoff": int(sum(1 for r in rs if r.get("status") == "policy_handoff")),
            "n_budget": int(sum(1 for r in rs if r.get("status") == "budget")),
            "mean_shadow_HANDOFF_argmax_frac": float(
                np.nanmean([r["shadow_HANDOFF_argmax_frac"] for r in rs if r.get("shadow_HANDOFF_argmax_frac") is not None])
            ),
        }
    write_json(OUT / "ABLATION_SUMMARY.json", out)
    return out


def synthesize_answers(master: dict[str, Any]) -> dict[str, str]:
    audit = master.get("supervision_audit") or {}
    cls = master.get("classification") or {}
    summ = master.get("ablation_summary") or {}
    counts = cls.get("class_counts") or {}
    n = cls.get("n_pairs") or 0
    a_only = counts.get("A_premature_HANDOFF_only", 0)
    b_both = counts.get("B_premature_plus_motion_failure", 0)
    c_mot = counts.get("C_motion_failure_before_HANDOFF", 0)
    d_ok = counts.get("D_no_HANDOFF_problem", 0)
    e_prot = counts.get("E_protocol_or_stability", 0)

    # Logit FP evidence
    logits = (audit.get("logit_diagnostics_val") or {})
    fp_rates = []
    for v in logits.values():
        if isinstance(v, dict) and "false_positive_rate_on_non_HANDOFF" in v:
            fp_rates.append(v["false_positive_rate_on_non_HANDOFF"])
            fp_rates.append(v.get("fp_absolute_time", {}).get("lt_160") or 0)

    q1 = audit.get("q1_draft") or "See HANDOFF_LABEL_LOSS_AUDIT.json"
    q2 = (
        f"On expert val states, models show HANDOFF FPs before terminal; "
        f"closed-loop normal arm mean first_HANDOFF_t="
        f"{(summ.get('normal') or {}).get('mean_first_HANDOFF_t')} "
        f"vs Oracle trajectories typically ~10^3 steps."
    )
    diag = (summ.get("handoff_suppressed") or {}).get("diagnostic_final_SUCCESS_NEW")
    ever = (summ.get("handoff_suppressed") or {}).get("ever_diagnostic_ready")
    n_supp = (summ.get("handoff_suppressed") or {}).get("n")
    q3 = (
        f"Under suppression: diagnostic_final SUCCESS_NEW={diag}/{n_supp}, "
        f"ever_ready={ever}/{n_supp}. "
        + (
            "Some ICs become diagnostically ready without autonomous HANDOFF."
            if (ever or 0) > 0
            else "Suppression did not yield diagnostic readiness on these val rollouts."
        )
    )
    if a_only >= b_both and a_only >= c_mot and a_only > 0:
        bottleneck = "termination prediction (premature HANDOFF) is primary for a subset"
    elif b_both + c_mot > a_only:
        bottleneck = "both: premature HANDOFF co-occurs with motion failure on most ICs"
    else:
        bottleneck = "motion prediction / other mechanisms dominate"
    q4 = (
        f"Class counts among {n} pairs: A={a_only}, B={b_both}, C={c_mot}, D={d_ok}, E={e_prot}. "
        f"Conclusion: {bottleneck}."
    )
    # Positional
    pos_hits = []
    for v in logits.values():
        if isinstance(v, dict) and v.get("fp_window_position"):
            pos_hits.append(v["fp_window_position"])
    q5 = (
        f"FP window-position stats (val expert): {pos_hits[:2]}... "
        "Chunk construction does not invent mid-episode HANDOFF labels; "
        "correlation with window index is reported but not claimed causal without intervention."
    )
    if a_only > 0 and a_only >= b_both:
        q6 = (
            "Single-factor next training intervention: HANDOFF-aware SFT "
            "(down-weight / delay HANDOFF targets; or suppress HANDOFF until pose gates) "
            "at fixed ρ=0.45 — without changing architecture/context/codebook/RL."
        )
    else:
        q6 = (
            "Single-factor next training intervention: improve motion imitation quality "
            "under HANDOFF-suppressed closed-loop diagnostics (or HANDOFF-delayed loss), "
            "rather than more transition sampling alone — still no RL/arch/context change."
        )
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6}
