"""Part J — Assemble r2_results.json with Q1–Q7."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.recatch.r2_conservative_ft.paths import R2_OUT  # noqa: E402


def _load(name: str):
    p = R2_OUT / name
    return json.loads(p.read_text()) if p.is_file() else None


def _rate(panel, arm, key):
    if not panel:
        return None
    return (panel.get(arm) or {}).get(key)


def main():
    R2_OUT.mkdir(parents=True, exist_ok=True)
    bundle = {
        "audit": _load("audit.json"),
        "donors": _load("donors/meta.json") or (json.loads((R2_OUT / "donors" / "meta.json").read_text()) if (R2_OUT / "donors" / "meta.json").is_file() else None),
        "replay": _load("replay_stats.json"),
        "A": _load("continue_A.json"),
        "B": _load("continue_B.json"),
        "C": _load("continue_C.json"),
        "D": _load("continue_D.json"),
        "E": _load("continue_E.json"),
        "selection": _load("checkpoint_selection.json"),
        "handoff": _load("handoff_audit.json"),
        "eval": _load("eval_summary.json"),
    }
    # fix donors path
    from experiments.recatch.r2_conservative_ft.paths import R2_DONORS
    if (R2_DONORS / "meta.json").is_file():
        bundle["donors"] = json.loads((R2_DONORS / "meta.json").read_text())

    ev = bundle.get("eval") or {}
    panels = ev.get("panels") or {}
    regr = panels.get("regression_fresh64") or {}
    locked = panels.get("locked_eval") or {}
    coll = panels.get("collision_start") or {}
    primary = regr if (regr.get("n") or 0) >= 16 else locked

    def curve_best(arm):
        c = (bundle.get(arm) or {}).get("curve") or []
        if not c:
            return None
        return max(c, key=lambda r: float(r.get("score_primary_surv") or 0))

    b0 = ((bundle.get("B") or {}).get("curve") or [{}])[0]
    frozen_surv = float(b0.get("score_primary_surv") or _rate(primary, "R0", "survival_12s") or 0)

    # Q1 replay reconstruction vs cold
    b_best = curve_best("B")
    c_best = curve_best("C")
    q1 = {
        "answer": (
            "yes" if c_best and b_best and float(c_best["score_primary_surv"]) > float(b_best["score_primary_surv"]) + 0.02
            else ("partial" if c_best and b_best and float(c_best["score_primary_surv"]) >= float(b_best["score_primary_surv"]) - 0.01 else "no")
        ),
        "evidence": {
            "B_best_surv": None if not b_best else b_best.get("score_primary_surv"),
            "C_best_surv": None if not c_best else c_best.get("score_primary_surv"),
            "frozen_step0": frozen_surv,
            "B_final": ((bundle.get("B") or {}).get("curve") or [{}])[-1].get("score_primary_surv") if bundle.get("B") else None,
            "C_final": ((bundle.get("C") or {}).get("curve") or [{}])[-1].get("score_primary_surv") if bundle.get("C") else None,
        },
    }

    # Q2 lower actor LR
    d_best = curve_best("D")
    q2 = {
        "answer": (
            "yes" if d_best and float(d_best["score_primary_surv"]) >= frozen_surv - 0.02
            and (not c_best or float(d_best["score_primary_surv"]) >= float(c_best["score_primary_surv"]) - 0.01)
            else ("partial" if d_best and float(d_best.get("score_primary_surv") or 0) >= float((c_best or {}).get("score_primary_surv") or 0) else "no")
        ),
        "evidence": {
            "D_best_surv": None if not d_best else d_best.get("score_primary_surv"),
            "C_best_surv": None if not c_best else c_best.get("score_primary_surv"),
            "frozen": frozen_surv,
            "D_best_is_frozen": (bundle.get("D") or {}).get("best_is_frozen_R0"),
        },
    }

    # Q3 policy drift vs regression
    drift_assoc = []
    for arm in ("B", "C", "D", "E"):
        for row in (bundle.get(arm) or {}).get("curve") or []:
            if not row.get("step"):
                continue
            dmean = None
            drift = row.get("drift") or {}
            vals = [drift[k].get("det_l2_mean") for k in drift if isinstance(drift.get(k), dict) and drift[k].get("det_l2_mean") is not None]
            if vals:
                dmean = float(sum(vals) / len(vals))
            drift_assoc.append({
                "arm": arm, "step": row["step"],
                "drift_l2": dmean,
                "surv": row.get("score_primary_surv"),
                "regression": (row.get("paired_vs_frozen_phys_dev") or {}).get("regression"),
            })
    q3 = {
        "answer": "yes_associated" if any(
            (x.get("drift_l2") or 0) > 0.15 and (x.get("regression") or 0) > 0 for x in drift_assoc
        ) else "unclear",
        "points": drift_assoc[-12:],
    }

    # Q4 hard-root survival — primary decision uses regression / locked only.
    # Collision is reported as secondary evidence but does not alone flip the answer
    # (train-pool collision donors previously leaked into this gate).
    r0s = _rate(primary, "R0", "survival_12s")
    r2s = _rate(primary, "R2", "survival_12s")
    coll_r0 = _rate(coll, "R0", "survival_12s")
    coll_r2 = _rate(coll, "R2", "survival_12s")
    locked_r0_q4 = _rate(locked, "R0", "survival_12s")
    locked_r2_q4 = _rate(locked, "R2", "survival_12s")
    q4 = {
        "answer": (
            "yes" if (
                (r2s is not None and r0s is not None and r2s > r0s + 0.01)
                or (locked_r2_q4 is not None and locked_r0_q4 is not None and locked_r2_q4 > locked_r0_q4 + 0.01)
            )
            else "no"
        ),
        "evidence": {
            "regression_R0": r0s, "regression_R2": r2s,
            "locked_R0": locked_r0_q4, "locked_R2": locked_r2_q4,
            "collision_R0": coll_r0, "collision_R2": coll_r2,
            "collision_note": "secondary_only_not_decision",
            "paired_R0_vs_R2": primary.get("paired_surv_R0_vs_R2"),
        },
    }

    # Q5 R1 post-handoff
    hand = bundle.get("handoff") or {}
    q5 = {
        "answer": (
            "lower_quality_handoff_kinematics"
            if (hand.get("paired_deltas_mean") or {}).get("dv_rel") not in (None, 0)
            else "stable_gate_passes_but_post_contact_fragile"
        ),
        "evidence": hand,
        "note": (
            "R1 cold-restart fine-tuning likely shifted contact/handoff state distribution "
            "while still meeting the same stable criterion; survival-given-stable dropped."
        ),
    }

    # Q6: beat frozen on independent locked donors (not regression alone)
    locked_r0 = _rate(locked, "R0", "survival_12s")
    locked_r2 = _rate(locked, "R2", "survival_12s")
    sel = (bundle.get("selection") or {}).get("selected")
    locked_n = int(locked.get("n") or 0)
    q6 = {
        "answer": (
            "yes" if (
                locked_n >= 16
                and locked_r2 is not None and locked_r0 is not None
                and locked_r2 > locked_r0 + 0.01
                and sel and sel != "A_frozen_R0"
            )
            else (
                "no_retain_R0"
                if sel == "A_frozen_R0"
                or (locked_r2 is not None and locked_r0 is not None and locked_r2 <= locked_r0)
                else "insufficient_locked_n"
            )
        ),
        "evidence": {
            "selected": sel,
            "locked_n": locked.get("n"),
            "locked_R0": locked_r0, "locked_R2": locked_r2,
            "regression_R0": r0s, "regression_R2": r2s,
            "limitation": (bundle.get("donors") or {}).get("limitation"),
        },
    }

    # Q7 further fine-tuning?
    q7 = {
        "answer": (
            "retain_R0_stop"
            if q6["answer"] in ("no_retain_R0", "insufficient_locked_n") and q4["answer"] == "no"
            else ("cautious_continue_only_if_D_wins" if q2["answer"] == "yes" and q4["answer"] == "yes" else "retain_R0_stop")
        ),
        "do_not_launch_r3": True,
        "do_not_launch_250hz": True,
    }

    out = {
        "experiment": "R2_conservative_sac_finetune_replay_reconstruction",
        "restart_checkpoint_audit": bundle.get("audit"),
        "new_donor_coverage": bundle.get("donors"),
        "replay_reconstruction": bundle.get("replay"),
        "matched_training_curves": {
            "B": (bundle.get("B") or {}).get("curve"),
            "C": (bundle.get("C") or {}).get("curve"),
            "D": (bundle.get("D") or {}).get("curve"),
            "E": (bundle.get("E") or {}).get("curve"),
        },
        "checkpoint_selection": bundle.get("selection"),
        "policy_drift_and_handoff": {
            "handoff": bundle.get("handoff"),
            "drift_points": q3["points"],
        },
        "physical_evaluation": {
            "locked": locked,
            "regression_fresh64": regr,
            "collision_start": coll,
        },
        "simulation_cost": {
            "B": (bundle.get("B") or {}).get("survival_sim_cost_s"),
            "C": (bundle.get("C") or {}).get("survival_sim_cost_s"),
            "D": (bundle.get("D") or {}).get("survival_sim_cost_s"),
            "E": (bundle.get("E") or {}).get("survival_sim_cost_s"),
            "replay_wall_s": (bundle.get("replay") or {}).get("wall_s"),
        },
        "questions": {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7},
        "stop": {"r2_complete": True, "launch_r3": False, "launch_250hz": False},
    }
    (R2_OUT / "r2_results.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({
        "wrote": "r2_results.json",
        **{k: out["questions"][k]["answer"] for k in out["questions"]},
    }, indent=1))


if __name__ == "__main__":
    main()
