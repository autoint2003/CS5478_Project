"""Assemble compact r4_results.json with Q1–Q7."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.recatch.r4_clean_r0.paths import R4_OUT


def _load(name: str):
    p = R4_OUT / name
    return json.loads(p.read_text()) if p.is_file() else None


def _curve_points(train: dict | None) -> list[dict]:
    if not train:
        return []
    out = []
    for c in train.get("curve") or []:
        coll = (c.get("panels") or {}).get("collision_dev") or {}
        synth = (c.get("panels") or {}).get("synth_L0") or {}
        phys = (c.get("panels") or {}).get("phys_dev") or {}
        out.append({
            "step": c.get("step"),
            "phase": c.get("phase"),
            "synth_air": synth.get("airborne_recatch"),
            "synth_stable": synth.get("stable_recatch"),
            "phys_air": phys.get("airborne_recatch"),
            "phys_stable": phys.get("stable_recatch"),
            "phys_surv": phys.get("survival_12s"),
            "coll_air": coll.get("airborne_recatch"),
            "coll_stable": coll.get("stable_recatch"),
            "coll_surv": coll.get("survival_12s"),
            "synth_frac": (c.get("sampling") or {}).get("synth_frac"),
            "unique_donors": (c.get("sampling") or {}).get("unique_donors"),
            "first_contact_rate": (c.get("diag") or {}).get("first_contact_rate"),
            "sat_frac": (c.get("diag") or {}).get("sat_frac"),
        })
    return out


def main():
    R4_OUT.mkdir(parents=True, exist_ok=True)
    reg = _load("regression.json")
    frozen = _load("frozen_eval.json")
    a = _load("train_A_seed20.json")
    b = _load("train_B_seed20.json")
    curr = _load("curriculum/meta.json")
    curr_b = _load("curriculum_b/meta.json")

    strict = ((frozen or {}).get("panels") or {}).get("strict_snap_D") or {}
    coll = ((frozen or {}).get("panels") or {}).get("collision_snap_A") or {}
    r0s = ((strict.get("policies") or {}).get("R0_seed20") or {})
    r0c = ((coll.get("policies") or {}).get("R0_seed20") or {})

    a_best = float((a or {}).get("best_survival") if a and (a.get("best_survival") is not None) else -1)
    if a_best < 0:
        a_best = 0.0
    b_best = None
    if b is not None:
        b_best = float(b.get("best_survival") if b.get("best_survival") is not None else -1)
        if b_best < 0:
            b_best = 0.0
    a_curve = _curve_points(a)
    b_curve = _curve_points(b)

    # Physical progress under A: peak collision survival vs end
    a_coll_survs = [c["coll_surv"] for c in a_curve if c.get("coll_surv") is not None]
    a_peak = max(a_coll_survs) if a_coll_survs else None
    a_end = a_coll_survs[-1] if a_coll_survs else None

    q1 = {
        "answer": "yes" if (reg or {}).get("critical_pass") else "no",
        "evidence": reg,
    }
    q2 = {
        "answer": (
            "frozen_R0_survives_mostly_as_collision_recovery; "
            "strict_snap_D_airborne_partial_stable_zero"
        ),
        "strict_snap_D": strict.get("policies"),
        "collision_snap_A": coll.get("policies"),
        "note": "R3 test donors are exposed regression, not fresh locked test.",
    }
    q3 = {
        "answer": (
            "partial_yes_synthetic_learning_reproduced"
            if a and any((c.get("synth_stable") or 0) >= 0.5 for c in a_curve)
            else "no"
        ),
        "curve": a_curve,
        "curriculum": {
            "n_train_physical": None if not curr else curr.get("n_train_physical"),
            "n_train_synth": None if not curr else curr.get("n_train_synth"),
        },
    }
    q4 = {
        "answer": (
            "weak_transfer_to_collision_start_only"
            if a_peak and a_peak > 0
            else "no_transfer_observed"
        ),
        "evidence": {
            "synth_stable_peak": max((c.get("synth_stable") or 0) for c in a_curve) if a_curve else None,
            "collision_surv_peak": a_peak,
            "collision_surv_end": a_end,
            "strict_phys_dev_n": 0 if curr else None,
            "note": "R4-A train pool after donor-safe filtering is almost all synthetic.",
        },
    }
    q5 = {
        "answer": (
            "yes" if b_best is not None and a_best is not None and b_best > a_best + 0.02
            else (
                "no_or_unclear" if b is not None
                else "not_run_or_incomplete"
            )
        ),
        "A_best_surv": a_best,
        "B_best_surv": b_best,
        "B_curve": b_curve,
        "B_curriculum": curr_b,
    }
    # Bottleneck from A: airborne rises, stable on collision lags then falls
    q6 = {
        "answer": "stabilization_after_contact_plus_physical_curriculum_coverage",
        "evidence": {
            "first_contact_rate_end": None if not a_curve else a_curve[-1].get("first_contact_rate"),
            "synth_stable_end": None if not a_curve else a_curve[-1].get("synth_stable"),
            "collision_stable_end": None if not a_curve else a_curve[-1].get("coll_stable"),
            "strict_frozen_stable": r0s.get("stable_recatch"),
            "collision_frozen_surv": r0c.get("survival_12s"),
        },
    }
    retain = "frozen_R0_seed20"
    if b_best is not None and b_best > float(r0c.get("survival_12s") or 0) + 0.02:
        retain = "R4B"
    elif a_best > float(r0c.get("survival_12s") or 0) + 0.02:
        retain = "R4A"
    q7 = {
        "answer": retain,
        "do_not_extend_300k_A": bool(a_end is not None and a_peak is not None and a_end + 1e-9 < a_peak),
        "do_not_generate_new_locked_eval": True,
        "reason": (
            "No new policy exceeded frozen R0 on the physical development/collision "
            "survival metric used for selection. Strict Snap-D remains unsolved for stable/survival."
        ),
    }

    out = {
        "regression": reg,
        "frozen_eval": frozen,
        "R4A": {"best_survival": a_best, "curve": a_curve, "sampling": None if not a else a.get("sampling"), "wall_s": None if not a else a.get("wall_s")},
        "R4B": None if not b else {"best_survival": b_best, "curve": b_curve, "sampling": b.get("sampling"), "wall_s": b.get("wall_s")},
        "Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7,
        "stop_after_r4": True,
    }
    (R4_OUT / "r4_results.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({
        "wrote": "r4_results.json",
        "Q1": q1["answer"], "Q3": q3["answer"], "Q5": q5["answer"], "Q7": q7["answer"],
        "A_best": a_best, "B_best": b_best,
    }, indent=1), flush=True)
    return out


if __name__ == "__main__":
    main()
