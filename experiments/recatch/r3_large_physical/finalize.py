"""Part I — r3_results.json Q1–Q7, including early stop if donors insufficient."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.recatch.r3_large_physical.paths import R3_GEN, R3_OUT  # noqa: E402


def _load(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    R3_OUT.mkdir(parents=True, exist_ok=True)
    gen = _load(R3_GEN / "generation_stats.json") or _load(R3_GEN / "progress.json") or {}
    blocker = _load(R3_GEN / "split_blocker.json")
    meta = _load(R3_OUT / "curriculum" / "meta.json")
    train = _load(R3_OUT / "train_seed20.json")
    ev = _load(R3_OUT / "eval_summary.json") or {}
    panels = ev.get("panels") or {}
    locked = panels.get("locked_test") or {}
    regr = panels.get("regression_fresh64") or {}
    dev = panels.get("r3_dev") or {}

    def rate(panel, arm, key):
        return (panel.get(arm) or {}).get(key)

    stopped = bool((blocker or {}).get("stop_before_training")) or not meta or meta.get("stop_before_training")
    n_acc = int(gen.get("accepted") or (meta or {}).get("n_new_donors") or 0)
    q1 = {
        "answer": "yes" if n_acc >= 384 else "no",
        "accepted": n_acc,
        "attempts": gen.get("attempts"),
        "reject": gen.get("reject"),
        "eligibility": gen.get("eligibility_definition"),
        "blocker": (blocker or {}).get("blocker"),
    }
    r0s = rate(locked, "R0", "survival_12s")
    r3s = rate(locked, "R3", "survival_12s")
    dev_r0 = rate(dev, "R0", "survival_12s")
    dev_r3 = rate(dev, "R3", "survival_12s")
    q2 = {
        "answer": "not_trained" if stopped else (
            "yes" if (dev_r3 is not None and dev_r0 is not None and dev_r3 > dev_r0 + 0.02) else "no"
        ),
        "dev_R0": dev_r0, "dev_R3": dev_r3,
        "note": "No matched original-corpus from-scratch arm; not a clean data-scale ablation.",
    }
    q3 = {
        "answer": "not_trained" if stopped else "from_scratch_avoids_finetune_path",
        "init_from_r0": False if train else None,
        "best_phys_dev": (train or {}).get("best_score"),
    }
    q4 = {
        "answer": "not_evaluated" if stopped or r3s is None else (
            "yes" if r3s > (r0s or 0) + 0.02 else "no"
        ),
        "locked_R0": r0s, "locked_R3": r3s,
        "paired": locked.get("paired_R0_vs_R3"),
        "n_locked": locked.get("n"),
    }
    q5 = {
        "answer": "not_evaluated" if stopped else (
            "no" if (
                rate(locked, "R3", "survival_given_recatch") is not None
                and rate(locked, "R0", "survival_given_recatch") is not None
                and rate(locked, "R3", "survival_given_recatch") + 0.05
                < rate(locked, "R0", "survival_given_recatch")
            ) else "unclear_or_preserved"
        ),
        "surv_given_recatch_R0": rate(locked, "R0", "survival_given_recatch"),
        "surv_given_recatch_R3": rate(locked, "R3", "survival_given_recatch"),
    }
    q6 = {
        "answer": (
            "coverage_blocker" if stopped else
            "coverage_still_limited" if n_acc < 768 else "see_failure_stages"
        ),
        "drop_before_R3": rate(locked, "R3", "drop_before_recatch"),
        "drop_before_R0": rate(locked, "R0", "drop_before_recatch"),
    }
    q7 = {
        "answer": "retain_frozen_R0" if stopped or q4["answer"] != "yes" else "consider_R3",
        "do_not_launch_r4": True,
        "do_not_launch_250hz": True,
    }
    out = {
        "experiment": "R3_large_scale_physical_curriculum",
        "generation": gen,
        "donor_splits": meta or blocker,
        "curriculum_sampling": {
            "synthetic_fraction": 0.0 if meta else None,
            "levels": (meta or {}).get("level_counts"),
            "note": "Physical-only quantiles on new train donors. No hard-root oversampling.",
        },
        "training_curves": (train or {}).get("curve"),
        "train_summary": {k: (train or {}).get(k) for k in (
            "seed", "steps", "phase_final", "best_score", "init_from_r0", "wall_s", "matched_arm_note"
        )} if train else None,
        "evaluation": {
            "locked_test": {k: locked.get(k) for k in locked if "rows" not in k},
            "regression_fresh64": {k: regr.get(k) for k in regr if "rows" not in k},
            "r3_dev": {k: dev.get(k) for k in dev if "rows" not in k},
        },
        "simulation_cost": {
            "generation_wall_s": gen.get("wall_s"),
            "train_wall_s": (train or {}).get("wall_s"),
        },
        "questions": {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7},
        "stop": {"r3_complete": True, "launch_r4": False, "launch_250hz": False, "stopped_before_training": stopped},
    }
    (R3_OUT / "r3_results.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"wrote": "r3_results.json", **{k: out["questions"][k]["answer"] for k in out["questions"]}}, indent=1))


if __name__ == "__main__":
    main()
