"""Part K — Compact r0_results.json + Q1–Q7."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.recatch.r0_direct_rl.obs import obs_meta  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import CONTROL_HZ, GAMMA, R0_CKPT, R0_CURR, R0_OUT  # noqa: E402
from experiments.recatch.r0_direct_rl.reward import reward_docs  # noqa: E402


def _load(name):
    p = R0_OUT / name
    return json.loads(p.read_text()) if p.is_file() else None


def answers(audit, curr, smoke, train, eval_s, behavior) -> dict:
    l0 = None
    if train and train.get("curve"):
        l0 = train["curve"][-1].get("l0_dev")
    elif smoke and smoke.get("curve"):
        l0 = smoke["curve"][-1].get("l0_dev")
    panels = (eval_s or {}).get("panels") or {}
    fresh = panels.get("fresh") or {}
    l0_hold = panels.get("L0_hold") or panels.get("L0_dev") or {}

    q1 = {
        "l0_final": l0,
        "smoke_reachable": None if not smoke else {
            "rew_max": (smoke.get("smoke") or {}).get("rew_max"),
            "buffer_n": (smoke.get("smoke") or {}).get("buffer_n"),
            "nan_ok": (smoke.get("smoke") or {}).get("nan_check"),
        },
        "learned_basic_recatch": bool(l0 and (l0.get("airborne_recatch") or 0) >= 0.2),
    }
    # transfer
    level_last = None
    if train and train.get("curve"):
        level_last = train["curve"][-1].get("level_dev")
    l1 = panels.get("L1_hold") or panels.get("L1_dev") or {}
    l3 = panels.get("L3_hold") or panels.get("L3_dev") or {}
    coll = panels.get("collision") or {}
    p_f = (fresh.get("P") or {})
    r_f = (fresh.get("R0") or {})
    q2 = {
        "phase_final": None if not train else train.get("phase_final"),
        "level_dev_last": level_last,
        "L1_hold_R0": (l1.get("R0") if isinstance(l1, dict) else None),
        "L3_hold_R0": (l3.get("R0") if isinstance(l3, dict) else None),
        "collision_R0": (coll.get("R0") if isinstance(coll, dict) else None),
        "transfers": bool(
            ((l1.get("R0") or {}).get("stable_recatch") or 0) > 0.05
            or ((coll.get("R0") or {}).get("stable_recatch") or 0) > 0.05
            or ((r_f.get("stable_recatch") or 0) > 0.05)
        ),
    }
    q3 = {
        "behavior": None if not behavior else behavior.get("behavior_rate_all"),
        "authority": None if not behavior else behavior.get("authority"),
        "discovers_new": bool(
            behavior
            and (
                (behavior.get("behavior_rate_all") or {}).get("simultaneous_open_and_track")
                or (behavior.get("behavior_rate_all") or {}).get("partial_opening")
            )
        ),
    }
    q4 = {
        "fresh_P": p_f,
        "fresh_R0": r_f,
        "outperforms_P_stable": bool((r_f.get("stable_recatch") or 0) > (p_f.get("stable_recatch") or 0) + 1e-9),
        "outperforms_P_airborne": bool((r_f.get("airborne_recatch") or 0) > (p_f.get("airborne_recatch") or 0) + 1e-9),
        "paired": {"stable": fresh.get("paired_stable"), "survival": fresh.get("paired_survival")},
    }
    q5 = {
        "R0_lift": r_f.get("lift_success"),
        "R0_survival": r_f.get("survival_12s"),
        "R0_survival_given_recatch": r_f.get("survival_given_recatch"),
        "P_survival": p_f.get("survival_12s"),
        "downstream_improves_with_recatch": bool(
            (r_f.get("survival_given_recatch") or 0) > (r_f.get("survival_12s") or 0) + 1e-9
        ),
    }
    # bottleneck heuristic
    bottlenecks = []
    if l0 and (l0.get("airborne_recatch") or 0) < 0.1:
        bottlenecks.append("exploration_or_reward_or_control")
    if l0 and (l0.get("airborne_recatch") or 0) >= 0.3 and (l0.get("stable_recatch") or 0) < 0.15:
        bottlenecks.append("stabilization")
    if (r_f.get("stable_recatch") or 0) > 0 and (r_f.get("survival_12s") or 0) == 0:
        bottlenecks.append("nominal_continuation_or_grasp_quality")
    if (r_f.get("drop_before_recatch") or 0) > 0.7:
        bottlenecks.append("physical_feasibility_or_timing")
    if (r_f.get("drop_before_recatch") or 0) > 0.35:
        bottlenecks.append("physical_feasibility_or_timing_on_hard_roots")
    if (r_f.get("drop_after_recatch") or 0) > 0.1:
        bottlenecks.append("stabilization_after_contact")
    if not bottlenecks:
        bottlenecks.append("see_failure_stages")
    q6 = {"dominant": bottlenecks, "fresh_drop_before": r_f.get("drop_before_recatch"),
          "fresh_drop_after": r_f.get("drop_after_recatch")}
    improving = False
    if train and train.get("curve") and len(train["curve"]) >= 3:
        s0 = train["curve"][0]["l0_dev"].get("stable_recatch") or 0
        s1 = train["curve"][-1]["l0_dev"].get("stable_recatch") or 0
        improving = s1 > s0 + 0.05
    q7 = {
        "further_rl_justified": bool(improving or q1["learned_basic_recatch"]),
        "note": "Stop after R0; no automatic R1 / sweep.",
    }
    return {
        "Q1_L0_learning": q1,
        "Q2_curriculum_transfer": q2,
        "Q3_new_behaviors": q3,
        "Q4_vs_P_physical": q4,
        "Q5_downstream": q5,
        "Q6_bottleneck": q6,
        "Q7_continue_rl": q7,
        "L0_hold_panel": l0_hold,
    }


def main():
    R0_OUT.mkdir(parents=True, exist_ok=True)
    audit = _load("action_audit.json")
    curr = json.loads((R0_CURR / "summary.json").read_text()) if (R0_CURR / "summary.json").is_file() else None
    smoke = _load("smoke.json")
    train = None
    for p in sorted(R0_OUT.glob("train_seed*.json")):
        train = json.loads(p.read_text())
    eval_s = _load("eval_summary.json")
    behavior = _load("behavior.json")
    n_ckpts = len(list(R0_CKPT.glob("*.pt"))) if R0_CKPT.is_dir() else 0

    results = {
        "environment_action_validation": audit,
        "observation": obs_meta(),
        "curriculum_coverage": curr,
        "reward_definition": reward_docs(),
        "training_curves": {
            "smoke": None if smoke is None else {"steps": smoke.get("steps"), "curve": smoke.get("curve"), "smoke": smoke.get("smoke")},
            "seed20": None if train is None else {
                "steps": train.get("steps"),
                "phase_final": train.get("phase_final"),
                "best_score": train.get("best_score"),
                "curve": train.get("curve"),
                "wall_s": train.get("wall_s"),
            },
        },
        "matched_baseline_comparison": eval_s,
        "learned_behavior_analysis": behavior,
        "simulation_cost": {
            "smoke_wall_s": None if smoke is None else smoke.get("wall_s"),
            "train_wall_s": None if train is None else train.get("wall_s"),
            "control_hz": CONTROL_HZ,
            "gamma": GAMMA,
            "n_checkpoints": n_ckpts,
        },
        "answers_Q1_Q7": answers(audit, curr, smoke, train, eval_s, behavior),
        "repro": {
            "module": "experiments.recatch.r0_direct_rl",
            "commands": [
                "python -m experiments.recatch.r0_direct_rl.action_audit",
                "python -c \"from experiments.recatch.r0_direct_rl.curriculum import build_curriculum; build_curriculum()\"",
                "python -m experiments.recatch.r0_direct_rl.train --smoke",
                "python -m experiments.recatch.r0_direct_rl.train --seed=20",
                "python -m experiments.recatch.r0_direct_rl.evaluate",
                "python -m experiments.recatch.r0_direct_rl.analyze",
                "python -m experiments.recatch.r0_direct_rl.finalize",
            ],
            "preserved": ["C0", "C1", "C2", "C2.1", "C3", "sealed_P64"],
            "stopped_after_r0": True,
        },
    }
    out = R0_OUT / "r0_results.json"
    out.write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({
        "wrote": str(out).replace("\\", "/"),
        "Q1_learned": results["answers_Q1_Q7"]["Q1_L0_learning"]["learned_basic_recatch"],
        "Q4_outperforms": results["answers_Q1_Q7"]["Q4_vs_P_physical"]["outperforms_P_stable"],
    }, indent=1))


if __name__ == "__main__":
    main()
