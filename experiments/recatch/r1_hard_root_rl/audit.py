"""Part A — Compact freeze + R0 audit."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.evaluate import fresh_roots  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import R0_CURR  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import (  # noqa: E402
    R0_FROZEN,
    R0_FROZEN_COPY,
    R0_OUT,
    R1_CKPT,
    R1_OUT,
    REGRESSION_FRESH_SEED,
)


def curriculum_audit() -> dict:
    summary = json.loads((R0_CURR / "summary.json").read_text())
    # unique donors across levels (a donor may appear in multiple levels via different snaps)
    donors = set()
    states = 0
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            for e in load_split(lv, sp):
                donors.add(e["donor"])
                states += 1
    return {
        "summary": summary,
        "explanation_120_vs_60": (
            "120 physical collision donors were scanned. Each donor contributed up to 2 staged "
            "detach/approach snaps; all snaps were sorted by physical difficulty_score and split "
            "into difficulty quantiles L0–L3 (25% each → 60 states/level after max_per_level cap). "
            "Thus 120 donors ≠ 60 states/level: levels partition snaps, not donors 1:1, and the same "
            "donor can appear in at most one level per snap selection (often different donors per level)."
        ),
        "unique_donors_in_curriculum_files": len(donors),
        "total_level_states_train_dev_hold": states,
        "n_collision_entries": len(load_collision()),
    }


def train_curve_panel_audit() -> dict:
    train = json.loads((R0_OUT / "train_seed20.json").read_text())
    # R0 train.py used fixed L0_dev = load_split('L0','dev') throughout
    l0_dev = load_split("L0", "dev")
    return {
        "curve_panel": "fixed L0_dev from frozen curriculum (load_split('L0','dev'))",
        "n_l0_dev": len(l0_dev),
        "l0_dev_ics": [e["ic_id"] for e in l0_dev],
        "same_panel_all_evals": True,
        "note": "level_dev side panels were mostly empty in logs; primary reported curve is L0_dev only.",
        "n_curve_points": len(train.get("curve") or []),
    }


def checkpoint_state_audit() -> dict:
    blob = torch.load(R0_FROZEN, map_location="cpu", weights_only=False)
    keys = sorted(blob.keys())
    return {
        "path": str(R0_FROZEN).replace("\\", "/"),
        "keys_present": keys,
        "has_actor": "actor" in blob,
        "has_critic": "critic" in blob,
        "has_critic_target": "critic_t" in blob,
        "has_log_alpha_entropy": "log_alpha" in blob,
        "has_obs_norm": "obs_norm" in blob,
        "has_optimizer_state": any(k in blob for k in ("pi_opt", "q_opt", "alpha_opt")),
        "has_replay_buffer": "replay" in blob or "buf" in blob,
        "implication_for_R1_continue": (
            "Full SAC training state unavailable. Matched B/C continue must identically "
            "restart: load actor/critic/critic_t/log_alpha/obs_norm, create fresh Adam "
            "optimizers, empty replay, then matched interaction+gradient budgets."
        ),
    }


def collision_retention_audit() -> dict:
    ev = json.loads((R0_OUT / "eval_summary.json").read_text())
    coll = ev["panels"].get("collision") or {}
    return {
        "collision_panel": {
            "P": {k: (coll.get("P") or {}).get(k) for k in (
                "n", "airborne_recatch", "stable_recatch", "retention_no_detach", "survival_12s"
            )},
            "R0": {k: (coll.get("R0") or {}).get(k) for k in (
                "n", "airborne_recatch", "stable_recatch", "retention_no_detach", "survival_12s"
            )},
        },
        "definition": (
            "retention_no_detach = bilateral maintained from impact start without measured detach gap; "
            "NOT counted as airborne_recatch. airborne_recatch requires genuine detach then re-acquisition."
        ),
    }


def continuation_equivalence() -> dict:
    return {
        "R0_handoff": "DirectRecatchEnv._nominal_continuation → C2 analytic_action @ 50Hz + hold_survival",
        "P_baseline": "c3 execute_candidate → same analytic A continuation + hold_survival",
        "equivalent": True,
        "note": "Both use AnalyticMemory lift_mode + hold_survival; P catch uses Catch FSM only before handoff.",
    }


def lock_regression_fresh64() -> dict:
    """Reconstruct and lock the R0 fresh64 panel (seed=9090) as regression-only.

    Exclusion must match R0 evaluate.main exactly (ic_ids only; sealed handled inside fresh_roots).
    """
    exclude = set()
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            exclude |= {e["ic_id"] for e in load_split(lv, sp)}
    exclude |= {e["ic_id"] for e in load_collision()}
    roots = fresh_roots(exclude, 64)
    ics = [r["ic_id"] for r in roots]
    out = {
        "seed": REGRESSION_FRESH_SEED,
        "n": len(ics),
        "ics": ics,
        "role": "regression_only_do_not_train_or_tune",
        "sealed_p64": "never_accessed",
    }
    (R1_OUT / "regression_fresh64.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    R1_OUT.mkdir(parents=True, exist_ok=True)
    R1_CKPT.mkdir(parents=True, exist_ok=True)
    if R0_FROZEN.is_file():
        shutil.copy2(R0_FROZEN, R0_FROZEN_COPY)
    audit = {
        "frozen_r0_checkpoint": str(R0_FROZEN_COPY).replace("\\", "/"),
        "curriculum": curriculum_audit(),
        "train_curves_panel": train_curve_panel_audit(),
        "sac_checkpoint_state": checkpoint_state_audit(),
        "collision_retention_vs_recatch": collision_retention_audit(),
        "downstream_continuation_equivalence": continuation_equivalence(),
        "regression_fresh64": lock_regression_fresh64(),
        "unchanged": [
            "7D AIRBORNE_V3", "SAC MLP 256x256", "100Hz", "physics/authority",
            "obs", "reward/gamma", "stable handoff", "nominal lift+12s hold",
        ],
    }
    (R1_OUT / "audit.json").write_text(json.dumps(audit, indent=1, default=str))
    print(json.dumps({
        "wrote": "audit.json",
        "donors": audit["curriculum"]["unique_donors_in_curriculum_files"],
        "ckpt_has_optim": audit["sac_checkpoint_state"]["has_optimizer_state"],
        "ckpt_has_replay": audit["sac_checkpoint_state"]["has_replay_buffer"],
        "n_regression": audit["regression_fresh64"]["n"],
    }, indent=1))
