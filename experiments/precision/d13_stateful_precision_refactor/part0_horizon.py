"""Part 0 — D12 evaluation horizon audit (read-only; does not rewrite D12)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.precision.d13_stateful_precision_refactor.io_util import write_json
from experiments.precision.d13_stateful_precision_refactor.paths import (
    D12_OUT,
    MANIFEST_045,
    ORACLE_ACTION_BUDGET_DEFAULT,
    OUT,
    RECOMMENDED_CL_HORIZON,
)


def audit_evaluation_horizon() -> dict:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    val = [r for r in man["trajectories"] if r["split"] == "val"]
    lens_tr = [int(r.get("n_steps_with_handoff") or 0) for r in train]
    lens_va = [int(r.get("n_steps_with_handoff") or 0) for r in val]

    d12_eval = Path(
        "experiments/precision/d12_full_history_transformer/eval_cl.py"
    ).resolve()
    # Documented from source inspection
    d12_budget = 800
    applies_to = {
        "full_autonomous_episodes": True,
        "handoff_suppressed_diagnostics": True,
        "expert_state_restarts": False,
        "note": (
            "D12 eval_cl.rollout(max_steps=800) applies to both normal autonomous "
            "and HANDOFF-suppressed arms. Expert-state restarts were not implemented "
            "in the D12 CL harness."
        ),
    }

    frac_tr_gt = float(np.mean([1.0 if x > d12_budget else 0.0 for x in lens_tr]))
    frac_va_gt = float(np.mean([1.0 if x > d12_budget else 0.0 for x in lens_va])) if lens_va else None

    # Check D12 CL outcomes for budget stops
    budget_stops = 0
    n_cl = 0
    cl_dir = D12_OUT / "closedloop"
    if cl_dir.is_dir():
        for p in cl_dir.glob("seed*_val.json"):
            rows = json.loads(p.read_text(encoding="utf-8"))
            for r in rows:
                n_cl += 1
                if r.get("status") == "budget" or int(r.get("n_actions") or 0) >= d12_budget:
                    budget_stops += 1

    out = {
        "d12_max_steps": d12_budget,
        "applies_to": applies_to,
        "oracle_global_action_budget_default": ORACLE_ACTION_BUDGET_DEFAULT,
        "d2_train_length": {
            "min": int(min(lens_tr)),
            "median": int(np.median(lens_tr)),
            "p90": int(np.percentile(lens_tr, 90)),
            "max": int(max(lens_tr)),
            "frac_longer_than_800": frac_tr_gt,
            "frac_longer_than_2500": float(np.mean([1.0 if x > 2500 else 0.0 for x in lens_tr])),
        },
        "d2_val_length": {
            "min": int(min(lens_va)) if lens_va else None,
            "median": int(np.median(lens_va)) if lens_va else None,
            "max": int(max(lens_va)) if lens_va else None,
            "frac_longer_than_800": frac_va_gt,
        },
        "d12_cl_budget_stop_fraction": float(budget_stops / max(1, n_cl)),
        "n_cl_rows_inspected": n_cl,
        "confound": (
            "YES — D12 autonomous horizon (800) is shorter than most production Oracle "
            "trajectories (train median ~3040, max 4594). Many D12 rollouts stop on "
            "budget without policy HANDOFF, so SUCCESS_NEW=0 cannot be attributed solely "
            "to context length. Do not silently reinterpret D12 artifacts."
        ),
        "recommended_full_episode_horizon": RECOMMENDED_CL_HORIZON,
        "recommendation": (
            f"Future CL comparisons should use max_steps≥{RECOMMENDED_CL_HORIZON} "
            f"(or Oracle global_action_budget with explicit terminal probe), "
            "separately from short-horizon local-control diagnostics (H=40/80/160)."
        ),
        "d12_artifacts_preserved": True,
        "source_file": str(d12_eval).replace("\\", "/"),
    }
    write_json(OUT / "EVALUATION_HORIZON_AUDIT.json", out)
    return out
