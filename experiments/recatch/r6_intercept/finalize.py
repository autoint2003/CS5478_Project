"""Compact r6_results.json — no separate Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.recatch.r6_intercept.paths import R6_OUT


def _load(name):
    p = R6_OUT / name
    return json.loads(p.read_text()) if p.is_file() else None


def finalize() -> dict:
    audit = _load("audit.json") or {}
    reg = _load("regression.json") or {}
    gen = _load("generate_meta.json") or {}
    curr = None
    cp = R6_OUT / "curriculum" / "meta.json"
    if cp.is_file():
        curr = json.loads(cp.read_text())
    diag = _load("analytic_diag.json") or {}
    train = _load("train_seed20.json") or {}
    ev = _load("eval_dev.json") or {}
    ev_f = _load("eval_fresh.json") or {}

    curve = []
    for c in (train.get("curve") or []):
        od = c.get("openable_dev") or {}
        pd = c.get("phys_dev_n16") or {}
        curve.append({
            "step": c.get("step"),
            "phase": c.get("phase"),
            "cap": od.get("capture"),
            "rec": od.get("recoverable"),
            "stable": od.get("stable"),
            "surv": od.get("survival"),
            "phys_cap": pd.get("capture"),
            "phys_surv": pd.get("survival"),
            "synth_ep_frac": (c.get("sampling") or {}).get("synthetic_episode_frac"),
            "synth_tr_frac": (c.get("sampling") or {}).get("synthetic_transition_frac"),
        })

    results = {
        "experiment": "R6_intercept",
        "audit": {
            "critical_pass": (reg or {}).get("critical_pass"),
            "findings": (audit or {}).get("findings"),
            "r5_restore": (audit or {}).get("r5_restore"),
            "open_bottleneck": (audit or {}).get("open_bottleneck"),
        },
        "architecture": {
            "path": "strict_detach -> SAC_intercept -> capture_gate -> analytic -> lift/hold",
            "action": "7D continuous 100Hz",
            "learned_ends_at": "CAPTURE",
            "frozen_analytic": (diag or {}).get("frozen_analytic"),
        },
        "analytic_diag": {k: diag.get(k) for k in (
            "n_capture_states", "R0", "C2", "simple", "frozen_analytic", "freeze_reason",
        ) if diag},
        "capture_gate": {
            "confirm_s": 0.04,
            "requires": ["post_detach", "bilateral", "closing_grip", "jaw_geometry"],
            "not_required": ["0.5s_stable", "precision_pose"],
        },
        "reward": {
            "dense": "approach + relative motion match + geometry potential",
            "terminal": "capture / recoverable(analytic) / drop",
            "no_repeated_contact_bonus": True,
            "train_survival": False,
            "eval_survival": True,
        },
        "curriculum": curr,
        "generate": gen,
        "sampling_final": (train or {}).get("sampling"),
        "training_curve": curve,
        "best": (train or {}).get("best"),
        "eval_dev": ev,
        "eval_fresh": ev_f,
        "wall_s_train": (train or {}).get("wall_s"),
        "conclusion": None,
    }

    # Conclusion sketch from available metrics
    r6 = (ev or {}).get("R6") or {}
    r0 = (ev or {}).get("R0") or {}
    open_m = (ev or {}).get("R6_openable_dev") or {}
    results["conclusion"] = {
        "dev_phys_D_capture_R6": r6.get("capture"),
        "dev_phys_D_survival_R6": r6.get("survival"),
        "dev_phys_D_capture_R0": r0.get("capture"),
        "dev_phys_D_survival_R0": r0.get("survival"),
        "openable_dev_capture_R6": open_m.get("capture"),
        "openable_dev_survival_R6": open_m.get("survival"),
        "bottleneck": (
            "secure-closed Snap D often cannot reopen under TAU_OPEN=+2; "
            "interception learning assessed primarily on openable detached starts; "
            "physical Snap D remains the hard transfer target."
        ),
    }
    (R6_OUT / "r6_results.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps(results["conclusion"], indent=1), flush=True)
    return results


if __name__ == "__main__":
    finalize()
