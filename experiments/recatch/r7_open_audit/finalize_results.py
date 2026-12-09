"""Compact R7 results aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.recatch.r7_open_audit.paths import R7_OUT


def main() -> dict:
    audit = json.loads((R7_OUT / "audit.json").read_text())
    diag = json.loads((R7_OUT / "opening_diag.json").read_text())
    gono = json.loads((R7_OUT / "gono.json").read_text())
    reg = json.loads((R7_OUT / "regression.json").read_text())
    train = json.loads((R7_OUT / "train_seed20.json").read_text())
    ev = json.loads((R7_OUT / "eval_dev.json").read_text())

    P = ev.get("P")
    if isinstance(P, list):
        P = {
            "n": len(P),
            "capture": float(np.mean([bool(r.get("airborne_recatch")) for r in P])),
            "stable": float(np.mean([bool(r.get("stable_recatch")) for r in P])),
            "survival": float(np.mean([bool(r.get("survival_12s")) for r in P])),
            "available": True,
        }

    keys = (
        "success_before_ground_rate",
        "mean_t_to_need",
        "mean_t_20mm",
        "mean_t_30mm",
        "mean_t_40mm",
        "mean_max_opening",
        "mean_max_opening_vel",
        "mean_actuator_force",
    )
    sweep = {
        c: {k: diag["phys_dev"]["by_condition"][c][k] for k in keys}
        for c in ("raw_tau2", "raw_tau18", "legal_tau2", "legal_tau5", "legal_tau10", "legal_tau18")
    }
    curves = diag.get("opening_curves") or {}
    curve_compact = {
        k: {
            "t": v["t"][::5],
            "mean_opening": [round(x, 4) for x in v["mean_opening"][::5]],
        }
        for k, v in curves.items()
        if k in ("raw_tau2", "legal_tau2", "legal_tau18")
    }
    out = {
        "actuator_diagnosis": {
            "cause": audit["cause_primary"],
            "detail": audit["cause_detail"],
            "xml_ctrlrange": audit["actuator8"]["ctrlrange"],
            "units": audit["actuator8"]["units"],
            "historical_TAU_OPEN_software": True,
            "physical_model_changed": False,
            "preferred_map": "tau = -18 * action",
            "close_unchanged": -18.0,
            "software_corrections": audit["software_corrections"],
            "phys_below_limit_n": audit["phys_dev"]["below_limit_n"],
        },
        "opening_sweep_phys_dev_n23": sweep,
        "opening_curves_compact": curve_compact,
        "gono": gono,
        "regression": reg,
        "map": "symmetric18 tau=-18*a",
        "confound": (
            "R7 also legalizes illegal finger qpos<0 on restore (software); "
            "R0/R6 eval keep original restore"
        ),
        "train_curve": [
            {
                "step": r["step"],
                "phase": r["phase"],
                "open_cap": (r.get("openable_dev") or {}).get("capture"),
                "phys_cap": (r.get("phys_dev") or {}).get("capture"),
                "phys_rec": (r.get("phys_dev") or {}).get("recoverable"),
            }
            for r in train.get("curve", [])
        ],
        "best": train.get("best"),
        "matched_phys_dev": {
            "P": P,
            "R0": ({k: ev["R0"][k] for k in ev["R0"] if k != "rows"} if ev.get("R0") else None),
            "R6": ev.get("R6"),
            "R7": ev.get("R7"),
            "paired_capture": ev.get("paired_R6_R7_capture"),
            "paired_recoverable": ev.get("paired_R6_R7_recoverable"),
        },
        "remaining_bottleneck": (
            "post-capture stabilize/lift/hold "
            "(P(stable|capture)=0.6, P(survival|stable)=0.33); "
            "interception still misses ~57% Strict-D"
        ),
        "sim_cost_note": (
            "smoke~8min; to40k~3h; 40k->100k~7.5h; matched eval~8min "
            "(wall, single host)"
        ),
        "checkpoint": str(R7_OUT / "checkpoints" / "r7_seed20_best.pt"),
    }
    (R7_OUT / "r7_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return out


if __name__ == "__main__":
    main()
