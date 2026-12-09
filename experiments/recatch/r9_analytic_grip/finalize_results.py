"""Compact R9 results (no large-scale training when raw unopenable)."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.recatch.r9_analytic_grip.paths import R9_OUT


def main() -> dict:
    raw = json.loads((R9_OUT / "raw_open_audit.json").read_text())["summary"]
    lift = json.loads((R9_OUT / "lift_audit.json").read_text()) if (R9_OUT / "lift_audit.json").is_file() else {}
    frozen = json.loads((R9_OUT / "frozen_diag.json").read_text()) if (R9_OUT / "frozen_diag.json").is_file() else {}
    reg = json.loads((R9_OUT / "regression.json").read_text()) if (R9_OUT / "regression.json").is_file() else {}

    out = {
        "audit": {
            "negative_qpos_origin": raw.get("origin"),
            "restoration_defect": raw.get("restoration_defect"),
            "raw18_success": raw.get("raw18_success"),
            "raw50_success": raw.get("raw50_success"),
            "clip18_success": raw.get("clip18_success"),
            "go_train_on_raw": raw.get("go_train_on_raw"),
            "rationale": raw.get("rationale"),
        },
        "analytic_grip": "OPEN->HOLD_OPEN->CLOSE with tau_open=+18, tau_secure=-18",
        "frozen_diag": frozen.get("clipped_protocol"),
        "raw_protocol": frozen.get("raw_protocol"),
        "lift_hold": {
            "downstream_frozen": lift.get("downstream_frozen"),
            "n_capture_states": lift.get("n_capture_states"),
            "rates": lift.get("rates"),
            "first_failure_counts": lift.get("first_failure_counts"),
            "note": "Prior R8 survival=0 in train curves was NOT_EVALUATED (run_survival=False), not true zero.",
        },
        "training": {
            "large_scale_6d_training": False,
            "reason": "genuine raw Strict-D states remain effectively unopenable without qpos clipping or XML change",
        },
        "remaining_bottleneck": (
            "Soft-limit finger penetration after secure-close locks the jaw under legal open "
            "forces (+18/+50). Analytic grip helps on clipped ICs but does not unlock raw. "
            "Post-capture: C2 lift/hold incomplete (survival rare)."
        ),
        "regression": reg,
        "sim_cost_note": "raw audit~13s; lift audit~2min; frozen A/B/C/D with survival ~tens of minutes",
    }
    (R9_OUT / "r9_results.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


if __name__ == "__main__":
    main()
