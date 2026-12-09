"""Write c0_results.json + c0_repro_config.json; no Markdown reports."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c0_standalone_recatch.env_c0 import audit_dict  # noqa: E402
from experiments.precision.c0_standalone_recatch.evaluate import summarize  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import panel_summary, sealed_p64_c_ids  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import C0_OUT, C0_TMP, SEALED_P64_C_TAGS  # noqa: E402


ARCHITECTURE = {
    "historical_plan_c": {
        "package": "data_generation/oracles/plan_c",
        "stages": [
            "impact timeline / detach snaps A–E (interception.py)",
            "privileged future tape + interception candidates (future_trajectory / dynamic_catch.propose_catch_interceptions)",
            "OPEN → INTERCEPT → MATCH → CLOSE → BRAKE (dynamic_catch_sequence)",
            "post-catch hold; optional pose_correct_and_handoff inside catch tape when continuous≥150 ms",
            "Stage-1 fast world lift (catch_stabilization.fast_world_lift_sequence via run_stage1_catch_and_lift)",
            "C2 only: Precision CORRECT_DX / CORRECT_DZ / CORRECT_DTHETA then handoff",
        ],
        "datasets": "gbi_* physical roots + accepted SUCCESS_NEW experts (unified_experts plan_family=C); P21 catch_snap starts",
        "p25": "corrective DAgger from failing C rollouts; Oracle replan may call pose_correct — not used as C0 success evidence",
        "p64": "sealed 4×64 held-out panel (read-only); Class-C ICs excluded from C0 development panel",
    },
    "retained": [
        "detach snap / physical root construction",
        "jaw geometry + close gate measurements (jaw_state, _should_close)",
        "legal 7D AIRBORNE_V3 action map and step_legal",
        "fast world-z lift helper ideas",
        "pad bilateral / ground-drop latched detectors",
        "short-horizon grasp-point kinematics helpers",
    ],
    "removed": [
        "DX / DZ / DTHETA precision correction",
        "pose_correct_and_handoff and original relative grasp pose targets",
        "C2 Precision continuation / multi-skill A/B/D routing",
        "M111 tokens and unified Transformer",
        "requirement to imitate expert action sequences",
        "termination solely on transient contact flicker",
    ],
    "c0_state_machine": {
        "TRACK": "constant-velocity short-horizon object prediction; chase interception pose; gripper open",
        "CATCH": "close when object enters feasible jaw region (geometry + relative velocity)",
        "STABILIZE": "brake / follow; require 0.5 s sustained bilateral with low relative motion",
        "LIFT_AND_HOLD": "world +z lift then 12 s closed-grip survival (no pose restore)",
        "retries": "TRACK↔CATCH/STABILIZE within time budget (max 2)",
    },
}


def main() -> None:
    C0_OUT.mkdir(parents=True, exist_ok=True)
    summary = summarize() if (C0_TMP / "runs").exists() else {}
    panel_meta = {}
    if (C0_TMP / "panel_meta.json").exists():
        panel_meta = json.loads((C0_TMP / "panel_meta.json").read_text())
    elif (C0_TMP / "panel.pkl").exists():
        panel = pickle.loads((C0_TMP / "panel.pkl").read_bytes())
        panel_meta = panel_summary(panel)

    results = {
        "architecture": ARCHITECTURE,
        "panel": panel_meta,
        "sealed_p64_c_excluded": sealed_p64_c_ids(),
        "baselines": summary,
        "env_audit": audit_dict(),
        "notes": [
            "Accepted-expert root membership is descriptive only; it is not an Oracle unconditional success rate.",
            "Controllers A/B use privileged multi-rollout catch search; controller C is online only.",
            "Primary success is stable recatch + lift + 12 s survival, not pose restoration.",
        ],
    }
    (C0_OUT / "c0_results.json").write_text(json.dumps(results, indent=1))
    repro = {
        "experiment": "C0 standalone dynamic recatch controller",
        "panel": "results/diagnostics/ground_plan_c_scale50/raw/gbi_*__root.pkl excluding sealed P64 C tags",
        "sealed_p64_tags": list(SEALED_P64_C_TAGS),
        "controllers": {
            "A": "search_catch + lift_and_validate (complete C Oracle with pose_correct)",
            "B": "search_catch + run_stage1_catch_and_lift (no precision)",
            "C": "experiments.precision.c0_standalone_recatch.controller.run_c0",
        },
        "commands": [
            "python -m experiments.precision.c0_standalone_recatch.evaluate N_WORKERS N_PANEL MAX_ROLLOUTS",
            "python -m experiments.precision.c0_standalone_recatch.finalize",
        ],
        "metrics": [
            "airborne_recatch", "stable_recatch", "lift_success", "survival_12s",
            "drop_before_recatch", "drop_after_recatch", "tracking_timeout",
            "time_to_first/stable_recatch", "v_rel at/after closure", "final grasp pose distribution",
            "failure_stage",
        ],
        "no_training": True,
        "preserved": ["historical experiments", "sealed P64 panel"],
    }
    (C0_OUT / "c0_repro_config.json").write_text(json.dumps(repro, indent=1))
    print("wrote", C0_OUT / "c0_results.json", (C0_OUT / "c0_results.json").stat().st_size)


if __name__ == "__main__":
    main()
