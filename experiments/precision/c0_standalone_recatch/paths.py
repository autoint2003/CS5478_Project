"""C0 paths and frozen constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
C0_OUT = ROOT / "results" / "experiments" / "c0_standalone_recatch"
C0_TMP = C0_OUT / "_tmp"
ROOT_DIR = ROOT / "results" / "diagnostics" / "ground_plan_c_scale50" / "raw"
ACCEPTED_DIR = ROOT_DIR / "accepted"
P64_STEP4 = ROOT / "results" / "experiments" / "p64_ppo_multiround" / "P64_step4.json"

DT = 0.02
STABLE_HOLD_S = 0.5          # initial stabilization criterion (physical audit subject)
STABLE_HOLD_STEPS = int(round(STABLE_HOLD_S / DT))
SURVIVAL_S = 12.0
LOST_FLICKER_STEPS = 8       # tolerate brief contact flicker without terminating
LIFT_TARGET_Z = 0.55
TRACK_TIMEOUT_S = 0.70
MAX_EPISODE_S = 10.0         # catch+stabilize+lift budget before survival hold

# Sealed P64 Class-C IC lineage tags (read-only; excluded from the C0 development panel)
SEALED_P64_C_TAGS = (
    "gbi_255",
    "gbi_041",
    "gbi_010",
    "gbi_014",
)
