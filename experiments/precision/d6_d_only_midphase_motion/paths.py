"""Isolated D6 paths. Does not overwrite D0–D5 / P47T / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d6_d_only_midphase_motion"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D4_OUT = ROOT / "results/experiments/d4_d_only_transition_sampling"
D5_OUT = ROOT / "results/experiments/d5_d_only_handoff_ablation"

MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"
SEEDS = (20, 21, 22)
# Use D4 A_uniform as baseline family for restart + Model A warm comparison;
# D6 trains fresh A_uniform vs B_midphase from matched init.
MODELS_D4 = ("A_uniform", "B_transition")
RHO = 0.45
WINDOW = 160
DT = 0.02
MAX_STEPS = 4000
HORIZONS = (40, 80, 160)

# Broad sustained active-correction phases (corpus / gap analysis).
SUSTAINED_PHASES = frozenset(
    {
        "CORRECT_DTHETA",
        "CORRECT_DZ_INWARD",
        "DZ_INWARD_SLIP",
        "RESTORE_DOWN",
        "RUN_PRECISION",
    }
)
# Priority under-sampled mid-phase families for focused window sampling.
# CORRECT_DZ_INWARD alone covers ~86% of steps, so majority-DZ windows are
# only focused when they also show above-p75 step-to-step action change.
PRIORITY_MOTION_PHASES = frozenset(
    {
        "CORRECT_DTHETA",
        "DZ_INWARD_SLIP",
        "RESTORE_DOWN",
        "RUN_PRECISION",
    }
)
PRIORITY_FRAC = 0.25
DZ_ACTION_DELTA_PERCENTILE = 75.0
# Restart stratification targets
RESTART_PHASES = (
    "CORRECT_DTHETA",
    "CORRECT_DZ_INWARD",
    "DZ_INWARD_SLIP",
    "RESTORE_DOWN",
    "SETTLE_HOLD",
)
