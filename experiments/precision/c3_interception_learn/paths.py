"""C3 paths and frozen constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
C3_OUT = ROOT / "results" / "experiments" / "c3_interception_learn"
C3_TMP = C3_OUT / "_tmp"
C3_CKPT = C3_OUT / "checkpoints"
C3_DATA = C3_OUT / "outcomes"

DT = 0.02
CONTROL_HZ = 50
LIFT_TARGET_Z = 0.55
LIFT_VZ = 0.10
STABLE_HOLD_S = 0.5
STABLE_VREL = 0.40
SURVIVAL_S = 12.0
LOST_FLICKER_STEPS = 8
MAX_STAB_STEPS = 400
CATCH_HORIZON_S = 0.70

SEEDS = (20, 21, 22)
FEAS_CANDS = 32
FEAS_CANDS_EXT = 64
DATASET_BUDGET = 4000  # initial bound on candidate executions
EVAL_ROOTS_TARGET = 64
