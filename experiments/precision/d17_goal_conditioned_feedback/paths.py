"""D17 paths, fixed hyperparameters, and canonical submode definitions (shared with D16)."""

from __future__ import annotations

from pathlib import Path

from experiments.precision.d16_dz_submode_feedback.paths import (
    CRITICAL_SUBMODES,
    CTX,
    D15_OUT,
    D16_OUT,
    D2_OUT,
    DT,
    MANIFEST_045,
    RHO,
    ROOT,
    SEEDS,
    STRIDE,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
    SUPPORTED_SUBMODES,
    TARGET_SKILL,
)

D17_OUT = ROOT / "results/experiments/d17_goal_conditioned_feedback"
EPISODES_DIR = D17_OUT / "episodes"
DATASET_DIR = D17_OUT / "dataset"
CKPT_DIR = D17_OUT / "checkpoints"

__all__ = [
    "ROOT",
    "D2_OUT",
    "D15_OUT",
    "D16_OUT",
    "D17_OUT",
    "EPISODES_DIR",
    "DATASET_DIR",
    "CKPT_DIR",
    "MANIFEST_045",
    "TARGET_SKILL",
    "RHO",
    "CTX",
    "STRIDE",
    "SEEDS",
    "DT",
    "SUBMODE_NAMES",
    "SUBMODE_TO_ID",
    "SUBPHASE_TO_SUBMODE",
    "CRITICAL_SUBMODES",
    "SUPPORTED_SUBMODES",
]
