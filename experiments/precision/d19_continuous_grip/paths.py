"""D19 paths and fixed experimental constants."""

from __future__ import annotations

from experiments.precision.d18_slip_dagger.paths import (
    CTX,
    D17_DATASET_DIR,
    D17_OUT,
    D18_CKPT_DIR,
    D18_DATASET_DIR,
    D18_OUT,
    DT,
    MAX_SLIP_STEPS,
    RHO,
    ROOT,
    SEEDS,
    SLIP_SUBMODE_ID,
    SLIP_SUBMODE_NAME,
    STRIDE,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
    TARGET_SKILL,
)

D19_OUT = ROOT / "results/experiments/d19_continuous_grip"
D19_DATASET_DIR = D19_OUT / "dataset"
D19_CKPT_DIR = D19_OUT / "checkpoints"

D19_ARM_LABELS = {
    "A": "ArmA_M111_CleanSFT",
    "B": "ArmB_ContGrip_CleanSFT",
    "C": "ArmC_M111_CleanPlusDAgger",
    "D": "ArmD_ContGrip_CleanPlusDAgger",
}

D19_ARM_USE_CONT = {
    "A": False,
    "B": True,
    "C": False,
    "D": True,
}

D19_ARM_USE_DAGGER = {
    "A": False,
    "B": False,
    "C": True,
    "D": True,
}

__all__ = [
    "ROOT",
    "D17_OUT",
    "D17_DATASET_DIR",
    "D18_OUT",
    "D18_DATASET_DIR",
    "D18_CKPT_DIR",
    "D19_OUT",
    "D19_DATASET_DIR",
    "D19_CKPT_DIR",
    "D19_ARM_LABELS",
    "D19_ARM_USE_CONT",
    "D19_ARM_USE_DAGGER",
    "CTX",
    "RHO",
    "STRIDE",
    "SEEDS",
    "DT",
    "MAX_SLIP_STEPS",
    "SLIP_SUBMODE_ID",
    "SLIP_SUBMODE_NAME",
    "SUBMODE_NAMES",
    "SUBMODE_TO_ID",
    "SUBPHASE_TO_SUBMODE",
    "TARGET_SKILL",
]
