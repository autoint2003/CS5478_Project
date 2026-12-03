"""D18 paths, fixed experimental conditions, and shared constants."""

from __future__ import annotations

from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CTX,
    D15_OUT,
    D16_OUT,
    D17_OUT,
    DATASET_DIR as D17_DATASET_DIR,
    DT,
    EPISODES_DIR as D17_EPISODES_DIR,
    MANIFEST_045,
    RHO,
    ROOT,
    SEEDS,
    STRIDE,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
    TARGET_SKILL,
)

D18_OUT = ROOT / "results/experiments/d18_slip_dagger"
D18_DATASET_DIR = D18_OUT / "dataset"
D18_CKPT_DIR = D18_OUT / "checkpoints"

SLIP_SUBMODE_NAME = "slip_dualloop"
SLIP_SUBMODE_ID = SUBMODE_TO_ID[SLIP_SUBMODE_NAME]

MAX_SLIP_STEPS = 600  # 12.0s production SlipGoal.max_duration_s

# D17 provenance episodes whose D15 capture omitted body_mass=0.17 in dynamics_override
PROVENANCE_BODY_MASS: dict[str, float] = {
    "p34_ball_train_0019_COMBINED_dx2_dy0_dz12_th8": 0.17,
    "p34_inward_extra_250005_DZ_ONLY_dx0_dy0_dz14_th0": 0.17,
}

# 5 legal pre-action DualLoop memory variables + 1 validity flag
LEGAL_MEM_NAMES = [
    "pre_fn_target",
    "pre_fn_filt",
    "pre_force_a",
    "pre_stick_count",
    "pre_slip_count",
]
D_LEGAL_MEM = len(LEGAL_MEM_NAMES)  # 5
D_MEM_SLOT = D_LEGAL_MEM + 1        # 6 (5 normalized features + 1 mem_valid flag)

__all__ = [
    "ROOT",
    "D15_OUT",
    "D16_OUT",
    "D17_OUT",
    "D17_DATASET_DIR",
    "D17_EPISODES_DIR",
    "D18_OUT",
    "D18_DATASET_DIR",
    "D18_CKPT_DIR",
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
    "SLIP_SUBMODE_NAME",
    "SLIP_SUBMODE_ID",
    "MAX_SLIP_STEPS",
    "PROVENANCE_BODY_MASS",
    "LEGAL_MEM_NAMES",
    "D_LEGAL_MEM",
    "D_MEM_SLOT",
]
