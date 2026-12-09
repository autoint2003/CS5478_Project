"""R8 paths. Does not overwrite R0–R7 or sealed P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R8_OUT = ROOT / "results" / "experiments" / "r8_extend"
R8_CKPT = R8_OUT / "checkpoints"
R8_CURR = R8_OUT / "curriculum"
R8_RAW = R8_OUT / "raw"

R7_OUT = ROOT / "results" / "experiments" / "r7_open_audit"
R7_CKPT = R7_OUT / "checkpoints" / "r7_seed20_best.pt"
R7_CKPT_LAST = R7_OUT / "checkpoints" / "r7_seed20_last.pt"
R6_OUT = ROOT / "results" / "experiments" / "r6_intercept"
R6_CURR = R6_OUT / "curriculum"
R6_CKPT = R6_OUT / "checkpoints" / "r6_seed20_best.pt"
R0_CKPT = ROOT / "results" / "experiments" / "r0_direct_rl" / "checkpoints" / "r0_seed20_best.pt"

SEED = 20
RESUME_STEPS = 100_000
MAIN_STEPS = 300_000
EVAL_STEPS = (100_000, 125_000, 150_000, 200_000, 250_000, 300_000)

# Keep R7 gripper interface
GRIP_MAP = "symmetric18"
TAU_OPEN = 18.0
TAU_SECURE = -18.0
# R8 correction: do NOT clip finger qpos on reset (changes physical jaw/contacts).
# Only clear residual secure-close command (causal controller handoff).
LEGALIZE_FINGERS = False
CLEAR_CLOSE_LATCH = True

# Physical-focused episode mix by env_steps band
PHYS_SCHEDULE = (
    (100_000, 150_000, 0.60),
    (150_000, 200_000, 0.70),
    (200_000, 300_001, 0.80),
)

from experiments.recatch.r6_intercept.paths import (  # noqa: E402
    BATCH,
    BUFFER_SIZE,
    GAMMA,
    LR,
    MIN_POST_LOSS_FLIGHT_S,
    N_SUB,
    START_STEPS,
)

N_DONORS_TRAIN_TARGET = 256
N_TEST_FRESH = 64
