"""R7 paths. Does not overwrite R0–R6 or sealed P64."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R7_OUT = ROOT / "results" / "experiments" / "r7_open_audit"
R7_CKPT = R7_OUT / "checkpoints"
R6_OUT = ROOT / "results" / "experiments" / "r6_intercept"
R6_CURR = R6_OUT / "curriculum"
R6_CKPT = R6_OUT / "checkpoints" / "r6_seed20_best.pt"
R0_CKPT = ROOT / "results" / "experiments" / "r0_direct_rl" / "checkpoints" / "r0_seed20_best.pt"

SEED = 20
SMOKE_STEPS = 5_000
PROBE_STEPS = 40_000
MAIN_STEPS = 100_000
EVAL_STEPS = (0, 5_000, 10_000, 20_000, 40_000, 70_000, 100_000)

# Grip interface (software only; XML actuator ±50 unchanged)
GRIP_MAP = "symmetric18"
TAU_OPEN = 18.0
TAU_SECURE = -18.0
LEGALIZE_FINGERS = True  # clip illegal qpos<0 only; never pre-open aperture

# Reuse R6 SAC hyperparameters
from experiments.recatch.r6_intercept.paths import (  # noqa: E402
    BATCH,
    BUFFER_SIZE,
    GAMMA,
    LR,
    N_SUB,
    START_STEPS,
)
