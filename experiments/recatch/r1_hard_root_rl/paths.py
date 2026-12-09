"""R1 paths — freeze R0 contract."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R0_OUT = ROOT / "results" / "experiments" / "r0_direct_rl"
R0_CKPT = R0_OUT / "checkpoints"
R0_CURR = R0_OUT / "curriculum"
R0_FROZEN = R0_CKPT / "r0_seed20_best.pt"

R1_OUT = ROOT / "results" / "experiments" / "r1_hard_root_rl"
R1_CKPT = R1_OUT / "checkpoints"
R1_POOLS = R1_OUT / "pools"
R1_TMP = R1_OUT / "_tmp"

# Frozen R0 copy under R1
R0_FROZEN_COPY = R1_CKPT / "r0_seed20_best_frozen.pt"

# Reuse R0 physics / control / reward constants
from experiments.recatch.r0_direct_rl.paths import (  # noqa: E402
    BATCH,
    BUFFER_SIZE,
    CONTROL_HZ,
    DT_POL,
    GAMMA,
    LR,
    N_SUB,
    START_STEPS,
)

CONTINUE_STEPS = 100_000
CONTINUE_EXTEND = 300_000
REPLICA_BUDGET = 300_000  # match late-R0 interaction scale (stop earlier if plateau)
DIAG_ROLLS = 4
HARD_EST_ROLLS = 3  # bounded stochastic rolls; not proof of infeasibility
EVAL_ROOTS_TARGET = 64
REGRESSION_FRESH_SEED = 9090
