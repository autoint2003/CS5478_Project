"""R9 paths. Does not overwrite R0–R8 or sealed P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R9_OUT = ROOT / "results" / "experiments" / "r9_analytic_grip"
R9_CKPT = R9_OUT / "checkpoints"
R9_CURR = R9_OUT / "curriculum"

R8_OUT = ROOT / "results" / "experiments" / "r8_extend"
R8_CURR = R8_OUT / "curriculum"
R8_CKPT = R8_OUT / "checkpoints" / "r8_seed20_best.pt"
R7_OUT = ROOT / "results" / "experiments" / "r7_open_audit"
R7_CKPT = R7_OUT / "checkpoints" / "r7_seed20_best.pt"
R6_OUT = ROOT / "results" / "experiments" / "r6_intercept"
R6_CURR = R6_OUT / "curriculum"
R6_CKPT = R6_OUT / "checkpoints" / "r6_seed20_best.pt"
R0_CKPT = ROOT / "results" / "experiments" / "r0_direct_rl" / "checkpoints" / "r0_seed20_best.pt"

SEED = 20
SMOKE_STEPS = 5_000
PROBE_STEPS = 40_000
MAIN_STEPS = 100_000
EXT_STEPS = 200_000
EVAL_STEPS = (0, 5_000, 20_000, 40_000, 70_000, 100_000)

TAU_OPEN = 18.0
TAU_OPEN_MAX_XML = 50.0  # diagnostic only; training uses TAU_OPEN unless approved
TAU_SECURE = -18.0

from experiments.recatch.r6_intercept.paths import (  # noqa: E402
    BATCH,
    BUFFER_SIZE,
    GAMMA,
    LR,
    N_SUB,
)
