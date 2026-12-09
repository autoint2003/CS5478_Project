"""R2 paths and budgets."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R0_OUT = ROOT / "results" / "experiments" / "r0_direct_rl"
R0_CKPT = R0_OUT / "checkpoints" / "r0_seed20_best.pt"
R1_OUT = ROOT / "results" / "experiments" / "r1_hard_root_rl"

R2_OUT = ROOT / "results" / "experiments" / "r2_conservative_ft"
R2_CKPT = R2_OUT / "checkpoints"
R2_REPLAY = R2_OUT / "replay"
R2_DONORS = R2_OUT / "donors"
R2_FROZEN = R2_CKPT / "r0_seed20_best_frozen.pt"

from experiments.recatch.r0_direct_rl.paths import (  # noqa: E402
    BATCH,
    BUFFER_SIZE,
    CONTROL_HZ,
    GAMMA,
    LR,
    START_STEPS,
)

REPLAY_TARGET = 25_000
TRAIN_STEPS = 50_000
TRAIN_EXTEND = 100_000
EVAL_EVERY = 5_000
ACTOR_LR_CONSERVATIVE = LR * 0.1
DEV_TARGET = 56
EVAL_TARGET = 64
TRAIN_EXTRA_TARGET = 192
ANCHOR_COEF = 0.05
