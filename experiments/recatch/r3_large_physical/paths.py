"""R3 paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R0_CKPT = ROOT / "results" / "experiments" / "r0_direct_rl" / "checkpoints" / "r0_seed20_best.pt"
R3_OUT = ROOT / "results" / "experiments" / "r3_large_physical"
R3_RAW = R3_OUT / "raw"
R3_GEN = R3_OUT / "generation"
R3_CURR = R3_OUT / "curriculum"
R3_CKPT = R3_OUT / "checkpoints"

TRAIN_MIN, DEV_MIN, TEST_MIN = 256, 64, 64
TRAIN_TARGET, DEV_TARGET, TEST_TARGET = 512, 128, 128
BUDGET = 300_000
BUDGET_EXTEND = 500_000
