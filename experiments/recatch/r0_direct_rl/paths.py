"""R0 paths and frozen constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R0_OUT = ROOT / "results" / "experiments" / "r0_direct_rl"
R0_CKPT = R0_OUT / "checkpoints"
R0_CURR = R0_OUT / "curriculum"
R0_TMP = R0_OUT / "_tmp"

DT_PHYS = 0.002
N_SUB_50 = 10
N_SUB_100 = 5
N_SUB_250 = 2
CONTROL_HZ = 100  # initial training rate
N_SUB = N_SUB_100
DT_POL = DT_PHYS * N_SUB  # 0.01 s

# Time-equivalent discount vs historical 50 Hz gamma=0.99
GAMMA_50 = 0.99
GAMMA = float(GAMMA_50 ** (DT_POL / 0.02))

LIFT_TARGET_Z = 0.55
LIFT_VZ = 0.10
STABLE_HOLD_S = 0.5
STABLE_VREL = 0.40
STABLE_WREL = 1.50
SURVIVAL_S = 12.0
LOST_FLICKER_STEPS = 16  # 0.16 s @ 100 Hz
MAX_EPISODE_S = 4.0
MAX_EPISODE_STEPS = int(MAX_EPISODE_S / DT_POL)

SEEDS = (20, 21, 22)
SMOKE_STEPS = 8_000
L0_STEPS = 100_000
TOTAL_BUDGET = 400_000
BUFFER_SIZE = 1_000_000
BATCH = 256
LR = 3e-4
START_STEPS = 2_000

EVAL_ROOTS_TARGET = 64
