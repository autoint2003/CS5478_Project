"""R6 paths and frozen constants. Does not overwrite R0–R5 or sealed P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R6_OUT = ROOT / "results" / "experiments" / "r6_intercept"
R6_CURR = R6_OUT / "curriculum"
R6_CKPT = R6_OUT / "checkpoints"
R6_RAW = R6_OUT / "raw"

R0_CKPT = ROOT / "results" / "experiments" / "r0_direct_rl" / "checkpoints" / "r0_seed20_best.pt"
P_CKPT = None  # resolved in evaluate via C0/C2 frozen P if present

# Control
DT_PHYS = 0.002
N_SUB = 5  # 100 Hz
DT_POL = DT_PHYS * N_SUB
CONTROL_HZ = 100

# Capture gate (learned episode ends here; not 0.5s stable)
CAPTURE_CONFIRM_S = 0.04  # 4 policy steps @ 100 Hz
CAPTURE_LAT_MAX = 0.035
CAPTURE_AX_MAX = 0.055
CAPTURE_VREL_SOFT = 1.25  # soft quality signal, not a hard gate

# Strict detach
DETACH_CONFIRM_S = 0.020
MIN_OBJ_Z = 0.08
MIN_POST_LOSS_FLIGHT_S = 0.08

# Training schedule
SEED = 20
SMOKE_STEPS = 5_000
PROBE_STEPS = 40_000
MAIN_STEPS = 100_000
EXT_STEPS = 300_000
EVAL_STEPS = (0, 5_000, 10_000, 20_000, 40_000, 70_000, 100_000)

GAMMA_50 = 0.99
GAMMA = float(GAMMA_50 ** (DT_POL / 0.02))
BATCH = 256
BUFFER_SIZE = 500_000
START_STEPS = 2_000
LR = 3e-4

N_DONORS_TARGET = 256
N_DEV = 64
N_TEST_FRESH = 64
STOCH_NOTE = "R6 trains interception only; analytic stab is frozen"
