"""Isolated D7 paths. Does not overwrite D0–D6 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d7_d_only_learnability"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
WINDOW = 160
DT = 0.02
HORIZONS = (40, 80, 160)
SEED = 47  # fixed diagnostic seed (not for held-out success)

# Overfit / memorize budgets (in-sample only; not selected on val success)
OVERFIT_UPDATES = 8000
OVERFIT_N_WINDOWS = 48
OVERFIT_LR = 3e-4
OVERFIT_BATCH = 8
MEMORIZE_UPDATES = 20000
MEMORIZE_N_TRAJ = 8
MEMORIZE_LR = 3e-4
MEMORIZE_BATCH = 8

# Gate: Part2 must reach these to proceed to Part3
OVERFIT_TOKEN_ACC_GATE = 0.95
OVERFIT_RESID_MSE_GATE = 0.02
