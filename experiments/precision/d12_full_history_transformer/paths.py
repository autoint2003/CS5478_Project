"""Isolated D12 paths. Does not overwrite D0–D11 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d12_full_history_transformer"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
CTX_A = 160
CTX_B = 640
CTX_FULL_CAP = 4608  # covers max observed ~4594 with margin
SEEDS = (20, 21, 22)
EPOCHS = 100  # high cap; MATCHED_UPDATES is the binding budget
MATCHED_UPDATES = 800  # stop each arm near this many optimizer steps
BATCH_A = 8
BATCH_B = 4
BATCH_C = 1
LR = 3e-4
