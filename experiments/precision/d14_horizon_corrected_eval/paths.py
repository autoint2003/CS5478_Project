"""Isolated D14 paths. Does not modify D0–D13 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d14_horizon_corrected_eval"
D12_OUT = ROOT / "results/experiments/d12_full_history_transformer"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D3_OUT = ROOT / "results/experiments/d3_d_only_m111_sft"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
SEEDS = (20, 21, 22)
D12_HORIZON = 800
CORRECTED_HORIZON = 5000
CHECKPOINT_HORIZONS = (800, 1600, 3200, 5000)

CTX_A = 160
CTX_B = 640
CTX_FULL = 4608  # D12 TRAIN_CONFIG / paths.CTX_FULL_CAP

ARMS = (
    ("A_ctx160", CTX_A),
    ("B_ctx640", CTX_B),
    ("C_full", CTX_FULL),
)
