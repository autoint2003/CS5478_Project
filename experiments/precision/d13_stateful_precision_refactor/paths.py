"""Isolated D13 paths. Does not overwrite D0–D12 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d13_stateful_precision_refactor"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D11_OUT = ROOT / "results/experiments/d11_stateful_oracle_interface"
D12_OUT = ROOT / "results/experiments/d12_full_history_transformer"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

ACTION_ATOL = 1e-5
ACTION_RTOL = 1e-4
DT = 0.02

# Recommended full-episode CL horizon for future work (Part 0)
RECOMMENDED_CL_HORIZON = 5000  # covers max D2 traj ~4594 + margin
ORACLE_ACTION_BUDGET_DEFAULT = 2500
