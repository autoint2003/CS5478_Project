"""Isolated D11 paths. Does not overwrite D0–D10 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d11_stateful_oracle_interface"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D4_OUT = ROOT / "results/experiments/d4_d_only_transition_sampling"
D10_OUT = ROOT / "results/experiments/d10_targeted_perturbation"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
ACTION_ATOL = 1e-5
ACTION_RTOL = 1e-4
