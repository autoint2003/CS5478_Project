"""Isolated D8 paths. Does not overwrite D0–D7 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d8_state_consistent_dagger"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D4_OUT = ROOT / "results/experiments/d4_d_only_transition_sampling"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
WINDOW = 160
DT = 0.02
SEEDS = (20, 21, 22)

# Action equality tolerance for pure-Oracle equivalence
ACTION_ATOL = 1e-5
ACTION_RTOL = 1e-4
