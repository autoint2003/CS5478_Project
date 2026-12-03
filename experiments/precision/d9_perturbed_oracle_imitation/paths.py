"""Isolated D9 paths. Does not overwrite D0–D8 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d9_perturbed_oracle_imitation"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D4_OUT = ROOT / "results/experiments/d4_d_only_transition_sampling"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
WINDOW = 160
DT = 0.02  # one legal step
SEEDS = (20, 21, 22)

ACTION_ATOL = 1e-5
ACTION_RTOL = 1e-4

# Object mass ~0.08 kg → weight ~0.78 N; pilot forces relative to this
OBJECT_WEIGHT_N = 0.08 * 9.81
