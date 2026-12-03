"""Isolated D5 paths. No overwrite of D0–D4 / P47T / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d5_d_only_handoff_ablation"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D3_OUT = ROOT / "results/experiments/d3_d_only_m111_sft"
D4_OUT = ROOT / "results/experiments/d4_d_only_transition_sampling"

MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"
SEEDS = (20, 21, 22)
MODELS = ("A_uniform", "B_transition")
RHO = 0.45
WINDOW = 160
DT = 0.02
MAX_STEPS = 4000
