"""Isolated D4 paths. Does not overwrite D0–D3, P47T, or P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d4_d_only_transition_sampling"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D3_OUT = ROOT / "results/experiments/d3_d_only_m111_sft"

MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"
CORPUS = D2_OUT / "CORPUS_CANDIDATES.json"
EVAL_PROTOCOL = D2_OUT / "PART5_EVAL_PROTOCOL.json"

SEEDS = (20, 21, 22)
RHO = 0.45
WINDOW = 160
DT = 0.02
MAX_STEPS = 4000
TRANSITION_RADIUS = 5  # steps before/after FSM phase change
# Transition windows sampled with this relative weight vs steady (train-only).
TRANSITION_SAMPLE_WEIGHT = 4.0
STEADY_SAMPLE_WEIGHT = 1.0
