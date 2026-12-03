"""Isolated D10 paths. Does not overwrite D0–D9 / P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d10_targeted_perturbation"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D3_OUT = ROOT / "results/experiments/d3_d_only_m111_sft"
D4_OUT = ROOT / "results/experiments/d4_d_only_transition_sampling"
D9_OUT = ROOT / "results/experiments/d9_perturbed_oracle_imitation"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
WINDOW = 160
DT = 0.02
OBJECT_WEIGHT_N = 0.08 * 9.81
ACTION_ATOL = 1e-5
ACTION_RTOL = 1e-4

# Learner panel (train donors only)
N_ICS_PER_FAMILY = 2
LEARNER_MAX_STEPS = 600
SUPPRESS_MAX_STEPS = 600

# Checkpoints for multi-model deviation characterization
LEARNER_CKPTS = (
    ("d4_A_s20", D4_OUT / "checkpoints/seed_20/A_uniform/checkpoint_best.pt"),
    ("d3_B_s21", D3_OUT / "checkpoints/seed_21/B_rho0.45/checkpoint_best.pt"),
)
