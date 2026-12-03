"""Isolated D3 paths. Does not overwrite D0/D1/D2 or P47T/P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d3_d_only_m111_sft"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"

MANIFEST_035 = D2_OUT / "SFT_MANIFEST_rho_0.35.json"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"
CORPUS = D2_OUT / "CORPUS_CANDIDATES.json"
EVAL_PROTOCOL = D2_OUT / "PART5_EVAL_PROTOCOL.json"
SFT_SPEC = D2_OUT / "PART6_SFT_EXPERIMENT_SPEC.json"

M111_META = ROOT / (
    "results/diagnostics/skill_aware_action_vocab_design/artifacts/"
    "SELECTED_skill_aware_hybrid_meta.json"
)

SEEDS = (20, 21, 22)
RHO_A = 0.35
RHO_B = 0.45
WINDOW = 160
DT = 0.02
MAX_STEPS = 4000  # matches PrecisionConfig.global_action_budget

P64_HELDOUT_D = frozenset(
    {
        "p34_ball_train_v2_0031_DTHETA_dx0_dy0_dz0_th8",
        "p33_k48r_train_00152_COMBINED_dx4_dz12",
        "p34_inward_extra_250091_DTHETA_dx0_dy0_dz0_th12",
        "p33_ball_train_0001_COMBINED_dx4_dz12",
    }
)
