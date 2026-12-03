"""Isolated D2 paths. Does not write into sealed P47T/P64 trees."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
D0_OUT = ROOT / "results/diagnostics/d0_m111_oracle_expressivity"
D1_OUT = ROOT / "results/diagnostics/d1_m111_fidelity_attribution"

M111_META = ROOT / (
    "results/diagnostics/skill_aware_action_vocab_design/artifacts/"
    "SELECTED_skill_aware_hybrid_meta.json"
)
M111_PROTOS = ROOT / (
    "results/diagnostics/skill_aware_action_vocab_design/artifacts/"
    "SELECTED_skill_aware_hybrid_prototypes.npy"
)

P34_P1 = ROOT / "results/diagnostics/p34_precision_data_expansion/generated_ics/p1"
P33_ICS = ROOT / "results/diagnostics/p33_precision_learnability/generated_ics"
P64_STEP4 = ROOT / "results/experiments/p64_ppo_multiround/P64_step4.json"

SEED = 5478
RHO_BASELINE = 0.35
RHO_CANDIDATES = (0.35, 0.45, 0.50)
DT = 0.02
WINDOW = 160

P64_HELDOUT_D = frozenset(
    {
        "p34_ball_train_v2_0031_DTHETA_dx0_dy0_dz0_th8",
        "p33_k48r_train_00152_COMBINED_dx4_dz12",
        "p34_inward_extra_250091_DTHETA_dx0_dy0_dz0_th12",
        "p33_ball_train_0001_COMBINED_dx4_dz12",
    }
)

FAMILIES = ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC")
