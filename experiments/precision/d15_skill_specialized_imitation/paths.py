"""D15 paths. Does not touch D0-D14 or sealed P64."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/d15_skill_specialized_imitation"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

RHO = 0.45
CTX = 160
SEEDS = (20, 21, 22)
DT = 0.02

SKILL_NAMES = ("CORRECT_DTHETA", "CORRECT_DZ_INWARD", "FINAL_DOWN_AND_SETTLE")
SKILL_TO_ID = {s: i for i, s in enumerate(SKILL_NAMES)}

