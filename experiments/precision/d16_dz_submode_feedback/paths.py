"""D16 paths, fixed hyperparameters, and canonical DZ_INWARD submode taxonomy."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D15_OUT = ROOT / "results/experiments/d15_skill_specialized_imitation"
D16_OUT = ROOT / "results/experiments/d16_dz_submode_feedback"
D2_OUT = ROOT / "results/diagnostics/d2_d_only_imitation_setup"
MANIFEST_045 = D2_OUT / "SFT_MANIFEST_rho_0.45.json"

TARGET_SKILL = "CORRECT_DZ_INWARD"
RHO = 0.45
CTX = 160
STRIDE = CTX // 2
SEEDS = (20, 21, 22)
DT = 0.02

# Canonical production control submodes inside CORRECT_DZ_INWARD (A2 taxonomy).
# Logging-only variants (e.g. dzIn_to_UP vs dzIn_to_UP_adaptive_fallback,
# dzIn_slip_exit_hold vs dzIn_post_slip_settle, and the 4 return_DOWN fallbacks)
# are unified by shared control objective, active channels, and controller law.
SUBMODE_NAMES = (
    "S1_prep",
    "to_UP",
    "pre_slip_hold",
    "slip_dualloop",
    "contact_brake_regrip",
    "slip_nudge",
    "exit_hold",
    "return_DOWN",
    "exit_settle",
)
SUBMODE_TO_ID = {s: i for i, s in enumerate(SUBMODE_NAMES)}

SUBPHASE_TO_SUBMODE = {
    "dzIn_prep_down": "S1_prep",
    "dzIn_S1_bias": "S1_prep",
    "dzIn_shallow_s1_tip": "S1_prep",
    "dzIn_to_UP": "to_UP",
    "dzIn_to_UP_adaptive_fallback": "to_UP",
    "dzIn_pre_slip_hold": "pre_slip_hold",
    "dzIn_slip_dualloop": "slip_dualloop",
    "dzIn_slip_brake_regrip": "contact_brake_regrip",
    "dzIn_slip_nudge": "slip_nudge",
    "dzIn_slip_exit_hold": "exit_hold",
    "dzIn_post_slip_settle": "exit_hold",
    "dzIn_return_DOWN_neg_up_axis": "return_DOWN",
    "dzIn_return_DOWN": "return_DOWN",
    "dzIn_return_DOWN_adaptive_fallback": "return_DOWN",
    "dzIn_return_DOWN_restore": "return_DOWN",
    "dzIn_exit_settle": "exit_settle",
}

CRITICAL_SUBMODES = (
    "pre_slip_hold",
    "slip_dualloop",
    "contact_brake_regrip",
    "return_DOWN",
)

SUPPORTED_SUBMODES = (
    "S1_prep",
    "to_UP",
    "pre_slip_hold",
    "slip_dualloop",
    "contact_brake_regrip",
    "exit_hold",
    "return_DOWN",
    "exit_settle",
)
