"""C2.1 paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
C21_OUT = ROOT / "results" / "experiments" / "c21_recovery_handoff"
C21_TMP = C21_OUT / "_tmp"
C21_CKPT = C21_OUT / "checkpoints"
C2_CKPT = ROOT / "results" / "experiments" / "c2_stabilize_sac" / "checkpoints"
C2_BANK = ROOT / "results" / "experiments" / "c2_stabilize_sac" / "state_bank"
SEED22_CKPT = C2_CKPT / "seed22_train_best.pt"

DT = 0.02
STABLE_HOLD_S = 0.5
STABLE_VREL = 0.40
STABLE_WREL = 2.5
LIFT_TARGET_Z = 0.55
LIFT_VZ = 0.10
LOST_FLICKER_STEPS = 8
MAX_STAB_STEPS = 400
SURVIVAL_S = 12.0
