"""C2 paths and frozen constants."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
C2_OUT = ROOT / "results" / "experiments" / "c2_stabilize_sac"
C2_TMP = C2_OUT / "_tmp"
C2_CKPT = C2_OUT / "checkpoints"
C2_BANK = C2_OUT / "state_bank"
C1_BANK = ROOT / "results" / "experiments" / "c1_causal_interception" / "state_bank"
C1_RESULTS = ROOT / "results" / "experiments" / "c1_causal_interception" / "c1_results.json"
C0_RESULTS = ROOT / "results" / "experiments" / "c0_standalone_recatch" / "c0_results.json"

DT = 0.02
DT_PHYS = 0.002
LIFT_TARGET_Z = 0.55
STABLE_HOLD_S = 0.5
STABLE_HOLD_STEPS = int(round(STABLE_HOLD_S / DT))
SURVIVAL_S = 12.0
LIFT_VZ = 0.10
LOST_FLICKER_STEPS = 8
MAX_EPISODE_STEPS = 400  # 8 s @ 50 Hz — stabilize + lift

# Residual authority in normalized AIRBORNE_V3 units (a_exec = clip(a_base + scale * a_RL))
# vx,vy: ±1 → ±1 m/s; vz asymmetric; w: ±1 → W_MAX; grip: ±1 full open/secure span
RESIDUAL_SCALE = np.array([0.55, 0.55, 0.45, 0.50, 0.50, 0.50, 0.35], dtype=np.float32)

SEEDS = (20, 21, 22)
SMOKE_STEPS = 2_000
TRAIN_STEPS = 100_000
EXTEND_STEPS = 300_000

PRIMARY_PHASES = ("first_bilateral", "early_unstable")
ALL_PHASES = ("first_bilateral", "early_unstable", "stable_recatch", "pre_lift")
