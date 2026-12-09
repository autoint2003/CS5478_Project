"""C1 paths and frozen constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
C1_OUT = ROOT / "results" / "experiments" / "c1_causal_interception"
C1_TMP = C1_OUT / "_tmp"
C1_BANK = C1_OUT / "state_bank"
C0_RESULTS = ROOT / "results" / "experiments" / "c0_standalone_recatch" / "c0_results.json"

DT_PHYS = 0.002
DT_POL_50 = 0.02
N_SUB_50 = 10
N_SUB_100 = 5
# Exact 200 Hz would need N_SUB=2.5 (not integer). Nearest supported: N_SUB=2 → 250 Hz.
N_SUB_NEAR_200 = 2
DT_POL_100 = DT_PHYS * N_SUB_100
DT_POL_NEAR_200 = DT_PHYS * N_SUB_NEAR_200

STABLE_HOLD_S = 0.5
SURVIVAL_S = 12.0
LIFT_TARGET_Z = 0.55
MAX_CATCH_S = 0.70
CANDIDATE_TIMES_S = (0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.24)
AXIAL_SAMPLES = (-0.028, -0.014, 0.0, 0.014, 0.028)
PRED_HORIZONS_S = (0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20)
CLOSURE_LATENCY_S = 0.06  # measured default; overwritten by timing audit
HAND_V_MAX = 3.8
HAND_A_PROXY = 40.0  # m/s^2 diagnostic reachability proxy
G = 9.81
