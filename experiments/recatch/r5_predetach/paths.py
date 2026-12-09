"""R5 output paths. Does not overwrite R0–R4 or sealed P64."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R5_OUT = ROOT / "results" / "experiments" / "r5_predetach"
R0_CKPT = ROOT / "results" / "experiments" / "r0_direct_rl" / "checkpoints" / "r0_seed20_best.pt"
R0_21 = ROOT / "results" / "experiments" / "r1_hard_root_rl" / "checkpoints" / "r0_replica_seed21_best.pt"
R0_22 = ROOT / "results" / "experiments" / "r1_hard_root_rl" / "checkpoints" / "r0_replica_seed22_best.pt"

N_DONORS = 64
STOCH_ROLLS = 16
STOCH_SUBSET = 16
