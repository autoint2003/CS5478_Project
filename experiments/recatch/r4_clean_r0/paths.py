"""R4 output paths. Does not overwrite R0–R3 results."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R4_OUT = ROOT / "results" / "experiments" / "r4_clean_r0"
R4_CURR = R4_OUT / "curriculum"
R4_CKPT = R4_OUT / "checkpoints"

R0_CKPT = ROOT / "results" / "experiments" / "r0_direct_rl" / "checkpoints" / "r0_seed20_best.pt"
R1_CKPT = ROOT / "results" / "experiments" / "r1_hard_root_rl" / "checkpoints"
R3_CURR = ROOT / "results" / "experiments" / "r3_large_physical" / "curriculum"
