"""D23 paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D23_OUT = ROOT / "results" / "experiments" / "d23_production_aligned"
D23_CKPT = D23_OUT / "checkpoints"
D23_TMP = D23_OUT / "_tmp"
D22_OUT = ROOT / "results" / "experiments" / "d22_live_composition"
