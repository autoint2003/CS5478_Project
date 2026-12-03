"""D24 paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D24_OUT = ROOT / "results" / "experiments" / "d24_adaptive_to_up"
D24_CKPT = D24_OUT / "checkpoints"
D24_TMP = D24_OUT / "_tmp"
D23_OUT = ROOT / "results" / "experiments" / "d23_production_aligned"
