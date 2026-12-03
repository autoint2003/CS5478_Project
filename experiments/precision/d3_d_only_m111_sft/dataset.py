"""Load D2 D-only manifests into M111 supervised windows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.precision.d3_d_only_m111_sft.paths import D2_OUT, MANIFEST_035, MANIFEST_045, WINDOW
from training.m111_dataset import build_samples


def load_manifest(rho: float) -> dict[str, Any]:
    path = MANIFEST_035 if abs(rho - 0.35) < 1e-9 else MANIFEST_045
    if abs(rho - 0.45) > 1e-9 and abs(rho - 0.35) > 1e-9:
        raise ValueError(f"unsupported rho {rho}")
    if abs(rho - 0.45) < 1e-9:
        path = MANIFEST_045
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_split_samples(rho: float, split: str, *, scheme: str = "natural") -> list[dict[str, Any]]:
    man = load_manifest(rho)
    return build_samples(
        man,
        split=split,
        scheme=scheme,
        dataset_root=D2_OUT,
        window=WINDOW,
    )


def traj_rows(rho: float, split: str | None = None) -> list[dict[str, Any]]:
    man = load_manifest(rho)
    rows = man["trajectories"]
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return rows
