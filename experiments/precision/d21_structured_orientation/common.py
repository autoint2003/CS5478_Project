"""D21 shared paths / helpers (reuses D20 MLP + checkpoint utilities unchanged)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d19_continuous_grip.paths import ROOT, SEEDS
from experiments.precision.d20_structured_feedback.common import FeedbackMLP, n_params  # noqa: F401
from experiments.precision.d21_structured_orientation.shadow import (  # noqa: F401
    D_PHYS,
    D_REF,
    D_STATE,
    PHYS_NAMES,
    REF_NAMES,
    STATE_NAMES,
    VARIANT_PARAMS,
)

D21_CODE = ROOT / "experiments/precision/d21_structured_orientation"
D21_OUT = ROOT / "results/experiments/d21_structured_orientation"
D21_CKPT = D21_OUT / "checkpoints"
D21_TMP = D21_OUT / "_tmp"
D18_CLEAN = ROOT / "results/experiments/d18_slip_dagger/dataset/d18_clean_ctx160.pt"
D16_ROOT = ROOT / "results/experiments/d16_dz_submode_feedback"
D20_OUT = ROOT / "results/experiments/d20_structured_feedback"

SUBMODES = ("to_UP", "return_DOWN")
VARIANTS = ("to_UP_fixed", "to_UP_adaptive", "return_neg_up_axis", "return_support_fixed", "return_adaptive")
STAGE_IDX = {"prelift": 0, "rot": 1, "settle": 2}
FEAT_CLIP = 10.0
# Arm definitions: which input blocks the network sees.
ARMS = {
    "ref": ("phys", "state", "refs"),      # Arm B: explicit latched orientation references
    "noref": ("phys", "state"),            # Arm A: current physical state + persistent state, no latched refs
}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (Path,)):
            return str(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8")


def load_episode_list() -> list[dict[str, Any]]:
    d = torch.load(D18_CLEAN, weights_only=False)
    out = []
    for split in ("train", "val"):
        for e in d["episodes"][split]:
            out.append({"traj_id": e["traj_id"], "donor_id": e["donor_id"], "split": split})
    return out


def design_matrix(rows: dict[str, np.ndarray], arm: str) -> np.ndarray:
    return np.concatenate([rows[k] for k in ARMS[arm]], axis=-1).astype(np.float32)


def input_names(arm: str) -> list[str]:
    nm = {"phys": PHYS_NAMES, "state": STATE_NAMES, "refs": REF_NAMES}
    return [n for k in ARMS[arm] for n in nm[k]]


def save_ckpt(path: Path, model: FeedbackMLP, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "d_in": int(model.net[0].in_features),
                "d_out": int(model.net[-1].out_features), "meta": meta}, path)


def load_ckpt(path: Path) -> tuple[FeedbackMLP, dict[str, Any]]:
    blob = torch.load(path, weights_only=False)
    m = FeedbackMLP(blob["d_in"], blob["d_out"])
    m.load_state_dict(blob["state"])
    m.eval()
    return m, blob["meta"]
