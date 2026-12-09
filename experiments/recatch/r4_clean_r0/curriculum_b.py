"""R4-B curriculum: R4-A synthetic + R3 256-donor physical train pool.

Matched sampling rules and phase gates. Distribution differences are recorded.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from experiments.recatch.r4_clean_r0.contracts import donor_id, phase_levels
from experiments.recatch.r4_clean_r0.curriculum import load_collision_dev, load_level
from experiments.recatch.r4_clean_r0.paths import R3_CURR, R4_CURR, R4_OUT

R4B_CURR = R4_OUT / "curriculum_b"


def build() -> dict:
    R4B_CURR.mkdir(parents=True, exist_ok=True)
    # Keep R4-A synthetic trains; replace/add physical from R3 train.
    r3_train = pickle.loads((R3_CURR / "train.pkl").read_bytes())
    r3_dev = pickle.loads((R3_CURR / "dev.pkl").read_bytes())
    # difficulty levels already in r3 L*_train
    levels = {lv: pickle.loads((R3_CURR / f"{lv}_train.pkl").read_bytes()) for lv in ("L0", "L1", "L2", "L3")}
    # attach synthetic from R4-A train by level
    for lv in ("L0", "L1", "L2", "L3"):
        synth = [dict(e, source="r4a_synth") for e in load_level(lv, "train") if e.get("synthetic")]
        phys = []
        for e in levels[lv]:
            ee = dict(e)
            ee["donor"] = donor_id(ee)
            ee["synthetic"] = False
            ee["force_detached"] = True
            ee["level"] = lv
            ee["source"] = "r3_physical_detach"
            phys.append(ee)
        merged = phys + synth
        (R4B_CURR / f"{lv}_train.pkl").write_bytes(pickle.dumps(merged))
        # Dev: R3 physical dev only (donor-disjoint from R3 train). Keep R4-A synth L0 for monitoring.
        if lv == "L0":
            synth_dev = [dict(e) for e in load_level("L0", "dev") if e.get("synthetic")]
        else:
            synth_dev = []
        (R4B_CURR / f"{lv}_dev.pkl").write_bytes(pickle.dumps(synth_dev))
    # Physical dev / collision from R3 + R4-A collision (exclude R3 train donors)
    train_donors = {donor_id(e) for lv in levels for e in levels[lv]}
    phys_dev = []
    for e in r3_dev:
        ee = dict(e)
        ee["donor"] = donor_id(ee)
        ee["force_detached"] = True
        ee["synthetic"] = False
        phys_dev.append(ee)
    (R4B_CURR / "phys_dev.pkl").write_bytes(pickle.dumps(phys_dev))
    coll = [e for e in load_collision_dev() if donor_id(e) not in train_donors]
    (R4B_CURR / "collision_dev.pkl").write_bytes(pickle.dumps(coll))
    meta = {
        "n_r3_train_physical": len(r3_train),
        "n_phys_dev": len(phys_dev),
        "n_collision_dev": len(coll),
        "level_train": {
            lv: {
                "n": len(pickle.loads((R4B_CURR / f"{lv}_train.pkl").read_bytes())),
                "n_synth": sum(1 for e in pickle.loads((R4B_CURR / f"{lv}_train.pkl").read_bytes()) if e.get("synthetic")),
                "n_phys": sum(1 for e in pickle.loads((R4B_CURR / f"{lv}_train.pkl").read_bytes()) if not e.get("synthetic")),
            }
            for lv in ("L0", "L1", "L2", "L3")
        },
        "unavoidable_distribution_differences": [
            "R4-B physical states are new R3 Snap-D donors, not the original R0 free-flight/synthetic parents",
            "R4-A had almost no strict physical train states after donor-safe filtering",
            "R4-B physical density is much higher; synthetic fraction falls under the same mixture weights",
        ],
        "matched": [
            "seed", "SAC architecture", "reward", "budget", "phase gates", "mixture weights", "selection protocol"
        ],
    }
    (R4B_CURR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    return meta


def load_level_b(level: str, split: str) -> list[dict]:
    path = R4B_CURR / f"{level}_{split}.pkl"
    if not path.is_file():
        return []
    return pickle.loads(path.read_bytes())


def load_phys_dev_b() -> list[dict]:
    return pickle.loads((R4B_CURR / "phys_dev.pkl").read_bytes())


def load_collision_dev_b() -> list[dict]:
    path = R4B_CURR / "collision_dev.pkl"
    if not path.is_file():
        return []
    return pickle.loads(path.read_bytes())


def mixture_sample_b(rng: np.random.Generator, *, phase: str) -> dict:
    weights = {
        "L0": {"L0": 1.0},
        "L1": {"L0": 0.4, "L1": 0.6},
        "L2": {"L0": 0.25, "L1": 0.35, "L2": 0.40},
        "L3": {"L0": 0.2, "L1": 0.25, "L2": 0.25, "L3": 0.30},
    }[phase if phase in ("L0", "L1", "L2", "L3") else "L3"]
    allowed = phase_levels(phase)
    levels = [k for k, w in weights.items() if w > 0 and k in allowed]
    w = np.array([weights[k] for k in levels], float)
    w = w / w.sum()
    lv = levels[int(rng.choice(len(levels), p=w))]
    pool = load_level_b(lv, "train")
    return pool[int(rng.integers(0, len(pool)))]


if __name__ == "__main__":
    build()
