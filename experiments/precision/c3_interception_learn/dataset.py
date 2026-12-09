"""Part D — Outcome dataset from candidate executions (donor/root grouped)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.c3_interception_learn.model import OUTCOMES
from experiments.precision.c3_interception_learn.paths import C3_DATA


def load_feasibility_packs() -> list[dict]:
    packs = []
    for p in sorted(C3_DATA.glob("feas_*.pkl")):
        packs.append(pickle.loads(p.read_bytes()))
    return packs


def packs_to_arrays(packs: list[dict]) -> dict[str, Any]:
    xs, ys, roots, tags = [], [], [], []
    for pack in packs:
        for r in pack["rows"]:
            if r.get("features_obs") is None:
                continue
            xs.append(np.asarray(r["features_obs"], np.float32))
            ys.append([float(r[k]) for k in OUTCOMES])
            roots.append(pack["ic_id"])
            tags.append(r.get("cand_tag"))
    X = np.stack(xs) if xs else np.zeros((0, 1), np.float32)
    Y = np.asarray(ys, np.float32) if ys else np.zeros((0, 4), np.float32)
    return {"X": X, "Y": Y, "roots": roots, "tags": tags, "n": len(xs)}


def split_by_root(packs: list[dict], *, seed: int = 42, frac_dev: float = 0.2, frac_eval: float = 0.25):
    """Group by physical root before candidates — no sibling leakage."""
    rng = np.random.default_rng(seed)
    ics = sorted({p["ic_id"] for p in packs})
    rng.shuffle(ics)
    n = len(ics)
    n_eval = max(1, int(round(n * frac_eval)))
    n_dev = max(1, int(round(n * frac_dev)))
    eval_ics = set(ics[:n_eval])
    dev_ics = set(ics[n_eval:n_eval + n_dev])
    train_ics = set(ics[n_eval + n_dev:])
    if not train_ics:  # tiny n
        train_ics = set(ics[n_eval:]) - dev_ics
    def filt(s):
        return [p for p in packs if p["ic_id"] in s]
    return {
        "train": filt(train_ics),
        "dev": filt(dev_ics),
        "eval": filt(eval_ics),
        "train_ics": sorted(train_ics),
        "dev_ics": sorted(dev_ics),
        "eval_ics": sorted(eval_ics),
    }


def expand_dataset(sim, train_roots: list[dict], *, budget: int, n_cands: int, seed: int = 0) -> list[dict]:
    """Collect more candidate executions prioritizing distinct roots."""
    from experiments.precision.c3_interception_learn.feasibility import run_root

    packs = []
    used = 0
    for i, root in enumerate(train_roots):
        if used >= budget:
            break
        pack = run_root(sim, root, n_cands=n_cands, seed=seed + i)
        packs.append(pack)
        used += pack["n_cands"]
        (C3_DATA / f"data_{root['ic_id']}.pkl").write_bytes(pickle.dumps(pack))
        print(f"dataset {i+1} {root['ic_id']} used={used}/{budget}", flush=True)
    return packs
