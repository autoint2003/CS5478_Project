"""Part B — Expand / partition physical donors (train / dev / locked eval)."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c0_standalone_recatch.panel import load_roots  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r2_conservative_ft.paths import (  # noqa: E402
    DEV_TARGET,
    EVAL_TARGET,
    R1_OUT,
    R2_DONORS,
    R2_OUT,
    TRAIN_EXTRA_TARGET,
)


def _entry_from_root(r: dict, *, role: str) -> dict:
    return {
        "ic_id": r["ic_id"],
        "donor": r["ic_id"],
        "snap": r["snap"],
        "ref": r["ref"],
        "synthetic": False,
        "force_detached": False,
        "source": "physical_collision_root",
        "was_accepted_expert": bool(r.get("was_accepted_expert")),
        "role": role,
    }


def historical_exclude() -> set[str]:
    """All historically exposed donors/ics (train+eval+regression+sealed)."""
    ex = set(SEALED_P64_C_TAGS)
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            for e in load_split(lv, sp):
                ex.add(e["ic_id"])
                ex.add(e.get("donor", e["ic_id"]))
    for e in load_collision():
        ex.add(e["ic_id"])
        ex.add(e.get("donor", e["ic_id"]))
    for name in ("regression_fresh64.json", "eval_panel_locked.json", "phys_dev_panel.json"):
        p = R1_OUT / name
        if p.is_file():
            d = json.loads(p.read_text())
            ex |= set(d.get("ics") or [])
            ex |= set(d.get("donors") or [])
    # R0 eval fresh was seed 9090 — same as regression
    return {x for x in ex if x}


def partition_donors(*, seed: int = 8202) -> dict:
    R2_DONORS.mkdir(parents=True, exist_ok=True)
    R2_OUT.mkdir(parents=True, exist_ok=True)
    hist = historical_exclude()
    all_roots = load_roots(limit=None, seed=5478)
    # Independent unused donors (not in any historical pool)
    unused = [r for r in all_roots if r["ic_id"] not in hist]
    rng = np.random.default_rng(seed)
    rng.shuffle(unused)

    # Spec: do not select eval by Oracle/R0 success — random among unused, prefer non-expert.
    # Shuffle within preference class; do not undo non-expert preference with a full reshuffle.
    non_ex = [r for r in unused if not r.get("was_accepted_expert")]
    ex_only = [r for r in unused if r.get("was_accepted_expert")]
    rng.shuffle(non_ex)
    rng.shuffle(ex_only)
    order = non_ex + ex_only

    locked_eval = [_entry_from_root(r, role="locked_eval") for r in order[:EVAL_TARGET]]
    limitation = None
    if len(locked_eval) < EVAL_TARGET:
        limitation = (
            f"Only {len(locked_eval)} independent unused physical donors remain after excluding "
            f"curriculum, collision, R0/R1 regression/locked/phys-dev panels, and sealed P64 "
            f"(requested {EVAL_TARGET}). Cannot generate new collision trajectories in R2 without "
            f"re-running the scale-50 impact search. Not claiming new held-out generalization at n=64. "
            f"Previously exposed panels remain regression-only."
        )

    used_eval = {e["donor"] for e in locked_eval}

    # Physical development: carve from TRAIN-SIDE physical collision corpus (not unused-only),
    # excluding locked eval + sealed + regression panels. These are holdouts for checkpointing,
    # not claims of new generalization.
    train_side_phys = []
    seen = set(used_eval) | set(SEALED_P64_C_TAGS)
    # Prefer collision roots + non-synth curriculum
    for e in load_collision():
        d = e.get("donor", e["ic_id"])
        if d in seen or e.get("synthetic"):
            continue
        train_side_phys.append(dict(e, donor=d, role="phys_dev_candidate"))
        seen.add(d)
    for lv in ("L0", "L1", "L2", "L3"):
        for e in load_split(lv, "train"):
            d = e.get("donor", e["ic_id"])
            if d in seen or e.get("synthetic"):
                continue
            train_side_phys.append(dict(e, donor=d, role="phys_dev_candidate"))
            seen.add(d)
    # also remaining unused not taken by eval
    for r in order[len(locked_eval):]:
        if r["ic_id"] in seen:
            continue
        train_side_phys.append(_entry_from_root(r, role="phys_dev_candidate"))
        seen.add(r["ic_id"])

    train_side_phys = sorted(train_side_phys, key=lambda e: e.get("donor", e["ic_id"]))
    # Hold out as many physical donors as feasible for checkpoint selection (target 48–64).
    n_dev = min(DEV_TARGET, max(24, (2 * len(train_side_phys)) // 3))
    n_dev = min(n_dev, max(0, len(train_side_phys) - 8))  # keep ≥8 for train physical
    phys_dev = []
    for e in train_side_phys[-n_dev:]:
        ee = dict(e)
        ee["role"] = "phys_dev"
        phys_dev.append(ee)
    dev_donors = {e.get("donor", e["ic_id"]) for e in phys_dev}

    # Training pool: remaining train-side + curriculum synth labeled + collision not in dev/eval
    train_pool = []
    train_seen = set(dev_donors) | used_eval
    for e in load_collision():
        d = e.get("donor", e["ic_id"])
        if d in train_seen or e.get("synthetic"):
            continue
        train_pool.append(dict(e, donor=d, role="train_physical", synthetic=False))
        train_seen.add(d)
    for lv in ("L0", "L1", "L2", "L3"):
        for e in load_split(lv, "train"):
            d = e.get("donor", e["ic_id"])
            if d in train_seen:
                continue
            train_pool.append(dict(e, donor=d, role="train_curriculum", synthetic=bool(e.get("synthetic"))))
            train_seen.add(d)
    # additional unused beyond eval (if any) into train
    n_extra = 0
    for r in order[len(locked_eval):]:
        if r["ic_id"] in train_seen or r["ic_id"] in dev_donors:
            continue
        if n_extra >= TRAIN_EXTRA_TARGET:
            break
        train_pool.append(_entry_from_root(r, role="train_physical_extra"))
        train_seen.add(r["ic_id"])
        n_extra += 1

    # Successful R0 reference panel later filled by rollout; placeholder donors = easy collision
    meta = {
        "n_corpus": len(all_roots),
        "n_historical_exclude": len(hist),
        "n_unused_available": len(unused),
        "n_locked_eval": len(locked_eval),
        "n_phys_dev": len(phys_dev),
        "n_train_pool": len(train_pool),
        "n_train_physical": sum(1 for e in train_pool if not e.get("synthetic")),
        "n_train_synthetic": sum(1 for e in train_pool if e.get("synthetic")),
        "n_extra_new_unused_in_train": n_extra,
        "limitation": limitation,
        "new_generation_attempted": False,
        "new_generation_note": (
            "No additional independent gbi_* collision roots were generated: the scale-50 "
            "impact corpus is exhausted relative to historical exclusions. R2 uses re-partitioned "
            "train-side physical donors for training/dev and the remaining unused donors for locked eval."
        ),
        "sealed_p64": "never_accessed",
        "regression_panels_untouched": True,
        "partition_seed": seed,
    }

    # Persist compact ids + full pickles
    (R2_DONORS / "meta.json").write_text(json.dumps(meta, indent=1))
    (R2_DONORS / "locked_eval.json").write_text(json.dumps({
        "n": len(locked_eval), "ics": [e["ic_id"] for e in locked_eval], "limitation": limitation,
    }, indent=1))
    (R2_DONORS / "phys_dev.json").write_text(json.dumps({
        "n": len(phys_dev), "ics": [e["ic_id"] for e in phys_dev],
        "donors": sorted(dev_donors),
    }, indent=1))
    (R2_DONORS / "train_pool_ids.json").write_text(json.dumps({
        "n": len(train_pool),
        "ics": [e["ic_id"] for e in train_pool],
        "n_synthetic": sum(1 for e in train_pool if e.get("synthetic")),
    }, indent=1))
    (R2_DONORS / "locked_eval.pkl").write_bytes(pickle.dumps(locked_eval))
    (R2_DONORS / "phys_dev.pkl").write_bytes(pickle.dumps(phys_dev))
    (R2_DONORS / "train_pool.pkl").write_bytes(pickle.dumps(train_pool))
    print(json.dumps(meta, indent=1), flush=True)
    return {
        "meta": meta,
        "locked_eval": locked_eval,
        "phys_dev": phys_dev,
        "train_pool": train_pool,
        "dev_donors": dev_donors,
    }


def load_partition() -> dict:
    return {
        "meta": json.loads((R2_DONORS / "meta.json").read_text()),
        "locked_eval": pickle.loads((R2_DONORS / "locked_eval.pkl").read_bytes()),
        "phys_dev": pickle.loads((R2_DONORS / "phys_dev.pkl").read_bytes()),
        "train_pool": pickle.loads((R2_DONORS / "train_pool.pkl").read_bytes()),
        "dev_donors": set(json.loads((R2_DONORS / "phys_dev.json").read_text())["donors"]),
    }


if __name__ == "__main__":
    partition_donors()
