"""Donor-disjoint R4 curriculum from the original R0 pools.

Physical states that are still grasped are dropped. force_detached is not
used to relabel them. Synthetic open-chase states stay, labeled, and follow
their donor into the same split.
"""

from __future__ import annotations

import json
import pickle

import numpy as np

from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split
from experiments.recatch.r4_clean_r0.contracts import detach_consistent, donor_id
from experiments.recatch.r4_clean_r0.paths import R4_CURR, R4_OUT
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv


def _gather():
    rows = []
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            for e in load_split(lv, sp):
                row = dict(e)
                row["orig_level"] = lv
                row["orig_split"] = sp
                row["donor"] = donor_id(row)
                rows.append(row)
    coll = []
    for e in load_collision():
        row = dict(e)
        row["donor"] = donor_id(row)
        row["orig_level"] = "collision"
        row["synthetic"] = False
        coll.append(row)
    return rows, coll


def _audit_physical(env: DirectRecatchEnv, entries: list[dict]) -> list[dict]:
    kept = []
    for e in entries:
        if e.get("synthetic"):
            kept.append(e)
            continue
        env.reset(e)
        pb = pad_bilateral(env.sim)
        k = sample_kin(env.sim)
        snap = e.get("snap") or {}
        qvel = np.asarray(env.sim.data.qvel, float)
        snap_qvel = np.asarray(snap.get("qvel"), float) if snap.get("qvel") is not None else None
        vel_ok = snap_qvel is None or (
            snap_qvel.shape == qvel.shape and float(np.max(np.abs(snap_qvel - qvel))) < 1e-6
        )
        ok, reason = detach_consistent(
            bilateral=bool(pb["bilateral"]),
            any_pad=bool(pb["any_pad"]),
            obj_z=float(k["obj_z"]),
            v_obj=k["v_obj"],
            force_detached=bool(e.get("force_detached")),
        )
        e = dict(e)
        e["detach_reason"] = reason if vel_ok else "velocity_not_preserved"
        e["detach_ok"] = bool(ok and vel_ok)
        # Never claim detach by flag alone.
        e["force_detached"] = bool(e["detach_ok"])
        if e["detach_ok"]:
            kept.append(e)
    return kept


def build(*, seed: int = 5478) -> dict:
    R4_OUT.mkdir(parents=True, exist_ok=True)
    R4_CURR.mkdir(parents=True, exist_ok=True)
    rows, coll = _gather()
    coll_donors = {e["donor"] for e in coll}
    # Collision-start is a dev panel: those donors leave the train pool.
    train_src = [e for e in rows if e["orig_split"] == "train" and e["donor"] not in coll_donors]
    train_donors = {e["donor"] for e in train_src}
    dev_src = [
        e for e in rows
        if e["orig_split"] == "dev" and e["donor"] not in train_donors and e["donor"] not in coll_donors
    ]
    hold_src = [
        e for e in rows
        if e["orig_split"] == "hold" and e["donor"] not in train_donors and e["donor"] not in coll_donors
    ]
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    train = _audit_physical(env, train_src)
    dev = _audit_physical(env, dev_src)
    hold = _audit_physical(env, hold_src)
    # Collision snaps are impact starts (retention vs recatch), not strict detach.
    for e in coll:
        e["panel"] = "collision_start"
        e["force_detached"] = False

    def by_level(entries, split_name):
        out = {lv: [] for lv in ("L0", "L1", "L2", "L3")}
        for e in entries:
            lv = e.get("orig_level") or e.get("level") or "L0"
            if lv not in out:
                continue
            e = dict(e)
            e["split"] = split_name
            e["level"] = lv
            out[lv].append(e)
        return out

    tr = by_level(train, "train")
    dv = by_level(dev, "dev")
    hd = by_level(hold, "hold")
    for lv in tr:
        (R4_CURR / f"{lv}_train.pkl").write_bytes(pickle.dumps(tr[lv]))
        (R4_CURR / f"{lv}_dev.pkl").write_bytes(pickle.dumps(dv[lv]))
        (R4_CURR / f"{lv}_hold.pkl").write_bytes(pickle.dumps(hd[lv]))
    (R4_CURR / "collision_dev.pkl").write_bytes(pickle.dumps(coll))

    def donors(entries):
        return {e["donor"] for e in entries}

    td, dd, hd_d, cd = donors(train), donors(dev), donors(hold), donors(coll)
    dropped_phys = sum(1 for e in train_src + dev_src + hold_src if not e.get("synthetic")) - sum(
        1 for e in train + dev + hold if not e.get("synthetic")
    )
    meta = {
        "seed": seed,
        "n_train": len(train),
        "n_dev": len(dev),
        "n_hold": len(hold),
        "n_collision": len(coll),
        "n_train_synth": sum(1 for e in train if e.get("synthetic")),
        "n_train_physical": sum(1 for e in train if not e.get("synthetic")),
        "train_donors": sorted(td),
        "dev_donors": sorted(dd),
        "hold_donors": sorted(hd_d),
        "collision_donors": sorted(cd),
        "donor_overlaps": {
            "train_dev": sorted(td & dd),
            "train_hold": sorted(td & hd_d),
            "train_collision": sorted(td & cd),
            "dev_collision": sorted(dd & cd),
        },
        "physical_dropped_inconsistent": int(dropped_phys),
        "levels_reachable": {lv: len(tr[lv]) > 0 for lv in tr},
    }
    (R4_CURR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in (
        "n_train", "n_dev", "n_hold", "n_collision", "n_train_synth", "n_train_physical",
        "physical_dropped_inconsistent", "levels_reachable", "donor_overlaps",
    )}, indent=1), flush=True)
    return meta


def load_level(level: str, split: str) -> list[dict]:
    path = R4_CURR / f"{level}_{split}.pkl"
    if not path.is_file():
        return []
    return pickle.loads(path.read_bytes())


def load_collision_dev() -> list[dict]:
    path = R4_CURR / "collision_dev.pkl"
    if not path.is_file():
        return []
    return pickle.loads(path.read_bytes())


def mixture_sample(rng: np.random.Generator, *, phase: str) -> dict:
    from experiments.recatch.r4_clean_r0.contracts import phase_levels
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
    pool = load_level(lv, "train")
    if not pool:
        pool = load_level("L0", "train")
    return pool[int(rng.integers(0, len(pool)))]
