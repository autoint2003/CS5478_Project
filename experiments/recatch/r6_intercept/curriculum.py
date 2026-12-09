"""Detached-only curriculum L0/L1/L2 with donor-level splits and sampling stats."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r6_intercept.contracts import donor_id, phase_levels, strict_detach_ok
from experiments.recatch.r6_intercept.generate import generate_physical
from experiments.recatch.r6_intercept.paths import N_DEV, N_TEST_FRESH, R6_CURR, R6_OUT
from experiments.recatch.r6_intercept.snap import restore_r6_snap
from experiments.recatch.r6_intercept.staged import make_staged_detach
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from evaluation.success_criteria import contact_summary


def _audit_entry(sim, e: dict) -> tuple[bool, str]:
    restore_r6_snap(sim, e["snap"])
    pb = pad_bilateral(sim)
    k = sample_kin(sim)
    return strict_detach_ok(
        bilateral=bool(pb["bilateral"]),
        any_pad=bool(pb["any_pad"]),
        housing=int(contact_summary(sim).get("housing", 0) or 0),
        obj_z=float(k["obj_z"]),
        v_obj=k["v_obj"],
        force_detached=True,
    )


def _difficulty(e: dict) -> float:
    """Higher = harder (for L0/L1 ranking among openable)."""
    # Prefer opening / stored kinematics proxies if present
    o = float(e.get("opening0") or 0.0)
    # Without live kin, use synthetic flag and openable
    hard = 0.0
    hard += 0.0 if e.get("openable") else 2.0
    hard += 0.0 if e.get("synthetic") else 0.5
    hard += max(0.0, 0.02 - o) * 50.0
    return hard


def build_curriculum(*, seed: int = 20, n_phys: int = 256) -> dict:
    R6_CURR.mkdir(parents=True, exist_ok=True)
    gen_path = R6_OUT / "physical_donors.pkl"
    if gen_path.is_file():
        physical = pickle.loads(gen_path.read_bytes())
    else:
        physical = generate_physical(n=n_phys)["donors"]

    # Donor-level split on physical donors only; staged synth inherits donor ids
    donors = sorted({donor_id(e) for e in physical})
    rng = np.random.default_rng(seed)
    rng.shuffle(donors)
    n = len(donors)
    n_test = min(N_TEST_FRESH, max(1, n // 8))
    n_dev = min(N_DEV, max(1, n // 6))
    test_d = set(donors[:n_test])
    dev_d = set(donors[n_test:n_test + n_dev])
    train_d = set(donors[n_test + n_dev:])

    sim, _ = make_ground_sim()

    def filt_phys(rows, split_set):
        out = []
        for e in rows:
            d = donor_id(e)
            if d not in split_set:
                continue
            ok, reason = _audit_entry(sim, e)
            e = dict(e)
            e["detach_ok"] = ok
            e["detach_reason"] = reason
            e["force_detached"] = True
            e["level"] = "L2"
            if ok:
                out.append(e)
        return out

    phys_train = filt_phys(physical, train_d)
    phys_dev = filt_phys(physical, dev_d)
    phys_test = filt_phys(physical, test_d)

    # Staged L0/L1: favorable / harder geometry (explicit synthetic)
    def build_staged(level: str, donor_set: set[str], n_per_donor: int) -> list[dict]:
        out = []
        for d in sorted(donor_set):
            for i in range(n_per_donor):
                row = make_staged_detach(
                    sim, level=level, rng=rng, donor=d, ic_id=f"{d}__staged_{level}_{i}",
                )
                if row is None:
                    continue
                ok, reason = _audit_entry(sim, row)
                row["detach_ok"] = ok
                row["detach_reason"] = reason
                if ok:
                    out.append(row)
        return out

    L0_train = build_staged("L0", train_d, 2)
    L1_train = build_staged("L1", train_d, 2)
    L0_dev = build_staged("L0", dev_d, 1)
    L1_dev = build_staged("L1", dev_d, 1)
    L2_train = phys_train
    L2_dev = phys_dev
    syn_dev = L0_dev + L1_dev

    def dump(name, rows):
        (R6_CURR / name).write_bytes(pickle.dumps(rows))

    dump("L0_train.pkl", L0_train)
    dump("L1_train.pkl", L1_train)
    dump("L2_train.pkl", L2_train)
    dump("L0_dev.pkl", L0_dev)
    dump("L1_dev.pkl", L1_dev)
    dump("L2_dev.pkl", L2_dev)
    dump("phys_dev.pkl", phys_dev)
    dump("phys_test.pkl", phys_test)
    dump("openable_dev.pkl", syn_dev)

    meta = {
        "seed": seed,
        "n_donors": n,
        "n_train_donors": len(train_d),
        "n_dev_donors": len(dev_d),
        "n_test_donors": len(test_d),
        "counts": {
            "L0_train": len(L0_train),
            "L1_train": len(L1_train),
            "L2_train": len(L2_train),
            "L0_dev": len(L0_dev),
            "L1_dev": len(L1_dev),
            "L2_dev": len(L2_dev),
            "phys_dev": len(phys_dev),
            "phys_test": len(phys_test),
            "openable_dev": len(syn_dev),
        },
        "synthetic_in_L0L1_only": True,
        "L2_is_physical_snap_D": True,
        "donor_split_global": True,
        "test_ids": sorted(test_d),
        "dev_ids": sorted(dev_d),
    }
    (R6_CURR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    return meta


def load_split(level: str, split: str) -> list[dict]:
    return pickle.loads((R6_CURR / f"{level}_{split}.pkl").read_bytes())


class SamplingTracker:
    def __init__(self):
        self.ep_level = Counter()
        self.ep_source = Counter()
        self.tr_level = Counter()
        self.tr_source = Counter()

    def add_episode(self, entry: dict, n_transitions: int):
        lv = str(entry.get("level") or "?")
        src = "synthetic" if entry.get("synthetic") else "physical"
        self.ep_level[lv] += 1
        self.ep_source[src] += 1
        self.tr_level[lv] += int(n_transitions)
        self.tr_source[src] += int(n_transitions)

    def summary(self) -> dict:
        def frac(c: Counter):
            tot = sum(c.values()) or 1
            return {k: {"n": int(v), "frac": float(v) / tot} for k, v in sorted(c.items())}
        return {
            "episodes_by_level": frac(self.ep_level),
            "episodes_by_source": frac(self.ep_source),
            "transitions_by_level": frac(self.tr_level),
            "transitions_by_source": frac(self.tr_source),
            "synthetic_episode_frac": float(self.ep_source.get("synthetic", 0)) / max(1, sum(self.ep_source.values())),
            "synthetic_transition_frac": float(self.tr_source.get("synthetic", 0)) / max(1, sum(self.tr_source.values())),
        }


def mixture_sample(phase: str, rng: np.random.Generator, pools: dict[str, list[dict]]) -> dict:
    levels = sorted(phase_levels(phase))
    # Prefer lower levels but keep mass on current phase
    weights = []
    choices = []
    for i, lv in enumerate(levels):
        rows = pools.get(lv) or []
        if not rows:
            continue
        w = 1.0 + 0.5 * i  # slight tilt to hardest unlocked
        choices.append(lv)
        weights.append(w)
    if not choices:
        raise RuntimeError(f"empty pools for phase {phase}")
    w = np.asarray(weights, float)
    w = w / w.sum()
    lv = str(rng.choice(choices, p=w))
    rows = pools[lv]
    return dict(rows[int(rng.integers(0, len(rows)))])


if __name__ == "__main__":
    build_curriculum()
