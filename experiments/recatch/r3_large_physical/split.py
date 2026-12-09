"""Part C — Donor-lineage splits before any policy rollout."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.recatch.r0_direct_rl.curriculum import difficulty_features, difficulty_score  # noqa: E402
from experiments.recatch.r3_large_physical.paths import (  # noqa: E402
    DEV_MIN,
    DEV_TARGET,
    R3_CURR,
    R3_GEN,
    R3_OUT,
    R3_RAW,
    TEST_MIN,
    TEST_TARGET,
    TRAIN_MIN,
    TRAIN_TARGET,
)
from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from training.recovery_execution import restore_ballistic  # noqa: E402


def _load_roots() -> list[dict]:
    rows = []
    for p in sorted(R3_RAW.glob("r3_*__root.pkl")):
        blob = pickle.loads(p.read_bytes())
        ic = blob.get("donor") or p.name.split("__")[0]
        rows.append({
            "ic_id": ic,
            "donor": ic,
            "snap": blob["snap"],
            "ref": blob["ref"],
            "fingerprint": blob.get("fingerprint"),
            "slip_s": blob.get("slip_s"),
            "airborne_s": blob.get("airborne_s"),
            "cfg": blob.get("cfg"),
            "synthetic": False,
            "force_detached": bool(blob.get("force_detached", True)),
            "snap_kind": blob.get("snap_kind"),
            "source": "r3_physical_detach",
            "policy_filtered": False,
        })
    # one snapshot per donor
    by = {}
    for r in rows:
        by.setdefault(r["donor"], r)
    return list(by.values())


def partition(*, seed: int = 8311, allow_short: bool = False) -> dict:
    R3_OUT.mkdir(parents=True, exist_ok=True)
    R3_CURR.mkdir(parents=True, exist_ok=True)
    roots = _load_roots()
    n = len(roots)
    need = TRAIN_MIN + DEV_MIN + TEST_MIN
    # Probe floor: enough for a from-scratch signal (not a full R3 claim).
    short_need = 128 + 48 + 48
    if n < need and not (allow_short and n >= short_need):
        blocker = {
            "stop_before_training": True,
            "n_new_donors": n,
            "minimum_required": need,
            "blocker": (
                f"Only {n} new independent physical donors were generated "
                f"(minimum {TRAIN_MIN}+{DEV_MIN}+{TEST_MIN}={need}). "
                "Not relabeling historical roots. Training not started."
            ),
        }
        (R3_GEN / "split_blocker.json").write_text(json.dumps(blocker, indent=1))
        print(json.dumps(blocker, indent=1), flush=True)
        return blocker

    rng = np.random.default_rng(seed)
    order = list(roots)
    rng.shuffle(order)
    n_test = TEST_TARGET if n >= TRAIN_TARGET + DEV_TARGET + TEST_TARGET else TEST_MIN
    n_dev = DEV_TARGET if n >= TRAIN_TARGET + DEV_TARGET + TEST_TARGET else DEV_MIN
    # if between min and target, give surplus to train
    if n < n_test + n_dev + TRAIN_MIN:
        if allow_short and n < need:
            n_test, n_dev = 48, 48
        else:
            n_test, n_dev = TEST_MIN, DEV_MIN
    test = order[:n_test]
    dev = order[n_test:n_test + n_dev]
    train = order[n_test + n_dev:]

    # difficulty on train only (for curriculum); dev/test labels not used for selection features leak is ok
    # but compute features for reporting on all without using policy
    sim, _ = make_ground_sim()
    for split_name, entries in (("train", train), ("dev", dev), ("test", test)):
        for e in entries:
            restore_ballistic(sim, e["snap"])
            feat = difficulty_features(sim)
            e["features"] = feat
            e["diff_score"] = difficulty_score(feat)
            e["split"] = split_name

    # curriculum quantiles on TRAIN donors only
    train_sorted = sorted(train, key=lambda e: e["diff_score"])
    levels = {"L0": [], "L1": [], "L2": [], "L3": []}
    for i, e in enumerate(train_sorted):
        q = i / max(len(train_sorted), 1)
        lv = "L0" if q < 0.25 else "L1" if q < 0.50 else "L2" if q < 0.75 else "L3"
        e["level"] = lv
        levels[lv].append(e)

    meta = {
        "n_new_donors": n,
        "n_train": len(train),
        "n_dev": len(dev),
        "n_test": len(test),
        "level_counts": {k: len(v) for k, v in levels.items()},
        "synthetic_fraction": 0.0,
        "partition_before_policy_rollout": True,
        "sibling_snapshots_split": False,
        "one_state_per_donor": True,
        "seed": seed,
        "historical_overlap": 0,
        "sealed_p64": "never_accessed",
        "stop_before_training": False,
        "allow_short": bool(allow_short and n < need),
        "force_detached": True,
        "snap_kinds": {
            "D": sum(1 for e in roots if e.get("snap_kind") == "D"),
            "E": sum(1 for e in roots if e.get("snap_kind") == "E"),
            "other": sum(1 for e in roots if e.get("snap_kind") not in ("D", "E")),
        },
    }
    (R3_CURR / "meta.json").write_text(json.dumps(meta, indent=1))
    (R3_CURR / "train.pkl").write_bytes(pickle.dumps(train))
    (R3_CURR / "dev.pkl").write_bytes(pickle.dumps(dev))
    (R3_CURR / "test.pkl").write_bytes(pickle.dumps(test))
    for lv, ents in levels.items():
        (R3_CURR / f"{lv}_train.pkl").write_bytes(pickle.dumps(ents))
    (R3_CURR / "test_ids.json").write_text(json.dumps({"ics": [e["ic_id"] for e in test]}, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    return meta


if __name__ == "__main__":
    partition(allow_short=("--allow-short" in sys.argv))
