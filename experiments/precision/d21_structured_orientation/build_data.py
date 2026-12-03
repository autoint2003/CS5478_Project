"""D21 Part A/D: replay all 45 D15/D16/D18 clean episodes, verify the shadow laws, log pre-action state."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from experiments.precision.d21_structured_orientation.common import (
    D21_TMP,
    STAGE_IDX,
    VARIANTS,
    load_episode_list,
)
from experiments.precision.d21_structured_orientation.replay import replay_episode


def run_shard(k: int, n: int) -> None:
    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics

    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    pm = load_ic_path_map()
    eps = load_episode_list()
    out = []
    t0 = time.time()
    for i, e in enumerate(eps):
        if i % n != k:
            continue
        r = replay_episode(env, defaults, e["traj_id"], pm, collect=True, snap=False)
        rows = r["rows"]
        pack = {
            "ep_idx": i, "traj_id": e["traj_id"], "donor_id": e["donor_id"], "split": e["split"],
            "segs": [{kk: v for kk, v in s.items() if kk not in ("outcome",)} | {"outcome": s["outcome"]}
                     for s in r["segs"]],
            "phys": np.stack([x["phys"] for x in rows]), "state": np.stack([x["state"] for x in rows]),
            "refs": np.stack([x["refs"] for x in rows]), "y": np.stack([x["y"] for x in rows]),
            "a_all": np.stack([x["a_all"] for x in rows]), "a_shadow": np.stack([x["a_shadow"] for x in rows]),
            "t_rel": np.array([x["t_rel"] for x in rows], np.int32),
            "seg_len": np.array([x["seg_len"] for x in rows], np.int32),
            "variant": np.array([VARIANTS.index(x["variant"]) for x in rows], np.int8),
            "submode": np.array([0 if x["submode"] == "to_UP" else 1 for x in rows], np.int8),
            "stage": np.array([STAGE_IDX[x["stage"]] for x in rows], np.int8),
            "ang_err": np.array([x["ang_err"] for x in rows], np.float32),
            "alpha": np.array([x["alpha"] for x in rows], np.float32),
            "t_abs": np.array([x["t"] for x in rows], np.int32),
        }
        out.append(pack)
        print(f"[shard {k}] ep {i} {e['traj_id'][-30:]} rows={len(rows)} max_err={r['max_err']:.4f} "
              f"t={time.time()-t0:.0f}s", flush=True)
    D21_TMP.mkdir(parents=True, exist_ok=True)
    torch.save(out, D21_TMP / f"ds_shard{k}.pt")


def merge() -> None:
    packs = []
    for f in sorted(D21_TMP.glob("ds_shard*.pt")):
        packs += torch.load(f, weights_only=False)
    packs.sort(key=lambda p: p["ep_idx"])
    keys = ["phys", "state", "refs", "y", "a_all", "a_shadow", "t_rel", "seg_len", "variant", "submode", "stage",
            "ang_err", "alpha", "t_abs"]
    data = {k: np.concatenate([p[k] for p in packs]) for k in keys}
    data["ep_idx"] = np.concatenate([np.full(len(p["y"]), p["ep_idx"], np.int32) for p in packs])
    data["split"] = np.concatenate([np.full(len(p["y"]), 0 if p["split"] == "train" else 1, np.int8) for p in packs])
    data["donor"] = np.concatenate([np.full(len(p["y"]), p["donor_id"], dtype=object) for p in packs])
    meta = [{k: p[k] for k in ("ep_idx", "traj_id", "donor_id", "split", "segs")} for p in packs]
    torch.save({"data": data, "episodes": meta}, D21_TMP / "d21_dataset.pt")
    print("merged", {k: v.shape for k, v in data.items()}, "episodes", len(packs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", nargs=2, type=int)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.shard:
        run_shard(*a.shard)
    if a.merge:
        merge()
