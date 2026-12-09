"""Corrected frozen-policy eval. Exposed donors only. Snap D and Snap A stay separate."""

from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.evaluate import _agg, run_p, run_r0
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r4_clean_r0.curriculum import load_collision_dev
from experiments.recatch.r4_clean_r0.paths import R0_CKPT, R1_CKPT, R3_CURR, R4_OUT


def _agent(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(path), load_optim=False, load_replay=False)
    return agent


def _strict_exposed(n: int) -> list[dict]:
    """R3 test donors are already exposed. Do not call them fresh."""
    rows = pickle.loads((R3_CURR / "test.pkl").read_bytes())
    out = []
    for e in rows[:n]:
        out.append({
            "ic_id": e["ic_id"],
            "donor": e.get("donor", e["ic_id"]),
            "snap": e["snap"],
            "ref": e.get("ref"),
            "force_detached": True,
            "snap_kind": e.get("snap_kind", "D"),
            "panel_role": "exposed_r3_test_snap_D",
        })
    return out


def _counts(agg: dict) -> dict:
    keys = (
        "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s",
        "retention_no_detach", "survival_given_recatch",
    )
    return {k: agg.get(k) for k in keys}


def main(*, n_strict: int = 16, n_collision: int = 16) -> dict:
    R4_OUT.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    strict = _strict_exposed(n_strict)
    coll = []
    for e in load_collision_dev():
        if e.get("synthetic"):
            continue
        coll.append(dict(e, panel_role="collision_snap_A"))
        if len(coll) >= n_collision:
            break
    ckpts = {
        "R0_seed20": R0_CKPT,
        "R0_seed21": R1_CKPT / "r0_replica_seed21_best.pt",
        "R0_seed22": R1_CKPT / "r0_replica_seed22_best.pt",
    }
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    report = {
        "note": (
            "Strict panel is the already-exposed R3 test set after snaps were repaired to D. "
            "Not a fresh locked test. Collision panel is impact-start."
        ),
        "panels": {},
    }
    for name, entries in (("strict_snap_D", strict), ("collision_snap_A", coll)):
        panel = {"n": len(entries), "role": entries[0]["panel_role"] if entries else None, "policies": {}}
        if not entries:
            report["panels"][name] = panel
            continue
        print(json.dumps({"panel": name, "n": len(entries), "policy": "P"}), flush=True)
        panel["policies"]["P"] = _counts(_agg(run_p(sim, entries)))
        for label, path in ckpts.items():
            if not path.is_file():
                panel["policies"][label] = {"n": 0, "missing": str(path)}
                continue
            print(json.dumps({"panel": name, "policy": label}), flush=True)
            agent = _agent(path, device)
            panel["policies"][label] = _counts(_agg(run_r0(env, agent, entries)))
        report["panels"][name] = panel
        print(json.dumps({name: panel["policies"]}, default=str), flush=True)
    (R4_OUT / "frozen_eval.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"wrote": "frozen_eval.json"}), flush=True)
    return report


if __name__ == "__main__":
    n_s, n_c = 16, 16
    for a in sys.argv[1:]:
        if a.startswith("--n-strict="):
            n_s = int(a.split("=")[1])
        elif a.startswith("--n-collision="):
            n_c = int(a.split("=")[1])
    main(n_strict=n_s, n_collision=n_c)
