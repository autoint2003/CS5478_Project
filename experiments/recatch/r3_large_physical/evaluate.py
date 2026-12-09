"""Part H — Locked test + regression panels. Open locked panel only after selection."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.evaluate import _agg, fresh_roots, paired, run_p, run_r0  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import GAMMA  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import R1_CKPT  # noqa: E402
from experiments.recatch.r3_large_physical.paths import R0_CKPT, R3_CKPT, R3_CURR, R3_OUT  # noqa: E402


def _agent(path: Path, device: str):
    if not path.is_file():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    ag = SACAgent(SACConfig(obs_dim=int((blob.get("cfg") or {}).get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA), device=device)
    ag.load(str(path), load_optim=False, load_replay=False)
    return ag


def run_eval(*, seed: int = 20) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = pickle.loads((R3_CURR / "test.pkl").read_bytes())
    dev = pickle.loads((R3_CURR / "dev.pkl").read_bytes())
    ex = set()
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            ex |= {e["ic_id"] for e in load_split(lv, sp)}
    ex |= {e["ic_id"] for e in load_collision()}
    reg = fresh_roots(ex, 64)
    coll = [e for e in load_collision() if not e.get("synthetic")][:32]
    panels = {"locked_test": test, "r3_dev": dev, "regression_fresh64": reg, "collision_start": coll}
    ckpts = {
        "R0": R0_CKPT,
        "R0_seed21": R1_CKPT / "r0_replica_seed21_best.pt",
        "R0_seed22": R1_CKPT / "r0_replica_seed22_best.pt",
        "R3": R3_CKPT / f"r3_seed{seed}_best.pt",
    }
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    agents = {k: _agent(v, device) for k, v in ckpts.items()}
    out = {"panels": {}}
    for name, ents in panels.items():
        by = {}
        for e in ents:
            by.setdefault(e["ic_id"], e)
        ents = list(by.values())
        print(json.dumps({"panel": name, "n": len(ents)}), flush=True)
        p_rows = run_p(sim, ents)
        panel = {"n": len(ents), "P": _agg(p_rows)}
        arm_rows = {}
        for an, ag in agents.items():
            if ag is None:
                continue
            rows = run_r0(env, ag, ents)
            arm_rows[an] = rows
            panel[an] = _agg(rows)
            panel[f"paired_P_vs_{an}"] = paired(p_rows, rows, "survival_12s")
        if "R0" in arm_rows:
            for an, rows in arm_rows.items():
                if an == "R0":
                    continue
                panel[f"paired_R0_vs_{an}"] = paired(arm_rows["R0"], rows, "survival_12s")
        out["panels"][name] = panel
    (R3_OUT / "eval_summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"wrote": "eval_summary.json"}), flush=True)
    return out


if __name__ == "__main__":
    run_eval()
