"""Fast potential probe for fixed R1 continue (no uniform warmup, frozen obs_norm).

Uses short-hold proxy during interact for wall-clock; full 12s survival only on
phys-dev eval panels. Writes probe_B_fixed.json — not a final R1 result.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import mixture_sample  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import BATCH, BUFFER_SIZE, GAMMA, LR  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r0_direct_rl.train import eval_panel, make_eval_env  # noqa: E402
from experiments.recatch.r1_hard_root_rl.continue_train import (  # noqa: E402
    _ckpt,
    phys_dev_donors,
    physical_dev_panel,
    restart_disclosure,
)
from experiments.recatch.r1_hard_root_rl.paths import R1_CKPT, R1_OUT  # noqa: E402


def probe(*, steps: int = 15_000, seed: int = 20, eval_every: int = 5_000) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R1_OUT.mkdir(parents=True, exist_ok=True)
    R1_CKPT.mkdir(parents=True, exist_ok=True)
    ckpt = _ckpt()
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = SACConfig(
        obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)),
        act_dim=7, gamma=GAMMA, lr=LR,
        batch_size=BATCH, buffer_size=BUFFER_SIZE,
        start_steps=0, freeze_obs_norm=True,
    )
    agent = SACAgent(cfg, device=device)
    agent.load(str(ckpt), load_optim=False)
    agent.pi_opt = torch.optim.Adam(agent.actor.parameters(), lr=LR)
    agent.q_opt = torch.optim.Adam(agent.critic.parameters(), lr=LR)
    agent.alpha_opt = torch.optim.Adam([agent.log_alpha], lr=LR)
    agent.buf = type(agent.buf)(cfg.obs_dim, cfg.act_dim, cfg.buffer_size)
    agent.rng = np.random.default_rng(seed)
    rng = agent.rng

    hold = phys_dev_donors()
    phys_dev = physical_dev_panel()
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    eval_env = make_eval_env(env, run_survival=True, short_hold_proxy=False)

    # step-0 frozen baseline (full survival)
    base_env = DirectRecatchEnv(make_ground_sim()[0], run_survival=True, short_hold_proxy=False)
    frozen = SACAgent(cfg, device=device)
    frozen.load(str(ckpt), load_optim=False)
    frozen.freeze_obs_norm = True
    base = eval_panel(base_env, frozen, phys_dev, eval_env=eval_env)

    curve = [{"step": 0, "phys_dev": {k: base.get(k) for k in (
        "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
    )}, "score_primary_surv": float(base.get("survival_12s") or 0), "tag": "frozen"}]
    best = curve[0]["score_primary_surv"]
    t0 = time.time()
    step = ep = 0
    obs = None
    last = {}
    print(json.dumps({
        "probe": "R1_B_fixed", "steps": steps, "device": device,
        "restart": restart_disclosure(), "n_phys_dev": len(phys_dev),
        "step0_surv": best,
    }, default=str), flush=True)

    while step < steps:
        if obs is None:
            entry = mixture_sample(rng, phase="L3")
            if entry.get("donor", entry.get("ic_id")) in hold:
                continue
            obs, _ = env.reset(entry)
            ep += 1
        a = agent.act(obs, deterministic=False, update_norm=False)
        nobs, r, term, trunc, info = env.step(a)
        agent.buf.add(obs, a, r, nobs, float(term))
        if agent.buf.n >= cfg.batch_size:
            for _ in range(cfg.updates_per_step):
                last = agent.update() or last
        obs = nobs
        step += 1
        if term or trunc:
            obs = None
        if step % eval_every == 0 or step == steps:
            # Sync survival flags onto the train env object for eval_panel flag copy.
            env.run_survival = True
            env.short_hold_proxy = False
            ev = eval_panel(env, agent, phys_dev, eval_env=eval_env)
            env.run_survival = False
            env.short_hold_proxy = True
            score = float(ev.get("survival_12s") or 0)
            row = {
                "step": step, "ep": ep,
                "phys_dev": {k: ev.get(k) for k in (
                    "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
                )},
                "score_primary_surv": score,
                "delta_vs_frozen": score - float(curve[0]["score_primary_surv"]),
                "losses": last, "wall_s": time.time() - t0, "buffer_n": agent.buf.n,
            }
            curve.append(row)
            print(json.dumps(row, default=str), flush=True)
            if score > best:
                best = score
                agent.save(R1_CKPT / "r1_B_probe_fixed_best.pt", full=True)

    out = {
        "arm": "B_probe_fixed",
        "steps": step,
        "frozen_surv": curve[0]["score_primary_surv"],
        "best_surv": best,
        "improved": bool(best > curve[0]["score_primary_surv"] + 1e-9),
        "curve": curve,
        "wall_s": time.time() - t0,
        "note": "Interact under short-hold; eval under full 12s. Not a final R1 claim.",
    }
    (R1_OUT / "probe_B_fixed.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({
        "wrote": "probe_B_fixed.json",
        "frozen": out["frozen_surv"], "best": best, "improved": out["improved"],
    }), flush=True)
    return out


if __name__ == "__main__":
    steps = 15_000
    for a in sys.argv[1:]:
        if a.startswith("--steps="):
            steps = int(a.split("=")[1])
    probe(steps=steps)
