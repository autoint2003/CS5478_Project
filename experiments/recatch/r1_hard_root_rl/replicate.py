"""Part B — Independent R0-procedure replication (seeds 21, optionally 22)."""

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
from experiments.recatch.r0_direct_rl.curriculum import load_split, mixture_sample  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import (  # noqa: E402
    BATCH,
    BUFFER_SIZE,
    GAMMA,
    L0_STEPS,
    LR,
    START_STEPS,
    TOTAL_BUDGET,
)
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r0_direct_rl.train import eval_panel, make_eval_env  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import R1_CKPT, R1_OUT, REPLICA_BUDGET  # noqa: E402


def replicate(*, seed: int, budget: int | None = None, device: str | None = None, resume: bool = False) -> dict:
    """Reproduce original R0 training procedure; do NOT init from seed-20."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    budget = budget or min(REPLICA_BUDGET, TOTAL_BUDGET)
    R1_OUT.mkdir(parents=True, exist_ok=True)
    R1_CKPT.mkdir(parents=True, exist_ok=True)

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    eval_env = make_eval_env(env)
    cfg = SACConfig(
        obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, lr=LR,
        batch_size=BATCH, buffer_size=BUFFER_SIZE, start_steps=START_STEPS,
    )
    agent = SACAgent(cfg, device=device)
    agent.rng = np.random.default_rng(seed)
    rng = agent.rng

    l0_dev = load_split("L0", "dev") or load_split("L0", "train")[:8]
    l0_dev_phys = [e for e in l0_dev if not e.get("synthetic")] or l0_dev
    # physical-unselected dev for later reporting (not for seed selection vs fresh64)
    phys_dev = []
    for lv in ("L0", "L1", "L2", "L3"):
        for e in load_split(lv, "dev"):
            if not e.get("synthetic"):
                phys_dev.append(e)

    curve = []
    best_score = -1.0
    best_path = R1_CKPT / f"r0_replica_seed{seed}_best.pt"
    last_path = R1_CKPT / f"r0_replica_seed{seed}_last.pt"
    phase = "L0"
    l0_target_air, l0_target_st = 0.80, 0.60
    l0_ok = False
    t_wall0 = time.time()
    ep = step = 0
    last_info: dict = {}
    obs = None

    if resume and last_path.is_file():
        agent.load(str(last_path), load_optim=True)
        prev = R1_OUT / f"replica_seed{seed}.json"
        if prev.is_file():
            old = json.loads(prev.read_text())
            curve = list(old.get("curve") or [])
            best_score = float(old.get("best_score") or -1.0)
            phase = str(old.get("phase_final") or "L0")
            l0_ok = bool(old.get("l0_progression_ok"))
            if curve:
                step = int(curve[-1]["step"])
                ep = int(curve[-1].get("ep") or 0)
        # Replay was not saved; restart buffer fill without random start_steps gate
        cfg.start_steps = 0
        agent.cfg.start_steps = 0
        print(json.dumps({"resume": True, "from_step": step, "phase": phase}), flush=True)

    print(json.dumps({
        "replica": True, "seed": seed, "device": device, "budget": budget,
        "n_l0_dev": len(l0_dev), "init_from_r0": False, "resume": resume,
    }), flush=True)

    while step < budget:
        if obs is None:
            entry = mixture_sample(rng, phase=phase)
            obs, _ = env.reset(entry)
            ep += 1
        if step < cfg.start_steps:
            a = rng.uniform(-1, 1, size=7).astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, info = env.step(a)
        agent.buf.add(obs, a, r, nobs, float(term))
        if step >= cfg.start_steps:
            for _ in range(cfg.updates_per_step):
                last_info = agent.update() or last_info
        obs = nobs
        step += 1
        if term or trunc:
            obs = None

        if step % 10_000 == 0 or step == budget:
            if step >= max(L0_STEPS, int(0.6 * budget)):
                env.run_survival = True
                env.short_hold_proxy = False
            gate = l0_dev if phase == "L0" and step < L0_STEPS else l0_dev_phys
            ev = eval_panel(env, agent, gate[: min(16, len(gate))], eval_env=eval_env)
            score = (
                (ev.get("survival_12s") or 0)
                + 0.5 * (ev.get("stable_recatch") or 0)
                + 0.25 * (ev.get("airborne_recatch") or 0)
            )
            row = {
                "step": step, "phase": phase, "ep": ep,
                "l0_dev": {k: ev[k] for k in (
                    "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s", "return_mean"
                )},
                "losses": last_info, "score": score,
                "wall_s": time.time() - t_wall0, "buffer_n": agent.buf.n,
            }
            # fixed physical-dev panel (compact)
            if phys_dev and step >= max(L0_STEPS, int(0.5 * budget)):
                pev = eval_panel(env, agent, phys_dev[: min(24, len(phys_dev))], eval_env=eval_env)
                row["phys_dev"] = {k: pev[k] for k in (
                    "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
                )}
            curve.append(row)
            print(json.dumps(row, default=str), flush=True)
            agent.save(R1_CKPT / f"r0_replica_seed{seed}_last.pt", full=True)
            if score >= best_score:
                best_score = score
                agent.save(best_path, full=True)

            air = ev.get("airborne_recatch") or 0
            st = ev.get("stable_recatch") or 0
            if phase == "L0" and step >= min(L0_STEPS, budget // 2):
                if air >= l0_target_air and st >= l0_target_st:
                    l0_ok = True
                    phase = "L1"
                    print(json.dumps({"curriculum": "advance", "to": "L1", "step": step}), flush=True)
                elif step >= L0_STEPS and air < 0.05 and st < 0.02:
                    print(json.dumps({"stop": "L0_near_zero", "air": air, "stable": st}), flush=True)
                    break
            elif phase == "L1" and air >= 0.5 and st >= 0.35:
                phase = "L2"
                print(json.dumps({"curriculum": "advance", "to": "L2", "step": step}), flush=True)
            elif phase == "L2" and st >= 0.25:
                phase = "L3"
                print(json.dumps({"curriculum": "advance", "to": "L3", "step": step}), flush=True)

            # plateau early stop after L0 budget if learning collapsed
            if len(curve) >= 4 and phase == "L0" and step >= L0_STEPS:
                recent = [c["l0_dev"]["airborne_recatch"] for c in curve[-3:]]
                if max(recent) - min(recent) < 0.02 and max(recent) < 0.05:
                    print(json.dumps({"plateau": True, "stop": True, "recent_air": recent}), flush=True)
                    break

    result = {
        "seed": seed,
        "steps": step,
        "phase_final": phase,
        "l0_progression_ok": l0_ok,
        "best_score": best_score,
        "best_ckpt": str(best_path).replace("\\", "/"),
        "curve": curve,
        "wall_s": time.time() - t_wall0,
        "meaningful_learning": bool(l0_ok or best_score > 0.15),
        "init_from_seed20": False,
    }
    out = R1_OUT / f"replica_seed{seed}.json"
    out.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({
        "wrote": out.name, "steps": step, "best_score": best_score,
        "meaningful": result["meaningful_learning"], "phase": phase,
    }), flush=True)
    return result


if __name__ == "__main__":
    seed = 21
    resume = "--resume" in sys.argv
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=")[1])
    replicate(seed=seed, resume=resume)
