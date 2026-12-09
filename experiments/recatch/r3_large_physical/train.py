"""Part E — From-scratch SAC on expanded physical curriculum. Not initialized from R0."""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import BATCH, BUFFER_SIZE, GAMMA, LR, START_STEPS  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r0_direct_rl.train import eval_panel, make_eval_env  # noqa: E402
from experiments.recatch.r3_large_physical.paths import BUDGET, BUDGET_EXTEND, R3_CKPT, R3_CURR, R3_OUT  # noqa: E402


def _load(name: str):
    return pickle.loads((R3_CURR / name).read_bytes())


def sample_entry(rng, phase: str, levels: dict) -> dict:
    # Retain earlier levels only; do not pull harder donors before the gate advances.
    if phase == "L0":
        pool = levels["L0"] or levels["L1"]
    elif phase == "L1":
        pool = (levels["L1"] * 2 + levels["L0"]) or levels["L0"]
    elif phase == "L2":
        pool = (levels["L2"] * 2 + levels["L1"] + levels["L0"]) or levels["L1"]
    else:
        pool = (levels["L3"] * 3 + levels["L2"] + levels["L1"] + levels["L0"]) or levels["L3"]
    return pool[int(rng.integers(0, len(pool)))]


def _gate_score(ev: dict, *, survival_on: bool) -> float:
    """Before survival is enabled, rank by stable/airborne so best.pt is not last-zero."""
    if survival_on:
        return float(ev.get("survival_12s") or 0)
    return (
        0.5 * float(ev.get("stable_recatch") or 0)
        + 0.25 * float(ev.get("airborne_recatch") or 0)
        + 0.1 * float(ev.get("lift_success") or 0)
    )


def train(*, seed: int = 20, budget: int = BUDGET) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R3_OUT.mkdir(parents=True, exist_ok=True)
    R3_CKPT.mkdir(parents=True, exist_ok=True)
    levels = {lv: _load(f"{lv}_train.pkl") for lv in ("L0", "L1", "L2", "L3")}
    dev = _load("dev.pkl")
    cfg = SACConfig(
        obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, lr=LR,
        batch_size=BATCH, buffer_size=BUFFER_SIZE, start_steps=START_STEPS,
    )
    agent = SACAgent(cfg, device=device)  # random init
    agent.rng = np.random.default_rng(seed)
    rng = agent.rng
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    eval_env = make_eval_env(env)

    curve = []
    best = -1.0
    best_path = R3_CKPT / f"r3_seed{seed}_best.pt"
    phase = "L0"
    step = ep = 0
    obs = None
    last = {}
    t0 = time.time()
    max_steps = budget
    print(json.dumps({
        "seed": seed, "init": "random", "from_r0": False, "budget": budget,
        "n_train": sum(len(v) for v in levels.values()), "n_dev": len(dev),
        "synthetic_fraction": 0.0, "device": device,
        "eval_env": "separate", "force_detached_curriculum": True,
    }), flush=True)

    while step < max_steps:
        if obs is None:
            entry = sample_entry(rng, phase, levels)
            obs, _ = env.reset(entry)
            ep += 1
        if step < cfg.start_steps:
            a = rng.uniform(-1, 1, size=7).astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, info = env.step(a)
        agent.buf.add(obs, a, r, nobs, float(term))
        agent.env_steps += 1
        if step >= cfg.start_steps:
            for _ in range(cfg.updates_per_step):
                last = agent.update() or last
        obs = nobs
        step += 1
        if term or trunc:
            obs = None

        if step % 10_000 == 0 or step == max_steps:
            survival_on = step >= int(0.5 * budget)
            if survival_on:
                env.run_survival = True
                env.short_hold_proxy = False
            ev = eval_panel(env, agent, dev[: min(32, len(dev))], eval_env=eval_env)
            score = _gate_score(ev, survival_on=survival_on)
            row = {
                "step": step, "phase": phase, "ep": ep,
                "phys_dev": {k: ev.get(k) for k in (
                    "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
                )},
                "score_primary_surv": float(ev.get("survival_12s") or 0),
                "score_gate": score,
                "survival_on": survival_on,
                "losses": last,
                "wall_s": time.time() - t0,
                "buffer_n": agent.buf.n,
            }
            curve.append(row)
            print(json.dumps(row, default=str), flush=True)
            agent.save(R3_CKPT / f"r3_seed{seed}_last.pt", full=True, include_replay=True)
            # Strict > avoids last-all-zero overwrite before survival turns on.
            if score > best:
                best = score
                agent.save(best_path, full=True, include_replay=True)
            air = ev.get("airborne_recatch") or 0
            st = ev.get("stable_recatch") or 0
            if phase == "L0" and step >= 80_000 and air >= 0.5 and st >= 0.3:
                phase = "L1"
                print(json.dumps({"advance": "L1", "step": step}), flush=True)
            elif phase == "L1" and air >= 0.45 and st >= 0.3:
                phase = "L2"
                print(json.dumps({"advance": "L2", "step": step}), flush=True)
            elif phase == "L2" and st >= 0.25:
                phase = "L3"
                print(json.dumps({"advance": "L3", "step": step}), flush=True)
            if step >= budget and step < BUDGET_EXTEND and phase == "L3":
                recent = [c["score_primary_surv"] for c in curve[-3:]]
                if recent and recent[-1] + 1e-9 >= max(recent) - 0.02 and recent[-1] > 0.05:
                    max_steps = min(BUDGET_EXTEND, max_steps + 50_000)
                else:
                    break

    result = {
        "seed": seed,
        "init_from_r0": False,
        "steps": step,
        "phase_final": phase,
        "best_score": best,
        "best_ckpt": str(best_path).replace("\\", "/"),
        "curve": curve,
        "wall_s": time.time() - t0,
        "synthetic_fraction": 0.0,
        "matched_original_corpus_arm": False,
        "matched_arm_note": (
            "Only expanded-corpus arm B was trained. No matched from-scratch "
            "original-corpus arm A. Do not claim a clean data-scale ablation."
        ),
        "fixes": [
            "separate_eval_env",
            "term_only_bootstrap",
            "phase_no_premature_harder",
            "gate_score_before_survival",
        ],
    }
    (R3_OUT / f"train_seed{seed}.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({"wrote": f"train_seed{seed}.json", "steps": step, "best": best, "phase": phase}), flush=True)
    return result


if __name__ == "__main__":
    seed = 20
    budget = BUDGET
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=")[1])
        elif a.startswith("--budget="):
            budget = int(a.split("=")[1])
    train(seed=seed, budget=budget)
