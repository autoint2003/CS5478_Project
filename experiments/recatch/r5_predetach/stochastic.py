"""Part G — bounded stochastic R0 coverage on strict-detach roots. No learning."""

from __future__ import annotations

import json

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r5_predetach.paths import R5_OUT, STOCH_ROLLS, STOCH_SUBSET
from experiments.recatch.r5_predetach.policy import load_agent, reset_strict_d, run_r0_from_obs


def probe(donors: list[dict], *, n_roots: int = STOCH_SUBSET, n_rolls: int = STOCH_ROLLS, seed: int = 20) -> dict:
    R5_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = load_agent(device=device)
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    rng = np.random.default_rng(seed)
    pool = [d for d in donors if not d.get("was_accepted_expert")]
    if len(pool) < n_roots:
        pool = list(donors)
    rng.shuffle(pool)
    subset = pool[:n_roots]
    rows = []
    for d in subset:
        obs, _ = reset_strict_d(env, d)
        det = run_r0_from_obs(env, agent, obs, deterministic=True)
        any_air = det["airborne_recatch"]
        any_st = det["stable_recatch"]
        any_sv = det["survival_12s"]
        for _i in range(n_rolls):
            # actor.sample uses torch RNG (not agent.rng)
            torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
            if device == "cuda":
                torch.cuda.manual_seed_all(int(rng.integers(0, 2**31 - 1)))
            obs, _ = reset_strict_d(env, d)
            out = run_r0_from_obs(env, agent, obs, deterministic=False)
            any_air = any_air or out["airborne_recatch"]
            any_st = any_st or out["stable_recatch"]
            any_sv = any_sv or out["survival_12s"]
        rows.append({
            "ic_id": d["ic_id"],
            "det_airborne": det["airborne_recatch"],
            "det_stable": det["stable_recatch"],
            "det_survival": det["survival_12s"],
            "best_of_n_airborne": any_air,
            "best_of_n_stable": any_st,
            "best_of_n_survival": any_sv,
            "n_rolls": n_rolls,
        })
    summary = {
        "n_roots": len(rows),
        "n_rolls": n_rolls,
        "det_airborne_rate": float(np.mean([r["det_airborne"] for r in rows])) if rows else None,
        "det_stable_rate": float(np.mean([r["det_stable"] for r in rows])) if rows else None,
        "det_survival_rate": float(np.mean([r["det_survival"] for r in rows])) if rows else None,
        "best_of_n_airborne_rate": float(np.mean([r["best_of_n_airborne"] for r in rows])) if rows else None,
        "best_of_n_stable_rate": float(np.mean([r["best_of_n_stable"] for r in rows])) if rows else None,
        "best_of_n_survival_rate": float(np.mean([r["best_of_n_survival"] for r in rows])) if rows else None,
        "note": "best-of-n is coverage, not deployable single-execution performance; zeros≠physical impossibility",
        "rows": rows,
    }
    (R5_OUT / "stochastic.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=1), flush=True)
    return summary
