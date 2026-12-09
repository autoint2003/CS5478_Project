"""Part C — Replay reconstruction from frozen R0 (no gradient updates)."""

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
from experiments.recatch.r0_direct_rl.paths import GAMMA  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r2_conservative_ft.donors import load_partition  # noqa: E402
from experiments.recatch.r2_conservative_ft.paths import REPLAY_TARGET, R2_FROZEN, R2_OUT, R2_REPLAY  # noqa: E402


def _sample_entry(pool: list[dict], rng: np.random.Generator, *, hard_bias: bool = False) -> dict:
    phys = [e for e in pool if not e.get("synthetic")]
    synth = [e for e in pool if e.get("synthetic")]
    u = float(rng.random())
    if hard_bias and phys and u < 0.55:
        return phys[int(rng.integers(0, len(phys)))]
    if u < 0.30 and synth:
        return synth[int(rng.integers(0, len(synth)))]
    if phys:
        return phys[int(rng.integers(0, len(phys)))]
    return pool[int(rng.integers(0, len(pool)))]


def build_replay(*, target: int = REPLAY_TARGET, seed: int = 20) -> dict:
    R2_REPLAY.mkdir(parents=True, exist_ok=True)
    part = load_partition()
    train_pool = part["train_pool"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(R2_FROZEN, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(R2_FROZEN), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True  # freeze during reconstruction
    # freeze all network params explicitly
    for p in list(agent.actor.parameters()) + list(agent.critic.parameters()) + list(agent.critic_t.parameters()):
        p.requires_grad_(False)
    agent.log_alpha.requires_grad_(False)

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    rng = np.random.default_rng(seed)

    obs_l, act_l, rew_l, nobs_l, done_l = [], [], [], [], []
    donors = set()
    roots = set()
    n_succ = n_fail = 0
    n_sto = n_det = 0
    n_pre = n_post = n_handoff = 0
    n_surv = 0
    ep_rows = []
    t0 = time.time()
    train_steps_before = agent.train_steps

    while len(obs_l) < target:
        entry = _sample_entry(train_pool, rng, hard_bias=True)
        deterministic = bool(rng.random() < 0.35)
        if deterministic:
            n_det += 1
        else:
            n_sto += 1
        obs, _ = env.reset(entry)
        donors.add(entry.get("donor", entry["ic_id"]))
        roots.add(entry["ic_id"])
        done = False
        info = {}
        ep_len = 0
        saw_contact = False
        while not done:
            # NEVER update networks; obs_norm frozen
            a = agent.act(obs, deterministic=deterministic, update_norm=False)
            nobs, r, term, trunc, info = env.step(a)
            done_flag = float(term or trunc)
            obs_l.append(np.asarray(obs, np.float32))
            act_l.append(np.asarray(a, np.float32))
            rew_l.append(float(r))
            nobs_l.append(np.asarray(nobs, np.float32))
            done_l.append(done_flag)
            # stage tags
            if info.get("airborne_recatch") or info.get("stable_recatch") or info.get("t_first_contact") is not None:
                if not saw_contact and info.get("t_first_contact") is not None:
                    saw_contact = True
                if saw_contact:
                    n_post += 1
                else:
                    n_pre += 1
            else:
                n_pre += 1
            if info.get("stable_recatch"):
                n_handoff += 1
            obs = nobs
            ep_len += 1
            done = term or trunc
            if len(obs_l) >= target:
                break
        surv = bool(info.get("survival_12s"))
        if surv:
            n_succ += 1
            n_surv += 1
        else:
            n_fail += 1
        ep_rows.append({
            "ic_id": entry["ic_id"],
            "donor": entry.get("donor", entry["ic_id"]),
            "synthetic": bool(entry.get("synthetic")),
            "deterministic": deterministic,
            "ep_len": ep_len,
            "airborne_recatch": bool(info.get("airborne_recatch")),
            "stable_recatch": bool(info.get("stable_recatch")),
            "lift_success": bool(info.get("lift_success")),
            "survival_12s": surv,
            "drop_stage": info.get("drop_stage"),
        })
        if len(ep_rows) % 20 == 0:
            print(json.dumps({"transitions": len(obs_l), "episodes": len(ep_rows)}), flush=True)

    assert agent.train_steps == train_steps_before, "networks updated during replay build"
    # pack
    data = {
        "obs": np.stack(obs_l),
        "act": np.stack(act_l),
        "rew": np.asarray(rew_l, np.float32).reshape(-1, 1),
        "nobs": np.stack(nobs_l),
        "done": np.asarray(done_l, np.float32).reshape(-1, 1),
    }
    np.savez_compressed(R2_REPLAY / "replay.npz", **data)
    # also pickle for SAC load_replay_arrays
    (R2_REPLAY / "replay.pkl").write_bytes(pickle.dumps(data))

    stats = {
        "n_transitions": len(obs_l),
        "n_episodes": len(ep_rows),
        "n_unique_donors": len(donors),
        "n_unique_roots": len(roots),
        "n_stochastic_eps": n_sto,
        "n_deterministic_eps": n_det,
        "n_success_eps": n_succ,
        "n_fail_eps": n_fail,
        "n_pre_contact_transitions_approx": n_pre,
        "n_post_contact_transitions_approx": n_post,
        "n_stable_handoff_flags": n_handoff,
        "n_survival_eps": n_surv,
        "survival_rate_eps": n_surv / max(len(ep_rows), 1),
        "wall_s": time.time() - t0,
        "networks_updated": False,
        "obs_norm_frozen": True,
        "action_repr": "tanh_squashed_[-1,1]^7",
        "note": "Reconstructed R0 replay — not original R0 training buffer.",
        "episodes_compact": ep_rows[:200],
    }
    (R2_REPLAY / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    (R2_OUT / "replay_stats.json").write_text(json.dumps({k: v for k, v in stats.items() if k != "episodes_compact"}, indent=1))
    print(json.dumps({k: stats[k] for k in (
        "n_transitions", "n_episodes", "n_unique_donors", "n_success_eps", "n_fail_eps",
        "survival_rate_eps", "wall_s", "networks_updated",
    )}, indent=1), flush=True)
    return stats


if __name__ == "__main__":
    build_replay()
