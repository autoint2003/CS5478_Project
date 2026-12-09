"""Load frozen R0 and shared rollout helpers."""

from __future__ import annotations

import numpy as np
import torch

from envs.outcomes.ground_drop import arm, restore_state as restore_drop
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r5_predetach.paths import R0_CKPT
from experiments.recatch.r5_predetach.state import physical_features
from training.recovery_execution import restore_ballistic


def load_agent(path=None, device: str = "cpu") -> SACAgent:
    path = path or R0_CKPT
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(path), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True
    return agent


def reset_collision(env: DirectRecatchEnv, donor: dict):
    entry = {
        "ic_id": donor["ic_id"],
        "snap": donor["snap_A"],
        "ref": donor.get("ref"),
        "force_detached": False,
        "synthetic": False,
    }
    return env.reset(entry)


def reset_strict_d(env: DirectRecatchEnv, donor: dict):
    entry = {
        "ic_id": donor["ic_id"],
        "snap": donor["snap_D"],
        "ref": donor.get("ref"),
        "force_detached": True,
        "synthetic": False,
    }
    return env.reset(entry)


def outcome_from_info(info: dict) -> dict:
    return {
        "airborne_recatch": bool(info.get("airborne_recatch")),
        "stable_recatch": bool(info.get("stable_recatch")),
        "lift_success": bool(info.get("lift_success")),
        "survival_12s": bool(info.get("survival_12s")),
        "retention_no_detach": bool(info.get("retention_no_detach")),
        "term": info.get("term"),
        "drop_stage": info.get("drop_stage"),
        "t_first_contact": info.get("t_first_contact"),
        "t_effective_bil": info.get("t_effective_bil"),
        "t_stable": info.get("t_stable"),
        "v_rel_at_contact": info.get("v_rel_at_contact"),
    }


def run_r0_from_obs(
    env: DirectRecatchEnv,
    agent: SACAgent,
    obs,
    *,
    deterministic=True,
    max_steps=None,
):
    """Continue an already-reset / already-restored env with frozen R0."""
    done = False
    info: dict = {}
    steps = 0
    contacts = []
    max_steps = max_steps or env.max_steps
    while not done and steps < max_steps:
        a = agent.act(obs, deterministic=deterministic, update_norm=False)
        obs, _, term, trunc, info = env.step(a)
        steps += 1
        if info.get("t_first_contact") is not None and not contacts:
            contacts.append({
                "t": info.get("t_first_contact"),
                "v_rel": info.get("v_rel_at_contact"),
                "feat": physical_features(env.sim),
                "opening": float(env.opening_trace[-1]) if env.opening_trace else None,
                "a6": float(a[6]),
            })
        done = term or trunc
    out = outcome_from_info(info)
    out["policy_steps"] = steps
    out["opening_trace_min"] = float(np.min(env.opening_trace)) if env.opening_trace else None
    out["opening_trace_max"] = float(np.max(env.opening_trace)) if env.opening_trace else None
    out["opening_end"] = float(env.opening_trace[-1]) if env.opening_trace else None
    out["sat_frac"] = (
        float(np.mean([np.mean(np.abs(a) >= 0.999) for a in env.action_trace]))
        if env.action_trace else None
    )
    out["first_contact_detail"] = contacts[0] if contacts else None
    return out


def hard_reset_to_snap(env: DirectRecatchEnv, snap, *, force_detached: bool, ic_id: str, ref=None):
    entry = {
        "ic_id": ic_id,
        "snap": snap,
        "ref": ref,
        "force_detached": force_detached,
        "synthetic": False,
    }
    return env.reset(entry)
