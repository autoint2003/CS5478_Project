"""Matched post-capture analytic diagnostic before R6 training."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r5_predetach.paths import R0_CKPT
from experiments.recatch.r6_intercept.analytic import run_analytic_from_live
from experiments.recatch.r6_intercept.paths import R6_OUT
from experiments.recatch.r6_intercept.snap import restore_full_snapshot, take_full_snapshot


def _load_r0(device="cpu") -> SACAgent:
    blob = torch.load(R0_CKPT, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(R0_CKPT), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True
    return agent


def _run_r0_continue(env: DirectRecatchEnv, agent: SACAgent, obs) -> dict:
    done = False
    info = {}
    steps = 0
    while not done and steps < env.max_steps:
        a = agent.act(obs, deterministic=True, update_norm=False)
        obs, _, term, trunc, info = env.step(a)
        steps += 1
        done = term or trunc
    return {
        "stable": bool(info.get("stable_recatch")),
        "lift_success": bool(info.get("lift_success")),
        "survival_12s": bool(info.get("survival_12s")),
        "contact_loss": info.get("term") in ("LOST_AFTER_RECATCH", "DROP"),
        "term": info.get("term"),
        "steps": steps,
    }


def extract_capture_bundles_from_r5(limit: int = 24) -> list[dict]:
    """Use R5 full arms: moments of first effective bilateral after detach when available.

    Falls back to confirmed_bundle (diagnostic only — mid-episode restore needs MjData).
    """
    path = Path("results/experiments/r5_predetach/arms_full.pkl")
    if not path.is_file():
        return []
    blob = pickle.loads(path.read_bytes())
    out = []
    # Prefer successful A trajectories' first_contact_detail is not a full bundle.
    # Use confirmed_bundle as a hard detach start proxy for analytic-from-scratch compare,
    # and separately live-capture during a short R0 rollout when possible.
    for row in blob.get("arm_A") or []:
        if len(out) >= limit:
            break
        b = row.get("confirmed_bundle")
        if b is None:
            continue
        out.append({
            "ic_id": row["ic_id"],
            "source": "r5A_confirmed_detach",
            "success_A": bool(row.get("survival_12s")),
            "bundle": b,
            "kind": "detach_not_capture",
        })
    for row in blob.get("arm_C") or []:
        if len(out) >= limit * 2:
            break
        # C rarely captures; keep detach feats only as metadata
        if row.get("activation_ok") and row.get("airborne_recatch"):
            out.append({
                "ic_id": row["ic_id"],
                "source": "r5C_airborne",
                "success_C": bool(row.get("survival_12s")),
                "bundle": None,
                "kind": "meta_only",
            })
    return out


def run_diagnostic(*, n: int = 16, seed: int = 20) -> dict:
    R6_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = _load_r0(device=device)
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)

    # Build matched post-capture states by rolling R0 from R5 snap D / openable until bilateral, then snapshot full MjData
    donors_path = Path("results/experiments/r5_predetach/donors.pkl")
    donors = pickle.loads(donors_path.read_bytes()) if donors_path.is_file() else []
    rng = np.random.default_rng(seed)
    rng.shuffle(donors)
    capture_states = []
    for d in donors:
        if len(capture_states) >= n:
            break
        entry = {
            "ic_id": d["ic_id"],
            "snap": d["snap_D"],
            "ref": d.get("ref"),
            "force_detached": True,
            "synthetic": False,
        }
        obs, info = env.reset(entry)
        # If still bilateral after restore, skip (contaminated D)
        from data_generation.oracles.plan_c.future_trajectory import pad_bilateral
        if pad_bilateral(env.sim)["bilateral"]:
            continue
        done = False
        got = False
        while not done:
            a = agent.act(obs, deterministic=True, update_norm=False)
            obs, _, term, trunc, info = env.step(a)
            if info.get("airborne_recatch") and pad_bilateral(env.sim)["bilateral"]:
                # Full MjData capture at first airborne bilateral
                capture_states.append({
                    "ic_id": d["ic_id"],
                    "full": take_full_snapshot(env.sim),
                    "from": "r0_first_airborne_bilateral_on_D",
                })
                got = True
                break
            done = term or trunc
        if not got and info.get("airborne_recatch"):
            pass

    rows = []
    for st in capture_states:
        # A: R0 continuation
        restore_full_snapshot(env.sim, st["full"])
        env._reset_episode_state()
        env.had_detach = True
        env.airborne_recatch = True
        env.effective_bil = True
        env.t0 = float(env.sim.data.time)
        env.prev_a = np.zeros(7, np.float32)
        env.prev_phi = 0.0
        obs = env.observe()
        r0 = _run_r0_continue(env, agent, obs)

        # B: C2 analytic
        restore_full_snapshot(sim, st["full"])
        c2 = run_analytic_from_live(sim, kind="c2", run_survival=True)

        # C: simple damp
        restore_full_snapshot(sim, st["full"])
        simple = run_analytic_from_live(sim, kind="simple", run_survival=True)

        rows.append({
            "ic_id": st["ic_id"],
            "R0": r0,
            "C2": {k: c2.get(k) for k in ("stable", "lift_success", "survival_12s", "contact_loss", "steps")},
            "simple": {k: simple.get(k) for k in ("stable", "lift_success", "survival_12s", "contact_loss", "steps")},
        })

    def rate(key, arm):
        if not rows:
            return None
        return float(np.mean([bool(r[arm].get(key)) for r in rows]))

    summary = {
        "n_capture_states": len(rows),
        "note": "States = first R0 airborne bilateral on restored Snap D (full MjData). Diagnostic only.",
        "R0": {k: rate(k, "R0") for k in ("stable", "lift_success", "survival_12s", "contact_loss")},
        "C2": {k: rate(k, "C2") for k in ("stable", "lift_success", "survival_12s", "contact_loss")},
        "simple": {k: rate(k, "simple") for k in ("stable", "lift_success", "survival_12s", "contact_loss")},
        "rows": rows,
    }
    # Freeze choice
    c2_s = summary["C2"]["survival_12s"] or 0.0
    sm_s = summary["simple"]["survival_12s"] or 0.0
    r0_s = summary["R0"]["survival_12s"] or 0.0
    if len(rows) == 0:
        choice = "c2"
        reason = "no_capture_states_default_c2"
    elif c2_s >= sm_s and c2_s >= 0.05:
        choice = "c2"
        reason = "c2_best_or_tied_survival"
    elif sm_s > c2_s:
        choice = "simple"
        reason = "simple_beats_c2"
    else:
        choice = "c2"
        reason = "low_survival_keep_c2_investigate_capture_quality"
    summary["frozen_analytic"] = choice
    summary["freeze_reason"] = reason
    summary["r0_reference_survival"] = r0_s
    (R6_OUT / "analytic_diag.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=1), flush=True)
    return summary


if __name__ == "__main__":
    run_diagnostic()
