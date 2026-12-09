"""Part J — Compact learned behavior analysis (no large diagnostic dumps)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import GAMMA, R0_CKPT, R0_OUT  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402


def analyze_rollout(env, agent, entry) -> dict:
    obs, _ = env.reset(entry)
    done = False
    info = {}
    acts = []
    while not done:
        a = agent.act(obs, deterministic=True, update_norm=False)
        acts.append(a.copy())
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    A = np.stack(acts) if acts else np.zeros((0, 7))
    openings = np.asarray(env.opening_trace, float)
    # Behavior flags vs classic Catch FSM (investigate, not require)
    simultaneous_open_track = False
    partial_open = False
    early_close = False
    continuous_match = False
    if len(A):
        # open (<0 grip) while commanding translation
        mask = A[:, 6] < -0.2
        simultaneous_open_track = bool(np.any(mask & (np.linalg.norm(A[:, 0:3], axis=1) > 0.2)))
        if len(openings):
            partial_open = bool(np.any((openings > 0.008) & (openings < 0.032)))
        # close before first contact time if any
        if info.get("t_first_contact") is not None:
            t_steps = int(info["t_first_contact"] / env.dt_pol)
            if 0 < t_steps < len(A):
                early_close = bool(np.any(A[:t_steps, 6] > 0.3))
        continuous_match = bool(np.mean(np.linalg.norm(A[:, 0:3], axis=1)) > 0.15)
    return {
        "ic_id": entry["ic_id"],
        "success_stable": bool(info.get("stable_recatch")),
        "airborne": bool(info.get("airborne_recatch")),
        "term": info.get("term"),
        "n_steps": len(A),
        "mean_abs_vcmd": float(np.mean(np.linalg.norm(A[:, 0:3], axis=1))) if len(A) else 0.0,
        "mean_abs_wcmd": float(np.mean(np.linalg.norm(A[:, 3:6], axis=1))) if len(A) else 0.0,
        "mean_grip": float(np.mean(A[:, 6])) if len(A) else 0.0,
        "grip_std": float(np.std(A[:, 6])) if len(A) else 0.0,
        "opening_min": float(np.min(openings)) if len(openings) else None,
        "opening_max": float(np.max(openings)) if len(openings) else None,
        "behaviors": {
            "simultaneous_open_and_track": simultaneous_open_track,
            "partial_opening": partial_open,
            "close_before_contact": early_close,
            "continuous_velocity_command": continuous_match,
            "uses_rotation": bool(len(A) and np.mean(np.linalg.norm(A[:, 3:6], axis=1)) > 0.05),
            "uses_grip_range": bool(len(A) and (A[:, 6].max() - A[:, 6].min()) > 0.4),
        },
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = R0_CKPT / "r0_seed20_best.pt"
    if not ckpt.is_file():
        ckpt = R0_CKPT / "r0_seed20_last.pt"
    if not ckpt.is_file():
        (R0_OUT / "behavior.json").write_text(json.dumps({"error": "no_checkpoint"}))
        return
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    agent = SACAgent(SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA), device=device)
    agent.load(str(ckpt))
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    # Behavior probe may include synthetic curriculum states (labeled); final physical eval excludes them.
    pool = load_split("L0", "dev")[:6] + load_split("L0", "hold")[:3] + load_split("L0", "train")[:3]
    reports = [analyze_rollout(env, agent, e) for e in pool]
    succ = [r for r in reports if r["success_stable"]]
    fail = [r for r in reports if not r["success_stable"]]
    def frac(key, rows):
        if not rows:
            return None
        return float(np.mean([r["behaviors"][key] for r in rows]))
    summary = {
        "n_analyzed": len(reports),
        "n_success": len(succ),
        "n_fail": len(fail),
        "behavior_rate_all": {k: frac(k, reports) for k in (reports[0]["behaviors"] if reports else {})},
        "behavior_rate_success": {k: frac(k, succ) for k in (succ[0]["behaviors"] if succ else {})},
        "authority": {
            "mean_abs_vcmd": float(np.mean([r["mean_abs_vcmd"] for r in reports])) if reports else None,
            "mean_abs_wcmd": float(np.mean([r["mean_abs_wcmd"] for r in reports])) if reports else None,
            "mean_grip": float(np.mean([r["mean_grip"] for r in reports])) if reports else None,
        },
        "examples": reports[:6],
        "videos": "not_saved_compact_run",
    }
    (R0_OUT / "behavior.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({"wrote": "behavior.json", "n": len(reports), "n_success": len(succ)}))


if __name__ == "__main__":
    main()
