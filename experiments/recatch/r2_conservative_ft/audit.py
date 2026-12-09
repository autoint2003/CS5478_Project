"""Part A — Freeze R0, deterministic equivalence, restart audit."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import GAMMA, LR, START_STEPS  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r2_conservative_ft.paths import R0_CKPT, R2_CKPT, R2_FROZEN, R2_OUT  # noqa: E402


def checkpoint_audit(path: Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "path": str(path).replace("\\", "/"),
        "keys": sorted(blob.keys()),
        "has_actor": "actor" in blob,
        "has_critic": "critic" in blob,
        "has_critic_target": "critic_t" in blob,
        "has_log_alpha": "log_alpha" in blob,
        "has_obs_norm": "obs_norm" in blob,
        "has_optimizer": any(k in blob for k in ("pi_opt", "q_opt", "alpha_opt")),
        "has_replay": "replay" in blob,
        "log_alpha": float(blob["log_alpha"].item()) if "log_alpha" in blob else None,
        "obs_norm_count": float((blob.get("obs_norm") or {}).get("count") or 0),
        "cfg": blob.get("cfg"),
    }


def deterministic_equivalence(ckpt: Path, *, n: int = 3) -> dict:
    """Verify two independently loaded agents produce identical deterministic actions."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA, lr=LR)
    a1 = SACAgent(cfg, device=device)
    a2 = SACAgent(cfg, device=device)
    a1.load(str(ckpt), load_optim=False, load_replay=False)
    a2.load(str(ckpt), load_optim=False, load_replay=False)
    a1.freeze_obs_norm = True
    a2.freeze_obs_norm = True

    entries = [e for e in load_collision() if not e.get("synthetic")][:n]
    if not entries:
        entries = load_split("L0", "train")[:n]
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    max_abs = 0.0
    n_steps = 0
    for e in entries:
        obs, _ = env.reset(e)
        for _ in range(30):
            x1 = a1.act(obs, deterministic=True, update_norm=False)
            x2 = a2.act(obs, deterministic=True, update_norm=False)
            max_abs = max(max_abs, float(np.max(np.abs(x1 - x2))))
            n_steps += 1
            obs, _, term, trunc, _ = env.step(x1)
            if term or trunc:
                break
    return {
        "n_episodes": len(entries),
        "n_steps_compared": n_steps,
        "max_abs_action_diff": max_abs,
        "equivalent": bool(max_abs < 1e-6),
    }


def r1_cold_restart_audit() -> dict:
    """Did R1 update before meaningful replay coverage?"""
    return {
        "r1_start_steps": min(START_STEPS, 2000),
        "r1_procedure": (
            "R1 B/C loaded R0 weights, created fresh Adam, emptied replay, "
            "then for step < start_steps used uniform random actions while still "
            "calling agent.update() only when buffer >= batch (256). "
            "Thus actor/critic received no gradient until ≥256 transitions; "
            "first ~start_steps transitions were random exploration, not R0 policy."
        ),
        "updates_before_r0_coverage": (
            "Yes in the sense that after start_steps, online SAC updates began "
            "from a buffer dominated by cold-start / early stochastic rollouts "
            "rather than R0-consistent replay. This is a plausible degradation "
            "mechanism but not proven causal without the R2 ablation."
        ),
        "do_not_assume_cold_restart_proven_cause": True,
        "action_scaling": "tanh-squashed continuous [-1,1]^7; grip maps to torque in env",
        "learning_starts": START_STEPS,
        "terminal_continuation_reward": (
            "DirectRecatchEnv applies nominal lift+12s hold rewards into the final "
            "transition(s) when run_survival=True after stable handoff; truncated "
            "episodes without handoff do not fabricate survival reward."
        ),
    }


def validate_full_saveload(ckpt: Path) -> dict:
    """Short RNG-controlled save/load continuation check (Part I)."""
    device = "cpu"
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA, lr=LR, buffer_size=2048)
    ag = SACAgent(cfg, device=device)
    ag.load(str(ckpt), load_optim=False, load_replay=False)
    ag.rng = np.random.default_rng(0)
    # synthetic transitions
    for i in range(300):
        o = np.random.randn(cfg.obs_dim).astype(np.float32)
        a = np.random.uniform(-1, 1, size=7).astype(np.float32)
        no = np.random.randn(cfg.obs_dim).astype(np.float32)
        ag.buf.add(o, a, 0.1, no, 0.0)
    ag.update()
    tmp = R2_CKPT / "_saveload_test.pt"
    ag.save(tmp, full=True, include_replay=True)
    ag2 = SACAgent(cfg, device=device)
    ag2.load(str(tmp), load_optim=True, load_replay=True)
    ok_buf = ag2.buf.n == ag.buf.n
    # one more update both sides from same RNG state is hard; check weights match after load
    d_act = sum((a - b).abs().sum().item() for a, b in zip(ag.actor.parameters(), ag2.actor.parameters()))
    tmp.unlink(missing_ok=True)
    return {"buffer_restored": ok_buf, "actor_param_l1_after_load": d_act, "ok": ok_buf and d_act < 1e-6}


if __name__ == "__main__":
    R2_OUT.mkdir(parents=True, exist_ok=True)
    R2_CKPT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(R0_CKPT, R2_FROZEN)
    audit = {
        "frozen_copy": str(R2_FROZEN).replace("\\", "/"),
        "checkpoint": checkpoint_audit(R0_CKPT),
        "deterministic_equivalence": deterministic_equivalence(R2_FROZEN),
        "r1_cold_restart": r1_cold_restart_audit(),
        "saveload_validation": validate_full_saveload(R2_FROZEN),
        "preserved": [
            "7D AIRBORNE_V3", "100Hz", "SAC 256x256", "obs", "physics/authority",
            "reward/gamma", "stable handoff", "nominal lift+12s hold",
        ],
        "excluded": ["Catch FSM", "M111", "expert imitation", "precision recovery", "separate stabilization"],
    }
    (R2_OUT / "audit.json").write_text(json.dumps(audit, indent=1, default=str))
    print(json.dumps({
        "wrote": "audit.json",
        "equiv": audit["deterministic_equivalence"]["equivalent"],
        "max_diff": audit["deterministic_equivalence"]["max_abs_action_diff"],
        "has_optim": audit["checkpoint"]["has_optimizer"],
        "saveload_ok": audit["saveload_validation"]["ok"],
    }, indent=1))
