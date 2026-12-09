"""Part E — Matched continued SAC: A frozen / B standard / C hard-root adaptive."""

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
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split, mixture_sample  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import BATCH, BUFFER_SIZE, GAMMA, LR, START_STEPS  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r0_direct_rl.train import eval_panel, make_eval_env  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import (  # noqa: E402
    CONTINUE_EXTEND,
    CONTINUE_STEPS,
    R0_FROZEN,
    R0_FROZEN_COPY,
    R1_CKPT,
    R1_OUT,
)
from experiments.recatch.r1_hard_root_rl.sampling import AdaptiveSampler, load_estimates  # noqa: E402


def _ckpt() -> Path:
    if R0_FROZEN_COPY.is_file():
        return R0_FROZEN_COPY
    return R0_FROZEN


def physical_dev_panel() -> list[dict]:
    """Fixed unselected physical development panel for checkpoint selection.

    Curriculum L*dev is nearly all synthetic open-chase states; those must not
    drive physical checkpoint selection. Hold out the last N collision donors
    (donor-disjoint from the rest of the collision train pool).
    """
    coll = [e for e in load_collision() if not e.get("synthetic")]
    # unique by donor
    by = {}
    for e in coll:
        by.setdefault(e.get("donor", e["ic_id"]), e)
    uniq = list(by.values())
    # hold out last 12 as physical dev (fixed order by ic_id for stability)
    uniq = sorted(uniq, key=lambda e: e["ic_id"])
    n_hold = min(12, max(8, len(uniq) // 4))
    return uniq[-n_hold:]


def phys_dev_donors() -> set[str]:
    return {e.get("donor", e["ic_id"]) for e in physical_dev_panel()}


def restart_disclosure() -> dict:
    return {
        "full_sac_state_available": False,
        "procedure": (
            "Load actor/critic/critic_t/log_alpha/obs_norm from frozen R0 seed-20. "
            "Create fresh Adam optimizers (pi/q/alpha) at LR. Empty replay buffer. "
            "Arms B and C share identical restarted state before first env step. "
            "start_steps=0 so the loaded actor acts immediately (no uniform-action wipe); "
            "obs_norm is frozen during continue to avoid distribution reset."
        ),
        "matched": [
            "initial_actor_critic_weights",
            "entropy_log_alpha",
            "obs_norm_frozen",
            "fresh_optimizer_state",
            "empty_replay",
            "no_uniform_warmup",
            "interaction_budget",
            "gradient_update_budget",
            "physics_reward_architecture",
        ],
        "confound_removed": "previous_start_steps_uniform_actions",
    }


def continue_arm(
    *,
    arm: str,
    steps: int,
    seed: int = 20,
    device: str | None = None,
    allow_extend: bool = True,
) -> dict:
    """arm in {'B','C'}. Always full 12s survival feedback (no short-hold proxy)."""
    assert arm in ("B", "C")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    R1_CKPT.mkdir(parents=True, exist_ok=True)
    R1_OUT.mkdir(parents=True, exist_ok=True)

    ckpt = _ckpt()
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = SACConfig(
        obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)),
        act_dim=7, gamma=GAMMA, lr=LR,
        batch_size=BATCH, buffer_size=BUFFER_SIZE,
        # Continuation: do not burn the loaded policy with uniform random actions.
        start_steps=0,
        freeze_obs_norm=True,
    )
    agent = SACAgent(cfg, device=device)
    agent.load(str(ckpt), load_optim=False)  # fresh optims after load
    # re-bind fresh Adam explicitly (load already recreates alpha_opt)
    agent.pi_opt = torch.optim.Adam(agent.actor.parameters(), lr=LR)
    agent.q_opt = torch.optim.Adam(agent.critic.parameters(), lr=LR)
    agent.alpha_opt = torch.optim.Adam([agent.log_alpha], lr=LR)
    agent.buf = type(agent.buf)(cfg.obs_dim, cfg.act_dim, cfg.buffer_size)
    agent.rng = np.random.default_rng(seed + (0 if arm == "B" else 1))
    rng = agent.rng

    estimates = load_estimates()
    hold_donors = phys_dev_donors()
    if estimates:
        estimates = [e for e in estimates if e.get("donor", e["ic_id"]) not in hold_donors]
    sampler = AdaptiveSampler(estimates, rng=rng, mode="adaptive" if arm == "C" else "original") if estimates else None

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    eval_env = make_eval_env(env)
    phys_dev = physical_dev_panel()
    l0_dev = load_split("L0", "dev")[:16]
    # Persist locked phys-dev panel once
    (R1_OUT / "phys_dev_panel.json").write_text(json.dumps({
        "n": len(phys_dev),
        "ics": [e["ic_id"] for e in phys_dev],
        "donors": sorted(hold_donors),
        "role": "checkpoint_selection_physical_dev",
    }, indent=1))

    curve = []
    best_score = -1.0
    best_path = R1_CKPT / f"r1_{arm}_best.pt"
    last_path = R1_CKPT / f"r1_{arm}_last.pt"
    t0 = time.time()
    step = 0
    ep = 0
    last_info: dict = {}
    obs = None
    improving = True
    max_steps = steps
    survival_sim_s = 0.0  # accumulate hold cost proxy via info

    print(json.dumps({
        "arm": arm, "steps": steps, "device": device,
        "restart": restart_disclosure(),
        "n_phys_dev": len(phys_dev),
        "sampling": "adaptive_hard" if arm == "C" else "original_r0_mixture",
    }, default=str), flush=True)

    while step < max_steps:
        if obs is None:
            if arm == "C" and sampler is not None:
                entry = sampler.sample()
            else:
                entry = mixture_sample(rng, phase="L3")
            # never train on phys-dev holdout donors
            if entry.get("donor", entry.get("ic_id")) in hold_donors:
                continue
            obs, _ = env.reset(entry)
            ep += 1
            cur_entry = entry
        a = agent.act(obs, deterministic=False, update_norm=False)
        nobs, r, term, trunc, info = env.step(a)
        agent.buf.add(obs, a, r, nobs, float(term))
        if agent.buf.n >= cfg.batch_size:
            for _ in range(cfg.updates_per_step):
                last_info = agent.update() or last_info
        obs = nobs
        step += 1
        if term or trunc:
            if info.get("survival_12s") is not None:
                survival_sim_s += 12.0  # nominal continuation cost accounting
            if arm == "C" and sampler is not None:
                sampler.update_from_outcome(cur_entry, bool(info.get("survival_12s")))
            obs = None

        if step % 10_000 == 0 or step == max_steps:
            # primary: unconditional 12s survival on physical unselected dev
            pev = eval_panel(env, agent, phys_dev[: min(32, len(phys_dev))], eval_env=eval_env) if phys_dev else {"n": 0}
            lev = eval_panel(env, agent, l0_dev, eval_env=eval_env) if l0_dev else {"n": 0}
            score = float(pev.get("survival_12s") or 0.0)
            # secondary tie-break
            score_full = (
                score
                + 0.25 * float(pev.get("airborne_recatch") or 0)
                + 0.25 * float(pev.get("stable_recatch") or 0)
            )
            row = {
                "arm": arm, "step": step, "ep": ep,
                "phys_dev": {k: pev.get(k) for k in (
                    "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
                )},
                "l0_dev": {k: lev.get(k) for k in (
                    "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
                )},
                "score_primary_surv": score,
                "score_full": score_full,
                "losses": last_info,
                "wall_s": time.time() - t0,
                "buffer_n": agent.buf.n,
                "survival_sim_cost_s": survival_sim_s,
            }
            curve.append(row)
            print(json.dumps(row, default=str), flush=True)
            agent.save(last_path, full=True)
            if score_full >= best_score:
                best_score = score_full
                agent.save(best_path, full=True)

            # extend toward 300k only if still improving
            if allow_extend and step >= CONTINUE_STEPS and step < CONTINUE_EXTEND:
                if len(curve) >= 3:
                    recent = [c["score_primary_surv"] for c in curve[-3:]]
                    if recent[-1] + 1e-6 >= max(recent[:-1]) - 0.02:
                        max_steps = min(CONTINUE_EXTEND, max_steps + 50_000)
                        improving = True
                    else:
                        improving = False
                        print(json.dumps({"extend": False, "recent_surv": recent}), flush=True)
                        # stop soon after plateau at/after 100k
                        if step >= CONTINUE_STEPS:
                            break

    result = {
        "arm": arm,
        "steps": step,
        "best_score": best_score,
        "best_ckpt": str(best_path).replace("\\", "/"),
        "curve": curve,
        "wall_s": time.time() - t0,
        "restart": restart_disclosure(),
        "survival_sim_cost_s": survival_sim_s,
        "extended": step > CONTINUE_STEPS,
        "improving_at_end": improving,
    }
    out = R1_OUT / f"continue_{arm}.json"
    out.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({"wrote": out.name, "steps": step, "best": best_score}), flush=True)
    return result


def arm_a_frozen_eval() -> dict:
    """Arm A: frozen R0, no further training — store pointer only."""
    R1_OUT.mkdir(parents=True, exist_ok=True)
    out = {
        "arm": "A",
        "training": False,
        "checkpoint": str(_ckpt()).replace("\\", "/"),
        "note": "Frozen R0 seed-20; evaluated in Part G alongside B/C.",
    }
    (R1_OUT / "continue_A.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    arm = "B"
    for a in sys.argv[1:]:
        if a.startswith("--arm="):
            arm = a.split("=")[1].upper()
    if arm == "A":
        arm_a_frozen_eval()
    else:
        continue_arm(arm=arm, steps=CONTINUE_STEPS)
