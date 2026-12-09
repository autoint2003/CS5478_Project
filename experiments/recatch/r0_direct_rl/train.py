"""Part H — SAC training: smoke → L0 → curriculum progression (seed 20 first)."""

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
from experiments.recatch.r0_direct_rl.curriculum import build_curriculum, load_split, mixture_sample  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import (  # noqa: E402
    BATCH,
    BUFFER_SIZE,
    GAMMA,
    L0_STEPS,
    LR,
    R0_CKPT,
    R0_OUT,
    SMOKE_STEPS,
    START_STEPS,
    TOTAL_BUDGET,
)
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402


def make_eval_env(
    train_env: DirectRecatchEnv | None = None,
    *,
    run_survival: bool | None = None,
    short_hold_proxy: bool | None = None,
) -> DirectRecatchEnv:
    """Separate sim/env for mid-train eval so the training episode is never mutated."""
    sim, _ = make_ground_sim()
    if train_env is not None:
        rs = train_env.run_survival if run_survival is None else run_survival
        shp = train_env.short_hold_proxy if short_hold_proxy is None else short_hold_proxy
    else:
        rs = bool(run_survival)
        shp = True if short_hold_proxy is None else bool(short_hold_proxy)
    return DirectRecatchEnv(sim, run_survival=rs, short_hold_proxy=shp)


def eval_panel(
    env: DirectRecatchEnv,
    agent: SACAgent,
    entries: list[dict],
    *,
    deterministic=True,
    eval_env: DirectRecatchEnv | None = None,
) -> dict:
    """Roll out entries on ``eval_env`` (preferred) so training env/sim stays intact.

    If ``eval_env`` is omitted a temporary env is created (correct but slower).
    """
    if not entries:
        return {"n": 0}
    target = eval_env
    if target is None:
        target = make_eval_env(env)
    else:
        target.run_survival = env.run_survival
        target.short_hold_proxy = env.short_hold_proxy
    rows = []
    for e in entries:
        obs, _ = target.reset(e)
        done = False
        ep_r = 0.0
        info = {}
        while not done:
            a = agent.act(obs, deterministic=deterministic, update_norm=False)
            obs, r, term, trunc, info = target.step(a)
            ep_r += r
            done = term or trunc
        rows.append({
            "ic_id": e.get("ic_id"),
            "synthetic": bool(e.get("synthetic")),
            "airborne_recatch": bool(info.get("airborne_recatch")),
            "stable_recatch": bool(info.get("stable_recatch")),
            "lift_success": bool(info.get("lift_success")),
            "survival_12s": bool(info.get("survival_12s")),
            "return": ep_r,
            "term": info.get("term"),
            "drop_stage": info.get("drop_stage"),
        })
    def rate(k):
        return float(np.mean([r[k] for r in rows]))
    return {
        "n": len(rows),
        "airborne_recatch": rate("airborne_recatch"),
        "stable_recatch": rate("stable_recatch"),
        "lift_success": rate("lift_success"),
        "survival_12s": rate("survival_12s"),
        "return_mean": float(np.mean([r["return"] for r in rows])),
        "rows": rows,
    }


def train(
    *,
    seed: int = 20,
    smoke_only: bool = False,
    device: str | None = None,
    run_survival_final: bool = False,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    R0_OUT.mkdir(parents=True, exist_ok=True)
    R0_CKPT.mkdir(parents=True, exist_ok=True)

    # Curriculum
    if not (R0_OUT / "curriculum" / "summary.json").is_file():
        print("building curriculum...", flush=True)
        build_curriculum(n_roots=140, seed=5478)
    else:
        print("curriculum present", flush=True)

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    eval_env = make_eval_env(env)
    cfg = SACConfig(
        obs_dim=OBS_DIM,
        act_dim=7,
        gamma=GAMMA,
        lr=LR,
        batch_size=BATCH,
        buffer_size=BUFFER_SIZE,
        start_steps=START_STEPS,
    )
    agent = SACAgent(cfg, device=device)
    agent.rng = np.random.default_rng(seed)
    rng = agent.rng

    # During L0 learning, include synthetic curriculum states in the progression panel.
    # Final physical eval excludes synthetic.
    l0_dev = load_split("L0", "dev") or load_split("L0", "train")[:8]
    # Physical-only gate panel once past early L0 (avoids synthetic-open chasing the curriculum).
    l0_dev_phys = [e for e in l0_dev if not e.get("synthetic")] or l0_dev
    curve = []
    best_score = -1.0
    best_path = R0_CKPT / f"r0_seed{seed}_best.pt"
    phase = "L0"
    total_steps = SMOKE_STEPS if smoke_only else TOTAL_BUDGET
    l0_target_air, l0_target_st = 0.80, 0.60
    l0_ok = False
    t_wall0 = time.time()
    ep = 0
    step = 0
    last_info = {}

    print(json.dumps({
        "seed": seed, "device": device, "gamma": GAMMA, "obs_dim": OBS_DIM,
        "smoke_only": smoke_only, "total_steps": total_steps, "n_l0_dev": len(l0_dev),
        "eval_env": "separate",
    }), flush=True)

    obs = None
    while step < total_steps:
        if obs is None:
            entry = mixture_sample(rng, phase=phase)
            obs, _ = env.reset(entry)
            ep += 1
            ep_ret = 0.0
        if step < cfg.start_steps:
            a = rng.uniform(-1, 1, size=7).astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, info = env.step(a)
        # Truncation must bootstrap; only true terminals zero the backup.
        agent.buf.add(obs, a, r, nobs, float(term))
        if step >= cfg.start_steps:
            for _ in range(cfg.updates_per_step):
                last_info = agent.update() or last_info
        ep_ret += r
        obs = nobs
        step += 1
        if term or trunc:
            obs = None

        # Phase / eval cadence
        eval_every = 5_000 if smoke_only else 10_000
        if step % eval_every == 0 or step == total_steps:
            # During smoke keep proxy; near end of real train enable survival on handoff for checkpointing
            if (not smoke_only) and step >= max(L0_STEPS, int(0.6 * total_steps)):
                env.run_survival = bool(run_survival_final) or True
                env.short_hold_proxy = not env.run_survival
            gate_panel = l0_dev if phase == "L0" and step < L0_STEPS else l0_dev_phys
            ev = eval_panel(env, agent, gate_panel[: min(16, len(gate_panel))], eval_env=eval_env)
            score = (
                (ev.get("survival_12s") or 0)
                + 0.5 * (ev.get("stable_recatch") or 0)
                + 0.25 * (ev.get("airborne_recatch") or 0)
            )
            row = {
                "step": step,
                "phase": phase,
                "ep": ep,
                "l0_dev": {k: ev[k] for k in ("n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s", "return_mean")},
                "losses": last_info,
                "score": score,
                "wall_s": time.time() - t_wall0,
                "buffer_n": agent.buf.n,
            }
            # per-level snaps
            level_stats = {}
            for lv in ("L0", "L1", "L2", "L3"):
                if phase == "L0" and lv != "L0":
                    continue
                if phase == "L1" and lv not in ("L0", "L1"):
                    continue
                if phase == "L2" and lv not in ("L0", "L1", "L2"):
                    continue
                dev = [e for e in load_split(lv, "dev") if not e.get("synthetic")]
                if not dev:
                    continue
                level_stats[lv] = eval_panel(env, agent, dev[: min(10, len(dev))], eval_env=eval_env)
                level_stats[lv].pop("rows", None)
            row["level_dev"] = {k: {kk: level_stats[k][kk] for kk in ("n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s")} for k in level_stats}
            curve.append(row)
            print(json.dumps(row, default=str), flush=True)
            agent.save(R0_CKPT / f"r0_seed{seed}_last.pt")
            if score >= best_score:
                best_score = score
                agent.save(best_path)

            # Curriculum progression gates (physical panel after early L0)
            if not smoke_only:
                air = ev.get("airborne_recatch") or 0
                st = ev.get("stable_recatch") or 0
                if phase == "L0" and step >= min(L0_STEPS, total_steps // 2):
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
                # plateau: if last 3 evals flat and phase L0 after budget
                if len(curve) >= 4 and phase == "L0" and step >= L0_STEPS:
                    recent = [c["l0_dev"]["stable_recatch"] for c in curve[-3:]]
                    if max(recent) - min(recent) < 0.02 and max(recent) < 0.15:
                        print(json.dumps({"plateau": True, "stop_extend": True, "recent_stable": recent}), flush=True)
                        # do not burn full 1M; allow finishing current total_steps but mark
                        pass

        if smoke_only and step >= SMOKE_STEPS:
            break

    # Smoke diagnostics
    smoke = {
        "buffer_n": agent.buf.n,
        "has_contact_transitions": None,
        "nan_check": True,
    }
    if agent.buf.n > 0:
        # scan recent rewards / dones
        n = min(agent.buf.n, 5000)
        rews = agent.buf.rew[:n]
        smoke["rew_mean"] = float(rews.mean())
        smoke["rew_max"] = float(rews.max())
        smoke["done_rate"] = float(agent.buf.done[:n].mean())
        smoke["nan_check"] = bool(np.isfinite(agent.buf.obs[:n]).all() and np.isfinite(rews).all())

    result = {
        "seed": seed,
        "smoke_only": smoke_only,
        "steps": step,
        "phase_final": phase,
        "l0_progression_ok": l0_ok,
        "best_score": best_score,
        "best_ckpt": str(best_path).replace("\\", "/"),
        "curve": curve,
        "smoke": smoke,
        "wall_s": time.time() - t_wall0,
        "gamma": GAMMA,
    }
    name = "smoke.json" if smoke_only else f"train_seed{seed}.json"
    (R0_OUT / name).write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({"wrote": name, "steps": step, "best_score": best_score, "phase": phase}), flush=True)
    return result


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    seed = 20
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=")[1])
    train(seed=seed, smoke_only=smoke, run_survival_final=not smoke)
