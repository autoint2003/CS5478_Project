"""R8: resume R7 checkpoint 100k→300k with physical-focused curriculum."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig, ReplayBuffer
from experiments.recatch.r6_intercept.contracts import done_for_bootstrap
from experiments.recatch.r7_open_audit.train import eval_panel
from experiments.recatch.r8_extend.env import InterceptEnvR8
from experiments.recatch.r8_extend.paths import (
    BATCH,
    BUFFER_SIZE,
    EVAL_STEPS,
    GAMMA,
    GRIP_MAP,
    LEGALIZE_FINGERS,
    LR,
    MAIN_STEPS,
    R6_OUT,
    R7_CKPT,
    R8_CKPT,
    R8_CURR,
    R8_OUT,
    RESUME_STEPS,
    SEED,
    TAU_OPEN,
)
from experiments.recatch.r8_extend.sample import SamplingTracker, mixture_sample_r8, phys_frac_for_step


def make_env(*, train_mode: bool, run_survival: bool, analytic_kind: str) -> InterceptEnvR8:
    sim, _ = make_ground_sim()
    return InterceptEnvR8(
        sim,
        train_mode=train_mode,
        run_survival=run_survival,
        analytic_kind=analytic_kind,
        grip_map=GRIP_MAP,
        tau_open=TAU_OPEN,
        legalize_fingers=LEGALIZE_FINGERS,
        clear_close_latch=True,
    )


def validate_resume(blob: dict) -> dict:
    need = (
        "actor", "critic", "critic_t", "log_alpha",
        "pi_opt", "q_opt", "alpha_opt", "obs_norm", "env_steps",
    )
    missing = [k for k in need if k not in blob]
    return {
        "ok": len(missing) == 0 and int(blob.get("env_steps") or 0) >= RESUME_STEPS - 1,
        "missing": missing,
        "env_steps": int(blob.get("env_steps") or -1),
        "replay_n": int((blob.get("replay") or {}).get("n") or 0),
        "has_replay": blob.get("replay") is not None,
    }


def _failure_panel(env, agent, entries) -> dict:
    """Eval with interception failure-stage taxonomy."""
    from data_generation.oracles.plan_c.future_trajectory import sample_kin
    from experiments.precision.c1_causal_interception.planner import _time_to_ground_ballistic

    rows = []
    for e in entries:
        obs, info0 = env.reset(e)
        o0 = float(sample_kin(env.sim)["opening"])
        k0 = sample_kin(env.sim)
        tg = _time_to_ground_ballistic(float(k0["obj_z"]), float(k0["v_obj"][2]))
        done = False
        info = {}
        max_open = o0
        while not done:
            a = agent.act(obs, deterministic=True, update_norm=False)
            obs, _, term, trunc, info = env.step(a)
            max_open = max(max_open, float(sample_kin(env.sim)["opening"]))
            done = term or trunc
        opened = bool(max_open >= 0.02)
        fc = bool(info.get("first_contact"))
        bil = bool(info.get("bilateral_contact"))
        cap = bool(info.get("capture"))
        rec = bool(info.get("recoverable"))
        st = bool(info.get("stable_recatch"))
        lift = bool(info.get("lift_success"))
        surv = bool(info.get("survival_12s"))
        if not opened:
            stage = "failed_opening"
        elif not fc:
            stage = "opened_but_missed"
        elif not bil:
            stage = "fc_without_bilateral"
        elif not cap:
            stage = "bilateral_without_capture"
        elif not st:
            stage = "capture_without_stable"
        elif not lift:
            stage = "stable_without_lift"
        elif not surv:
            stage = "lift_without_survival"
        else:
            stage = "full_success"
        rows.append({
            "ic_id": e.get("ic_id"),
            "opened": opened,
            "first_contact": fc,
            "bilateral_contact": bil,
            "capture": cap,
            "recoverable": rec,
            "stable": st,
            "lift": lift,
            "survival": surv,
            "failure_stage": stage,
            "opening0": o0,
            "max_opening": max_open,
            "t_ground0": None if tg is None else float(tg),
            "t_first_contact": info.get("t_first_contact"),
            "t_capture": info.get("t_capture"),
        })

    def rate(k):
        return float(np.mean([r[k] for r in rows])) if rows else None

    stages = {}
    for r in rows:
        stages[r["failure_stage"]] = stages.get(r["failure_stage"], 0) + 1
    n_fc = sum(1 for r in rows if r["first_contact"]) or 1
    n_cap = sum(1 for r in rows if r["capture"]) or 1
    n_st = sum(1 for r in rows if r["stable"]) or 1
    return {
        "n": len(rows),
        "opened": rate("opened"),
        "first_contact": rate("first_contact"),
        "bilateral_contact": rate("bilateral_contact"),
        "capture": rate("capture"),
        "recoverable": rate("recoverable"),
        "stable": rate("stable"),
        "lift": rate("lift"),
        "survival": rate("survival"),
        "p_capture_given_fc": sum(1 for r in rows if r["capture"]) / n_fc,
        "p_stable_given_capture": sum(1 for r in rows if r["capture"] and r["stable"]) / n_cap,
        "p_survival_given_stable": sum(1 for r in rows if r["stable"] and r["survival"]) / n_st,
        "failure_stages": stages,
        "rows": rows,
    }


def train(
    *,
    total_steps: int = MAIN_STEPS,
    seed: int = SEED,
    resume: Path | None = None,
    clear_replay: bool = True,
) -> dict:
    R8_OUT.mkdir(parents=True, exist_ok=True)
    R8_CKPT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    analytic_kind = "c2"
    diag = R6_OUT / "analytic_diag.json"
    if diag.is_file():
        analytic_kind = json.loads(diag.read_text()).get("frozen_analytic", analytic_kind)

    L0 = pickle.loads((R8_CURR / "L0_train.pkl").read_bytes())
    L1 = pickle.loads((R8_CURR / "L1_train.pkl").read_bytes())
    L2 = pickle.loads((R8_CURR / "L2_train.pkl").read_bytes())
    # Prefer legal-finger physical donors
    phys_pool = [e for e in L2 if e.get("legal_fingers", True)]
    if len(phys_pool) < max(16, len(L2) // 4):
        phys_pool = list(L2)
    staged_pool = list(L0) + list(L1)
    openable_dev = pickle.loads((R8_CURR / "openable_dev.pkl").read_bytes())
    phys_dev = pickle.loads((R8_CURR / "phys_dev.pkl").read_bytes())

    train_env = make_env(train_mode=True, run_survival=False, analytic_kind=analytic_kind)
    eval_env = make_env(train_mode=False, run_survival=False, analytic_kind=analytic_kind)
    # For matched R7-protocol phys_dev (soft-penetrated), also keep a legalize eval env
    from experiments.recatch.r7_open_audit.env import InterceptEnvR7
    eval_env_r7proto = InterceptEnvR7(
        make_ground_sim()[0], train_mode=False, run_survival=False,
        analytic_kind=analytic_kind, grip_map=GRIP_MAP, tau_open=TAU_OPEN,
        legalize_fingers=True,
    )

    cfg = SACConfig(
        obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, lr=LR,
        batch_size=BATCH, buffer_size=BUFFER_SIZE, start_steps=0,
    )
    agent = SACAgent(cfg, device=device)
    resume_path = Path(resume) if resume else Path(R7_CKPT)
    blob = torch.load(resume_path, map_location=device, weights_only=False)
    v = validate_resume(blob)
    (R8_OUT / "resume_validate.json").write_text(json.dumps(v, indent=1))
    if not v["ok"]:
        raise RuntimeError(f"R7 checkpoint incomplete for resume: {v}")
    agent.load(str(resume_path), load_optim=True, load_replay=not clear_replay)
    if clear_replay:
        agent.buf = ReplayBuffer(OBS_DIM, 7, BUFFER_SIZE)
        # Contaminated: R7 transitions used legalized ICs; R8 does not clip qpos.
    start_step = int(agent.env_steps)
    if start_step < RESUME_STEPS:
        # Prefer declared 100k if checkpoint says so
        start_step = max(start_step, RESUME_STEPS)
        agent.env_steps = start_step

    best = {
        "phys_capture": -1.0, "phys_recoverable": -1.0,
        "step": start_step, "open_capture": -1.0,
    }
    curve = []
    tracker = SamplingTracker()
    meta_path = R8_OUT / "train_seed20.json"
    if meta_path.is_file():
        prev = json.loads(meta_path.read_text())
        curve = list(prev.get("curve") or [])
        if prev.get("best"):
            best = dict(prev["best"])
        # Drop duplicate eval rows at/after resume point; will re-eval start_step once.
        curve = [r for r in curve if int(r.get("step") or -1) < int(start_step)]
    t0 = time.time()
    stagnate = 0

    entry = mixture_sample_r8(start_step, rng, phys_pool=phys_pool, staged_pool=staged_pool)
    obs, _ = train_env.reset(entry)
    ep_tr = 0
    print(json.dumps({
        "resume_from": str(resume_path),
        "start_step": start_step,
        "replay_n": int(agent.buf.n),
        "clear_replay": clear_replay,
        "prior_curve_steps": [r.get("step") for r in curve],
        "best": best,
    }), flush=True)

    def maybe_eval(step: int):
        nonlocal best, stagnate
        m_open = eval_panel(eval_env, agent, openable_dev)
        # Primary: R7-protocol on frozen phys_dev (fair vs R7 numbers)
        m_phys_r7proto = _failure_panel(eval_env_r7proto, agent, phys_dev)
        # Secondary: raw restore (R8 protocol) on same roots
        m_phys_raw = _failure_panel(eval_env, agent, phys_dev)
        row = {
            "step": step,
            "phys_frac_target": phys_frac_for_step(step),
            "openable_dev": m_open,
            "phys_dev_r7_protocol": {k: m_phys_r7proto[k] for k in m_phys_r7proto if k != "rows"},
            "phys_dev_raw_protocol": {k: m_phys_raw[k] for k in m_phys_raw if k != "rows"},
            "sampling": tracker.summary(),
            "wall_s": time.time() - t0,
        }
        curve.append(row)
        phys_cap = float(m_phys_r7proto.get("capture") or 0.0)
        phys_rec = float(m_phys_r7proto.get("recoverable") or 0.0)
        score = phys_cap + 0.5 * phys_rec
        best_score = float(best.get("phys_capture") or 0) + 0.5 * float(best.get("phys_recoverable") or 0)
        improved = score > best_score + 1e-9
        if improved or step == start_step:
            best = {
                "phys_capture": phys_cap,
                "phys_recoverable": phys_rec,
                "open_capture": float(m_open.get("capture") or 0),
                "step": step,
            }
            agent.save(str(R8_CKPT / "r8_seed20_best.pt"), full=True, include_replay=True)
            stagnate = 0
        else:
            stagnate += 1
        agent.save(str(R8_CKPT / "r8_seed20_last.pt"), full=True, include_replay=True)
        (R8_OUT / "train_seed20.json").write_text(json.dumps({
            "curve": curve, "best": best, "seed": seed,
            "total_steps": total_steps, "start_step": start_step,
            "clear_replay": clear_replay, "grip_map": GRIP_MAP,
            "legalize_fingers": LEGALIZE_FINGERS, "analytic_kind": analytic_kind,
            "resume_validate": v, "sampling": tracker.summary(),
        }, indent=1, default=str))
        print(json.dumps({
            "step": step,
            "phys_cap_r7proto": phys_cap,
            "phys_rec_r7proto": phys_rec,
            "phys_cap_raw": m_phys_raw.get("capture"),
            "open_cap": m_open.get("capture"),
            "stages": m_phys_r7proto.get("failure_stages"),
            "phys_frac": phys_frac_for_step(step),
            "synth_ep": tracker.summary().get("synthetic_episode_frac"),
        }), flush=True)
        return improved

    maybe_eval(start_step)
    step = start_step
    # No random warmup — continue policy updates immediately if buffer empty, collect first
    while step < total_steps:
        if agent.buf.n < BATCH:
            a = agent.act(obs, deterministic=False, update_norm=True)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, info = train_env.step(a)
        agent.buf.add(obs, a, r, nobs, done_for_bootstrap(term, trunc))
        ep_tr += 1
        step += 1
        agent.env_steps = step
        if agent.buf.n >= BATCH:
            agent.update()
        obs = nobs
        if term or trunc:
            tracker.add_episode(entry, ep_tr)
            entry = mixture_sample_r8(step, rng, phys_pool=phys_pool, staged_pool=staged_pool)
            obs, _ = train_env.reset(entry)
            ep_tr = 0
        if step in EVAL_STEPS or step == total_steps:
            maybe_eval(step)
            # Early stop if persistent stagnation after 150k
            if step >= 150_000 and stagnate >= 3:
                print(json.dumps({"early_stop": True, "step": step, "stagnate": stagnate}), flush=True)
                break

    out = {
        "best": best, "steps": step, "wall_s": time.time() - t0,
        "sampling": tracker.summary(), "clear_replay": clear_replay,
    }
    (R8_OUT / "train_seed20.json").write_text(json.dumps({
        "curve": curve, **out, "seed": seed, "total_steps": total_steps,
        "resume_validate": v, "legalize_fingers": LEGALIZE_FINGERS,
    }, indent=1, default=str))
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=MAIN_STEPS)
    p.add_argument("--resume", type=str, default=str(R7_CKPT))
    p.add_argument("--keep-replay", action="store_true")
    args = p.parse_args()
    train(total_steps=args.steps, resume=Path(args.resume), clear_replay=not args.keep_replay)
