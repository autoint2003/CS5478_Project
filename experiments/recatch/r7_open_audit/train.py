"""R7 SAC: same architecture/hparams/curriculum as R6; grip map is the experimental variable."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r6_intercept.contracts import done_for_bootstrap
from experiments.recatch.r6_intercept.curriculum import SamplingTracker, load_split, mixture_sample
from experiments.recatch.r7_open_audit.env import InterceptEnvR7
from experiments.recatch.r7_open_audit.paths import (
    BATCH,
    BUFFER_SIZE,
    EVAL_STEPS,
    GAMMA,
    GRIP_MAP,
    LEGALIZE_FINGERS,
    LR,
    MAIN_STEPS,
    PROBE_STEPS,
    R6_CURR,
    R6_OUT,
    R7_CKPT,
    R7_OUT,
    SEED,
    SMOKE_STEPS,
    START_STEPS,
    TAU_OPEN,
)


def make_env(*, train_mode: bool, run_survival: bool, analytic_kind: str) -> InterceptEnvR7:
    sim, _ = make_ground_sim()
    return InterceptEnvR7(
        sim,
        train_mode=train_mode,
        run_survival=run_survival,
        analytic_kind=analytic_kind,
        grip_map=GRIP_MAP,
        tau_open=TAU_OPEN,
        legalize_fingers=LEGALIZE_FINGERS,
    )


def eval_panel(env: InterceptEnvR7, agent: SACAgent, entries: list[dict]) -> dict:
    if not entries:
        return {"n": 0}
    rows = []
    for e in entries:
        obs, _ = env.reset(e)
        done = False
        info = {}
        while not done:
            a = agent.act(obs, deterministic=True, update_norm=False)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        rows.append({
            "ic_id": e.get("ic_id"),
            "synthetic": bool(e.get("synthetic")),
            "first_contact": bool(info.get("first_contact")),
            "bilateral_contact": bool(info.get("bilateral_contact")),
            "capture": bool(info.get("capture")),
            "recoverable": bool(info.get("recoverable")),
            "stable": bool(info.get("stable_recatch")),
            "lift": bool(info.get("lift_success")),
            "survival": bool(info.get("survival_12s")),
            "failure_stage": info.get("failure_stage"),
            "term": info.get("term"),
        })

    def rate(k):
        return float(np.mean([r[k] for r in rows]))

    n_fc = sum(1 for r in rows if r["first_contact"]) or 1
    n_cap = sum(1 for r in rows if r["capture"]) or 1
    n_st = sum(1 for r in rows if r["stable"]) or 1
    return {
        "n": len(rows),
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
        "failure_stages": {
            k: int(sum(1 for r in rows if r.get("failure_stage") == k))
            for k in sorted({r.get("failure_stage") for r in rows if r.get("failure_stage")})
        },
    }


def _advance_phase(phase: str, metrics: dict) -> str:
    cap = float(metrics.get("capture") or 0.0)
    rec = float(metrics.get("recoverable") or 0.0)
    if phase == "L0" and (cap >= 0.25 or rec >= 0.10):
        return "L1"
    if phase == "L1" and (cap >= 0.15 or rec >= 0.05):
        return "L2"
    return phase


def train(
    *,
    total_steps: int = MAIN_STEPS,
    seed: int = SEED,
    analytic_kind: str = "c2",
    resume: Path | None = None,
) -> dict:
    R7_OUT.mkdir(parents=True, exist_ok=True)
    R7_CKPT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    diag = R6_OUT / "analytic_diag.json"
    if diag.is_file():
        analytic_kind = json.loads(diag.read_text()).get("frozen_analytic", analytic_kind)

    pools = {
        "L0": load_split("L0", "train"),
        "L1": load_split("L1", "train"),
        "L2": load_split("L2", "train"),
    }
    openable_dev = pickle.loads((R6_CURR / "openable_dev.pkl").read_bytes())
    phys_dev = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())

    train_env = make_env(train_mode=True, run_survival=False, analytic_kind=analytic_kind)
    eval_env = make_env(train_mode=False, run_survival=True, analytic_kind=analytic_kind)

    cfg = SACConfig(
        obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, lr=LR,
        batch_size=BATCH, buffer_size=BUFFER_SIZE, start_steps=START_STEPS,
    )
    agent = SACAgent(cfg, device=device)
    start_step = 0
    phase = "L0"
    best = {"capture": -1.0, "recoverable": -1.0, "phys_capture": -1.0, "step": -1}
    curve = []
    tracker = SamplingTracker()

    if resume and Path(resume).is_file():
        blob = agent.load(str(resume), load_optim=True, load_replay=True)
        start_step = int(blob.get("env_steps") or blob.get("train_steps") or 0)
        meta_path = R7_OUT / "train_seed20.json"
        if meta_path.is_file():
            prev = json.loads(meta_path.read_text())
            phase = prev.get("phase", phase)
            best = prev.get("best", best)
            curve = prev.get("curve", [])

    t0 = time.time()
    entry = mixture_sample(phase, rng, pools)
    obs, _ = train_env.reset(entry)
    ep_transitions = 0

    def maybe_eval(step: int):
        nonlocal best, phase
        # Never run 12s survival inside the training loop (R6 hung on this).
        # Matched survival eval is deferred to evaluate.py.
        eval_env.run_survival = False
        m_open = eval_panel(eval_env, agent, openable_dev)
        m_phys = eval_panel(eval_env, agent, phys_dev)
        row = {
            "step": step,
            "phase": phase,
            "openable_dev": m_open,
            "phys_dev": m_phys,
            "sampling": tracker.summary(),
            "wall_s": time.time() - t0,
        }
        curve.append(row)
        # Primary selection: genuine Strict-D physical capture / recoverable
        phys_cap = float(m_phys.get("capture") or 0.0)
        phys_rec = float(m_phys.get("recoverable") or 0.0)
        open_cap = float(m_open.get("capture") or 0.0)
        open_rec = float(m_open.get("recoverable") or 0.0)
        score = phys_cap + 0.5 * phys_rec + 0.15 * open_cap + 0.05 * open_rec
        best_score = (
            float(best.get("phys_capture") or 0)
            + 0.5 * float(best.get("recoverable") or 0)
            + 0.15 * float(best.get("capture") or 0)
        )
        if score >= best_score:
            best = {
                "capture": open_cap,
                "recoverable": phys_rec,
                "phys_capture": phys_cap,
                "step": step,
            }
            agent.save(str(R7_CKPT / "r7_seed20_best.pt"), full=True, include_replay=True)
        agent.save(str(R7_CKPT / "r7_seed20_last.pt"), full=True, include_replay=True)
        phase = _advance_phase(phase, m_open)
        (R7_OUT / "train_seed20.json").write_text(json.dumps({
            "curve": curve, "best": best, "phase": phase,
            "analytic_kind": analytic_kind, "sampling": tracker.summary(),
            "total_steps": total_steps, "seed": seed,
            "grip_map": GRIP_MAP, "tau_open": TAU_OPEN,
            "legalize_fingers": LEGALIZE_FINGERS,
            "physical_model_changed": False,
        }, indent=1))
        print(json.dumps({
            "step": step, "phase": phase,
            "cap": m_open.get("capture"), "rec": m_open.get("recoverable"),
            "phys_cap": m_phys.get("capture"), "phys_rec": m_phys.get("recoverable"),
        }), flush=True)

    if start_step == 0:
        maybe_eval(0)

    step = start_step
    while step < total_steps:
        if step < START_STEPS:
            a = rng.uniform(-1, 1, size=7).astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, info = train_env.step(a)
        done_boot = done_for_bootstrap(term, trunc)
        agent.buf.add(obs, a, r, nobs, done_boot)
        ep_transitions += 1
        step += 1
        agent.env_steps = step
        if step >= START_STEPS:
            agent.update()
        obs = nobs
        if term or trunc:
            tracker.add_episode(entry, ep_transitions)
            entry = mixture_sample(phase, rng, pools)
            obs, _ = train_env.reset(entry)
            ep_transitions = 0
        if step in EVAL_STEPS or step == total_steps:
            maybe_eval(step)

    out = {
        "best": best, "phase": phase, "steps": step,
        "wall_s": time.time() - t0, "sampling": tracker.summary(),
        "analytic_kind": analytic_kind, "grip_map": GRIP_MAP, "tau_open": TAU_OPEN,
    }
    (R7_OUT / "train_seed20.json").write_text(json.dumps({
        "curve": curve, **out, "seed": seed, "total_steps": total_steps,
        "legalize_fingers": LEGALIZE_FINGERS, "physical_model_changed": False,
    }, indent=1))
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=MAIN_STEPS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--resume", type=str, default="")
    args = p.parse_args()
    steps = SMOKE_STEPS if args.smoke else (PROBE_STEPS if args.probe else args.steps)
    train(total_steps=steps, resume=Path(args.resume) if args.resume else None)
