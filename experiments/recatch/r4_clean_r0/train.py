"""R4-A / R4-B clean SAC. Random init. Separate eval env. Full checkpoint."""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import BATCH, BUFFER_SIZE, GAMMA, LR, START_STEPS
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r0_direct_rl.train import eval_panel, make_eval_env
from experiments.recatch.r4_clean_r0.contracts import done_for_bootstrap, phase_levels, scores_comparable
from experiments.recatch.r4_clean_r0.curriculum import load_collision_dev, load_level, mixture_sample
from experiments.recatch.r4_clean_r0.paths import R4_CKPT, R4_OUT


EVAL_STEPS = {5_000, 10_000, 20_000, 40_000, 70_000, 100_000}


def _panel(level: str, *, synthetic: bool | None, n: int = 8) -> list[dict]:
    rows = load_level(level, "dev")
    if synthetic is not None:
        rows = [e for e in rows if bool(e.get("synthetic")) == synthetic]
    return rows[:n]


def train(*, arm: str = "A", seed: int = 20, budget: int = 40_000, device: str | None = None, resume: bool = False) -> dict:
    assert arm in ("A", "B")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    R4_OUT.mkdir(parents=True, exist_ok=True)
    R4_CKPT.mkdir(parents=True, exist_ok=True)
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    eval_env = make_eval_env(env)
    cfg = SACConfig(
        obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, lr=LR,
        batch_size=BATCH, buffer_size=BUFFER_SIZE, start_steps=START_STEPS,
    )
    agent = SACAgent(cfg, device=device)
    agent.rng = np.random.default_rng(seed)
    rng = agent.rng

    if arm == "B":
        from experiments.recatch.r4_clean_r0.curriculum_b import (
            build as build_b,
            load_collision_dev_b,
            load_level_b,
            load_phys_dev_b,
            mixture_sample_b,
        )
        if not (R4_OUT / "curriculum_b" / "meta.json").is_file():
            build_b()
        sample_fn = mixture_sample_b
        panels = {
            "synth_L0": [e for e in load_level_b("L0", "dev") if e.get("synthetic")][:6],
            "phys_L0": [e for e in load_phys_dev_b() if (e.get("level") or "L0") == "L0"][:8],
            "phys_dev": load_phys_dev_b()[:32],
            "collision_dev": [e for e in load_collision_dev_b() if not e.get("synthetic")][:8],
        }
    else:
        sample_fn = mixture_sample
        panels = {
            "synth_L0": _panel("L0", synthetic=True),
            "phys_L0": _panel("L0", synthetic=False),
            "phys_dev": (
                _panel("L0", synthetic=False, n=4)
                + _panel("L1", synthetic=False, n=4)
                + _panel("L2", synthetic=False, n=4)
                + _panel("L3", synthetic=False, n=4)
            ),
            "collision_dev": [e for e in load_collision_dev() if not e.get("synthetic")][:8],
        }
    curve = []
    best_proxy = -1.0
    best_surv = -1.0
    phase = "L0"
    step = ep = 0
    obs = None
    last = {}
    visited = set()
    synth_n = phys_n = 0
    t0 = time.time()
    survival_on = False
    tag = f"r4{arm}_seed{seed}"
    print(json.dumps({
        "arm": arm, "seed": seed, "budget": budget, "device": device,
        "init": "random", "panels": {k: len(v) for k, v in panels.items()},
    }), flush=True)

    def _eval(step_i: int):
        nonlocal best_proxy, best_surv, survival_on, phase
        # Training always uses short-hold. Full 12s survival is eval/selection only.
        use_surv = step_i >= 40_000
        survival_on = use_surv
        row = {"step": step_i, "phase": phase, "ep": ep, "survival_on": use_surv, "panels": {}}
        for name, entries in panels.items():
            if not entries:
                row["panels"][name] = {"n": 0}
                continue
            # Synthetic monitoring stays on short-hold. Physical panels use full
            # survival once the schedule enables comparable survival scores.
            if name == "synth_L0" or not use_surv:
                env.run_survival = False
                env.short_hold_proxy = True
            else:
                env.run_survival = True
                env.short_hold_proxy = False
            ev = eval_panel(env, agent, entries, eval_env=eval_env)
            row["panels"][name] = {k: ev.get(k) for k in (
                "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
            )}
        env.run_survival = False
        env.short_hold_proxy = True
        phys = row["panels"].get("phys_dev") or {}
        if not phys.get("n"):
            # Original R0 dev split has no held-out strict-detach states.
            # Collision-start dev is the nonempty donor-disjoint physical panel.
            phys = row["panels"].get("collision_dev") or {}
            row["selection_panel"] = "collision_dev"
        else:
            row["selection_panel"] = "phys_dev"
        if use_surv:
            score = float(phys.get("survival_12s") or 0)
            if scores_comparable(True, True) and score > best_surv:
                best_surv = score
                agent.save(R4_CKPT / f"{tag}_best_survival.pt", full=True, include_replay=True)
        else:
            score = 0.5 * float(phys.get("stable_recatch") or 0) + 0.25 * float(phys.get("airborne_recatch") or 0)
            if score > best_proxy:
                best_proxy = score
                agent.save(R4_CKPT / f"{tag}_best_proxy.pt", full=True, include_replay=True)
        row["score_survival"] = None if not use_surv else float(phys.get("survival_12s") or 0)
        row["score_proxy"] = None if use_surv else score
        row["sampling"] = {
            "synth": synth_n, "physical": phys_n,
            "synth_frac": synth_n / max(synth_n + phys_n, 1),
            "unique_donors": len(visited),
        }
        row["losses"] = last
        row["diag"] = {
            "first_contact_rate": diag["contact"] / max(diag["episodes"], 1),
            "sat_frac": diag["sat"] / max(diag["sat_n"], 1),
            "vrel_at_contact_mean": (diag["vrel"] / diag["vrel_n"]) if diag["vrel_n"] else None,
            "episodes": diag["episodes"],
        }
        row["wall_s"] = time.time() - t0
        row["buffer_n"] = agent.buf.n
        curve.append(row)
        print(json.dumps(row, default=str), flush=True)
        agent.save(R4_CKPT / f"{tag}_last.pt", full=True, include_replay=True)
        # Level-specific gate: physical/collision panel of the current phase.
        gate = row["panels"].get("phys_L0") if phase == "L0" else row["panels"].get("phys_dev")
        if not (gate or {}).get("n"):
            gate = row["panels"].get("collision_dev")
        air = float((gate or {}).get("airborne_recatch") or 0)
        st = float((gate or {}).get("stable_recatch") or 0)
        if phase == "L0" and step_i >= 80_000 and air >= 0.5 and st >= 0.3:
            phase = "L1"
            print(json.dumps({"curriculum": "advance", "to": "L1", "step": step_i}), flush=True)
        elif phase == "L1" and air >= 0.45 and st >= 0.3:
            phase = "L2"
            print(json.dumps({"curriculum": "advance", "to": "L2", "step": step_i}), flush=True)
        elif phase == "L2" and st >= 0.25:
            phase = "L3"
            print(json.dumps({"curriculum": "advance", "to": "L3", "step": step_i}), flush=True)

    diag = {"contact": 0, "episodes": 0, "sat": 0.0, "sat_n": 0, "vrel": 0.0, "vrel_n": 0}
    tag_last = R4_CKPT / f"{tag}_last.pt"
    prev_json = R4_OUT / f"train_{arm}_seed{seed}.json"
    if resume and tag_last.is_file() and prev_json.is_file():
        agent.load(str(tag_last), load_optim=True, load_replay=True)
        old = json.loads(prev_json.read_text())
        curve = list(old.get("curve") or [])
        # Prefer checkpoint env_steps when a later mid-run eval saved last.pt
        # before the final JSON was rewritten.
        step = max(int(old.get("steps") or 0), int(agent.env_steps or 0))
        if curve:
            step = max(step, int(curve[-1].get("step") or 0))
            # Deduplicate any trailing duplicate step rows after a killed resume.
            kept = []
            seen = set()
            for row in curve:
                s = int(row.get("step") or -1)
                if s in seen:
                    continue
                seen.add(s)
                kept.append(row)
            curve = kept
        phase = str(old.get("phase_final") or "L0")
        if curve:
            phase = str(curve[-1].get("phase") or phase)
        best_proxy = float(old.get("best_proxy") or -1)
        best_surv = float(old.get("best_survival") or -1)
        if curve:
            for row in curve:
                if row.get("score_survival") is not None:
                    best_surv = max(best_surv, float(row["score_survival"]))
                if row.get("score_proxy") is not None:
                    best_proxy = max(best_proxy, float(row["score_proxy"]))
        sampling = (curve[-1].get("sampling") if curve else None) or old.get("sampling") or {}
        synth_n = int(sampling.get("synth") or 0)
        phys_n = int(sampling.get("physical") or 0)
        print(json.dumps({"resume": True, "from_step": step, "phase": phase, "best_surv": best_surv}), flush=True)
    else:
        _eval(0)
    while step < budget:
        if obs is None:
            entry = sample_fn(rng, phase=phase)
            obs, _ = env.reset(entry)
            ep += 1
            lv = entry.get("level") or entry.get("orig_level")
            if lv not in phase_levels(phase):
                raise RuntimeError(f"phase {phase} sampled {lv}")
            visited.add(entry.get("donor"))
            if entry.get("synthetic"):
                synth_n += 1
            else:
                phys_n += 1
        if step < cfg.start_steps:
            a = rng.uniform(-1, 1, size=7).astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, info = env.step(a)
        if not np.allclose(nobs, env.observe()):
            raise RuntimeError("stored next-obs disagrees with env.observe()")
        agent.buf.add(obs, a, r, nobs, done_for_bootstrap(term, trunc))
        agent.env_steps += 1
        diag["sat"] += float(np.mean(np.abs(a) >= 0.999))
        diag["sat_n"] += 1
        if step >= cfg.start_steps and agent.buf.n >= cfg.batch_size:
            for _ in range(cfg.updates_per_step):
                last = agent.update() or last
        obs = nobs
        step += 1
        if term or trunc:
            diag["episodes"] += 1
            if info.get("t_first_contact") is not None:
                diag["contact"] += 1
            if info.get("v_rel_at_contact") is not None:
                diag["vrel"] += float(info["v_rel_at_contact"])
                diag["vrel_n"] += 1
            obs = None
        if step in EVAL_STEPS or step == budget:
            _eval(step)

    result = {
        "arm": arm,
        "seed": seed,
        "init_from_r0": False,
        "steps": step,
        "phase_final": phase,
        "best_proxy": best_proxy,
        "best_survival": best_surv,
        "curve": curve,
        "sampling": {"synth": synth_n, "physical": phys_n, "unique_donors": len(visited)},
        "wall_s": time.time() - t0,
        "sim_note": "wall_s includes env steps and eval; not a pure physics-second counter",
    }
    (R4_OUT / f"train_{arm}_seed{seed}.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({"wrote": f"train_{arm}_seed{seed}.json", "steps": step, "best_surv": best_surv}), flush=True)
    return result


if __name__ == "__main__":
    arm, seed, budget = "A", 20, 40_000
    for a in sys.argv[1:]:
        if a.startswith("--arm="):
            arm = a.split("=")[1].upper()
        elif a.startswith("--seed="):
            seed = int(a.split("=")[1])
        elif a.startswith("--budget="):
            budget = int(a.split("=")[1])
    train(arm=arm, seed=seed, budget=budget, resume="--resume" in sys.argv)
