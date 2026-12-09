"""Parts D–F — Matched A/B/C/D (+ optional E) conservative fine-tuning."""

from __future__ import annotations

import copy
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
from experiments.recatch.r0_direct_rl.paths import BATCH, BUFFER_SIZE, GAMMA, LR, START_STEPS  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import Actor, SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r0_direct_rl.train import eval_panel, make_eval_env  # noqa: E402
from experiments.recatch.r2_conservative_ft.donors import load_partition  # noqa: E402
from experiments.recatch.r2_conservative_ft.paths import (  # noqa: E402
    ACTOR_LR_CONSERVATIVE,
    ANCHOR_COEF,
    EVAL_EVERY,
    R2_CKPT,
    R2_FROZEN,
    R2_OUT,
    R2_REPLAY,
    TRAIN_EXTEND,
    TRAIN_STEPS,
)


def _load_replay_copy() -> dict:
    return pickle.loads((R2_REPLAY / "replay.pkl").read_bytes())


def _make_agent(*, arm: str, device: str) -> SACAgent:
    blob = torch.load(R2_FROZEN, map_location=device, weights_only=False)
    actor_lr = ACTOR_LR_CONSERVATIVE if arm in ("D", "E") else LR
    critic_lr = LR
    cfg = SACConfig(
        obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)),
        act_dim=7,
        gamma=GAMMA,
        lr=LR,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        batch_size=BATCH,
        buffer_size=max(BUFFER_SIZE, 300_000),
        start_steps=0 if arm in ("C", "D", "E") else min(START_STEPS, 2000),
        freeze_obs_norm=True,
        anchor_coef=ANCHOR_COEF if arm == "E" else 0.0,
    )
    agent = SACAgent(cfg, device=device)
    agent.load(str(R2_FROZEN), load_optim=False, load_replay=False)
    # fresh optimizers always (matched)
    agent.pi_opt = torch.optim.Adam(agent.actor.parameters(), lr=actor_lr)
    agent.q_opt = torch.optim.Adam(agent.critic.parameters(), lr=critic_lr)
    agent.alpha_opt = torch.optim.Adam([agent.log_alpha], lr=LR)
    agent.freeze_obs_norm = True
    agent.rng = np.random.default_rng(20)  # identical RNG seed at init for all arms

    if arm in ("C", "D", "E"):
        data = _load_replay_copy()
        agent.load_replay_arrays(data["obs"], data["act"], data["rew"], data["nobs"], data["done"])
    else:
        agent.buf = type(agent.buf)(cfg.obs_dim, cfg.act_dim, cfg.buffer_size)

    if arm == "E":
        # freeze copy of initial actor for anchoring
        ref = Actor(cfg.obs_dim, cfg.act_dim).to(device)
        ref.load_state_dict(copy.deepcopy(agent.actor.state_dict()))
        for p in ref.parameters():
            p.requires_grad_(False)
        agent.anchor_actor = ref
    return agent


def _sample_train(pool: list[dict], rng: np.random.Generator, dev_donors: set[str]) -> dict:
    cand = [e for e in pool if e.get("donor", e["ic_id"]) not in dev_donors]
    if not cand:
        cand = pool
    # fixed mixture: 50% physical, 30% any, 20% synthetic if present
    phys = [e for e in cand if not e.get("synthetic")]
    synth = [e for e in cand if e.get("synthetic")]
    u = float(rng.random())
    if u < 0.50 and phys:
        return phys[int(rng.integers(0, len(phys)))]
    if u < 0.80:
        return cand[int(rng.integers(0, len(cand)))]
    if synth:
        return synth[int(rng.integers(0, len(synth)))]
    return cand[int(rng.integers(0, len(cand)))]


def policy_drift(agent: SACAgent, ref: SACAgent, states: list[np.ndarray]) -> dict:
    if not states:
        return {"n": 0}
    diffs = []
    with torch.no_grad():
        for o in states:
            a = agent.act(o, deterministic=True, update_norm=False)
            b = ref.act(o, deterministic=True, update_norm=False)
            diffs.append(float(np.linalg.norm(a - b)))
            # distributional: compare mu via forward
    return {
        "n": len(diffs),
        "det_l2_mean": float(np.mean(diffs)),
        "det_l2_max": float(np.max(diffs)),
    }


def collect_ref_states(env, agent, entries, *, max_per=4) -> dict[str, list]:
    """Collect raw obs buckets under frozen R0 for drift monitoring."""
    buckets = {"pre_contact": [], "success_contact": [], "unstable_contact": [], "near_handoff": []}
    for e in entries[:12]:
        obs, _ = env.reset(e)
        done = False
        info = {}
        hist = []
        while not done:
            hist.append(obs.copy())
            a = agent.act(obs, deterministic=True, update_norm=False)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        if not hist:
            continue
        buckets["pre_contact"].append(hist[0])
        mid = hist[len(hist) // 2]
        if info.get("stable_recatch"):
            buckets["near_handoff"].append(hist[-1])
            buckets["success_contact"].append(mid)
        elif info.get("airborne_recatch"):
            buckets["unstable_contact"].append(mid)
        else:
            buckets["pre_contact"].append(mid)
    for k in buckets:
        buckets[k] = buckets[k][:max_per]
    return buckets


def sat_frac(actions: list[np.ndarray]) -> float:
    if not actions:
        return 0.0
    return float(np.mean([np.mean(np.abs(a) >= 0.999) for a in actions]))


def train_arm(*, arm: str, steps: int = TRAIN_STEPS, allow_extend: bool = True) -> dict:
    assert arm in ("B", "C", "D", "E")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R2_CKPT.mkdir(parents=True, exist_ok=True)
    part = load_partition()
    train_pool = part["train_pool"]
    phys_dev = part["phys_dev"]
    dev_donors = part["dev_donors"]

    agent = _make_agent(arm=arm, device=device)
    ref = _make_agent(arm="B", device=device)  # frozen-behavior twin for drift (no train)
    # re-load frozen into ref and never update
    ref.load(str(R2_FROZEN), load_optim=False, load_replay=False)
    ref.freeze_obs_norm = True

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    eval_env = make_eval_env(env)
    # build ref states + successful panel via frozen ref (on eval_env — leave train env clean)
    buckets = collect_ref_states(eval_env, ref, [e for e in train_pool if not e.get("synthetic")][:16])
    if agent.cfg.anchor_coef > 0 and buckets.get("success_contact"):
        agent.anchor_obs = np.stack(buckets["success_contact"] + buckets.get("near_handoff", []))
    elif agent.cfg.anchor_coef > 0:
        # Fall back to near-handoff / pre-contact so anchor_coef is not silently inert.
        fallback = (buckets.get("near_handoff") or []) + (buckets.get("pre_contact") or [])
        if fallback:
            agent.anchor_obs = np.stack(fallback)

    # Identify successful R0 refs for forgetting monitor
    succ_refs = []
    for e in [x for x in train_pool if not x.get("synthetic")][:24]:
        obs, _ = eval_env.reset(e)
        done = False
        info = {}
        while not done:
            a = ref.act(obs, deterministic=True, update_norm=False)
            obs, _, term, trunc, info = eval_env.step(a)
            done = term or trunc
        if info.get("survival_12s"):
            succ_refs.append(e)
        if len(succ_refs) >= 12:
            break

    rng = agent.rng
    curve = []
    # step 0 = frozen R0 eligible
    ev0 = eval_panel(env, ref, phys_dev, eval_env=eval_env)
    row0 = {
        "arm": arm, "step": 0, "checkpoint": "frozen_R0",
        "phys_dev": {k: ev0.get(k) for k in (
            "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
        )},
        "score_primary_surv": float(ev0.get("survival_12s") or 0),
    }
    # conditionals
    rows = ev0.get("rows") or []
    rec = [r for r in rows if r.get("airborne_recatch")]
    st = [r for r in rows if r.get("stable_recatch")]
    row0["surv_given_recatch"] = float(np.mean([r["survival_12s"] for r in rec])) if rec else None
    row0["surv_given_stable"] = float(np.mean([r["survival_12s"] for r in st])) if st else None
    row0["lift_to_surv"] = (
        float(np.mean([r["survival_12s"] for r in rows if r.get("lift_success")]))
        if any(r.get("lift_success") for r in rows) else None
    )
    curve.append(row0)
    frozen_rows = {r["ic_id"]: r for r in (ev0.get("rows") or [])}

    best_score = float(row0["score_primary_surv"])
    best_path = R2_CKPT / f"r2_{arm}_best.pt"
    best_is_frozen = True
    # save frozen as candidate
    ref.save(best_path, full=True, include_replay=False)
    last_path = R2_CKPT / f"r2_{arm}_last.pt"

    t0 = time.time()
    step = 0
    ep = 0
    last_info: dict = {}
    obs = None
    survival_sim_s = 0.0
    max_steps = steps
    degrading = False

    print(json.dumps({
        "arm": arm, "steps": steps, "device": device,
        "start_steps": agent.cfg.start_steps,
        "actor_lr": agent.cfg.actor_lr, "critic_lr": agent.cfg.critic_lr,
        "buffer_n0": agent.buf.n, "freeze_obs_norm": True,
        "n_phys_dev": len(phys_dev), "n_succ_refs": len(succ_refs),
        "disclosure": (
            "C/D/E start with reconstructed replay (updates from step 0); "
            "B starts empty: uniform actions until start_steps with NO gradient updates "
            "(matched to R1 cold-start fill); afterwards policy acts. "
            "Not exact restoration of original R0 training."
        ),
        "mixture": "0.50_physical / 0.30_any / 0.20_synthetic",
    }, default=str), flush=True)

    while step < max_steps:
        if obs is None:
            entry = _sample_train(train_pool, rng, dev_donors)
            obs, _ = env.reset(entry)
            ep += 1
            ep_actions = []
        if arm == "B" and step < agent.cfg.start_steps:
            a = rng.uniform(-1, 1, size=7).astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=False)  # norm frozen
        ep_actions.append(a)
        nobs, r, term, trunc, info = env.step(a)
        agent.buf.add(obs, a, r, nobs, float(term))
        agent.env_steps += 1
        # No updates during B's uniform warmup (avoid off-policy critic on random acts only).
        if not (arm == "B" and step < agent.cfg.start_steps):
            if agent.buf.n >= agent.cfg.batch_size:
                for _ in range(agent.cfg.updates_per_step):
                    last_info = agent.update() or last_info
        obs = nobs
        step += 1
        if term or trunc:
            if info.get("survival_12s") is not None:
                survival_sim_s += 12.0
            obs = None

        if step % EVAL_EVERY == 0 or step == max_steps:
            ev = eval_panel(env, agent, phys_dev, eval_env=eval_env)
            rows = ev.get("rows") or []
            rec = [r for r in rows if r.get("airborne_recatch")]
            st = [r for r in rows if r.get("stable_recatch")]
            score = float(ev.get("survival_12s") or 0)
            drift = {k: policy_drift(agent, ref, buckets.get(k) or []) for k in buckets}
            # forgetting on succ refs
            forget = eval_panel(env, agent, succ_refs, eval_env=eval_env) if succ_refs else {"n": 0}
            # paired vs step0 frozen on phys_dev
            cur_rows = {r["ic_id"]: r for r in rows}
            rescue = reg = 0
            for k in set(frozen_rows) & set(cur_rows):
                a_ok = bool(frozen_rows[k].get("survival_12s"))
                b_ok = bool(cur_rows[k].get("survival_12s"))
                if b_ok and not a_ok:
                    rescue += 1
                elif a_ok and not b_ok:
                    reg += 1
            row = {
                "arm": arm, "step": step, "ep": ep,
                "phys_dev": {k: ev.get(k) for k in (
                    "n", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s"
                )},
                "surv_given_recatch": float(np.mean([r["survival_12s"] for r in rec])) if rec else None,
                "surv_given_stable": float(np.mean([r["survival_12s"] for r in st])) if st else None,
                "lift_to_surv": (
                    float(np.mean([r["survival_12s"] for r in rows if r.get("lift_success")]))
                    if any(r.get("lift_success") for r in rows) else None
                ),
                "score_primary_surv": score,
                "losses": last_info,
                "drift": drift,
                "forget_succ_refs": {k: forget.get(k) for k in (
                    "n", "airborne_recatch", "stable_recatch", "survival_12s"
                )},
                "paired_vs_frozen_phys_dev": {"rescue": rescue, "regression": reg},
                "sat_frac": sat_frac(ep_actions),
                "wall_s": time.time() - t0,
                "buffer_n": agent.buf.n,
                "survival_sim_cost_s": survival_sim_s,
            }
            curve.append(row)
            print(json.dumps(row, default=str), flush=True)
            agent.save(last_path, full=True, include_replay=True)
            # select only if >= frozen R0
            if score > best_score + 1e-9:
                best_score = score
                best_is_frozen = False
                agent.save(best_path, full=True, include_replay=True)
            elif score >= float(row0["score_primary_surv"]) - 1e-12 and score >= best_score - 1e-12:
                # tie with frozen: keep frozen preferred
                if not best_is_frozen and score > best_score:
                    best_score = score
                    agent.save(best_path, full=True, include_replay=True)

            # extend D only if improving vs frozen
            if allow_extend and arm == "D" and step >= TRAIN_STEPS and step < TRAIN_EXTEND:
                if score >= float(row0["score_primary_surv"]) and score + 1e-6 >= best_score - 0.02:
                    max_steps = min(TRAIN_EXTEND, max_steps + EVAL_EVERY * 2)
                else:
                    degrading = True
                    print(json.dumps({"extend": False, "reason": "not_improving"}), flush=True)
                    break
            if arm != "D" and step >= TRAIN_STEPS:
                # do not extend B/C if worse than frozen
                if score < float(row0["score_primary_surv"]) - 0.02:
                    degrading = True

    # If never beat frozen, ensure best is frozen weights
    if best_is_frozen or best_score <= float(row0["score_primary_surv"]) + 1e-12:
        ref.save(best_path, full=True, include_replay=False)
        best_is_frozen = True
        best_score = float(row0["score_primary_surv"])

    result = {
        "arm": arm,
        "steps": step,
        "best_score": best_score,
        "best_is_frozen_R0": best_is_frozen,
        "best_ckpt": str(best_path).replace("\\", "/"),
        "curve": curve,
        "wall_s": time.time() - t0,
        "survival_sim_cost_s": survival_sim_s,
        "degrading": degrading,
        "start_steps": agent.cfg.start_steps,
        "actor_lr": agent.cfg.actor_lr,
        "critic_lr": agent.cfg.critic_lr,
        "buffer_n_init": 0 if arm == "B" else len(_load_replay_copy()["obs"]),
    }
    (R2_OUT / f"continue_{arm}.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({
        "wrote": f"continue_{arm}.json", "steps": step, "best": best_score,
        "best_is_frozen": best_is_frozen,
    }), flush=True)
    return result


def arm_a() -> dict:
    R2_OUT.mkdir(parents=True, exist_ok=True)
    out = {"arm": "A", "training": False, "checkpoint": str(R2_FROZEN).replace("\\", "/")}
    (R2_OUT / "continue_A.json").write_text(json.dumps(out, indent=1))
    # also copy as selected default
    R2_CKPT.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(R2_FROZEN, R2_CKPT / "r2_selected.pt")
    return out


if __name__ == "__main__":
    arm = "B"
    for a in sys.argv[1:]:
        if a.startswith("--arm="):
            arm = a.split("=")[1].upper()
    if arm == "A":
        arm_a()
    else:
        train_arm(arm=arm)
