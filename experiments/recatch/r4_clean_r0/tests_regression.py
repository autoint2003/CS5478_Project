"""Critical R4 regression checks. Exit 1 if any critical check fails."""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from data_generation.oracles.plan_c.future_trajectory import sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.reward import EVT_LIFT, EVT_SURVIVAL, step_reward
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r0_direct_rl.train import eval_panel, make_eval_env
from experiments.recatch.r3_large_physical.generate import choose_detach_snap, post_loss_flight_s
from experiments.recatch.r3_large_physical.paths import R3_RAW
from experiments.recatch.r4_clean_r0.contracts import (
    detach_consistent,
    done_for_bootstrap,
    phase_levels,
    scores_comparable,
)
from experiments.recatch.r4_clean_r0.curriculum import build, load_level, mixture_sample
from experiments.recatch.r4_clean_r0.paths import R0_CKPT, R4_CURR, R4_OUT


def _fp(env: DirectRecatchEnv) -> dict:
    d = env.sim.data
    return {
        "qpos": np.array(d.qpos, float).copy(),
        "qvel": np.array(d.qvel, float).copy(),
        "ctrl": np.array(d.ctrl, float).copy(),
        "time": float(d.time),
        "steps": int(env.steps),
        "t_ep": float(env.t_ep),
        "prev_a": np.array(env.prev_a, float).copy(),
        "had_detach": bool(env.had_detach),
        "stable": bool(env.stable),
        "prev_phi": float(env.prev_phi),
    }


def _same(a, b) -> bool:
    for k in a:
        if isinstance(a[k], np.ndarray):
            if not np.allclose(a[k], b[k]):
                return False
        elif a[k] != b[k]:
            return False
    return True


def check_eval_isolation(entry) -> dict:
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    twin_sim, _ = make_ground_sim()
    twin = DirectRecatchEnv(twin_sim, run_survival=False, short_hold_proxy=True)
    agent = SACAgent(SACConfig(obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, start_steps=0), device="cpu")
    rng = np.random.default_rng(1)
    obs, _ = env.reset(entry)
    twin.reset(entry)
    buf_n = agent.buf.n
    norm_n = float(agent.obs_norm.count)
    for _ in range(3):
        a = rng.uniform(-1, 1, size=7).astype(np.float32)
        obs, _, term, trunc, _ = env.step(a)
        twin.step(a)
        if term or trunc:
            break
    rng_state = rng.bit_generator.state
    before = _fp(env)
    obs_before = obs.copy()
    eval_env = make_eval_env(env)
    eval_panel(env, agent, [entry], deterministic=True, eval_env=eval_env)
    ok_state = _same(before, _fp(env))
    ok_obs = np.allclose(obs_before, env.observe())
    ok_rng = rng.bit_generator.state == rng_state
    ok_buf = agent.buf.n == buf_n
    ok_norm = float(agent.obs_norm.count) == norm_n
    a = rng.uniform(-1, 1, size=7).astype(np.float32)
    nobs, r, term, trunc, _ = env.step(a)
    nobs_t, r_t, term_t, trunc_t, _ = twin.step(a)
    ok_next = np.allclose(nobs, nobs_t) and abs(r - r_t) < 1e-8 and term == term_t and trunc == trunc_t
    return {
        "pass": bool(ok_state and ok_obs and ok_rng and ok_buf and ok_norm and ok_next),
        "state": ok_state, "obs": ok_obs, "rng": ok_rng, "replay": ok_buf, "obs_norm": ok_norm, "next": ok_next,
    }


def check_replay_and_timeout(entry) -> dict:
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, max_steps=4, run_survival=False, short_hold_proxy=True)
    agent = SACAgent(SACConfig(obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, buffer_size=100, start_steps=0), device="cpu")
    obs, _ = env.reset(entry)
    saw_timeout = False
    for _ in range(6):
        a = np.zeros(7, np.float32)
        nobs, r, term, trunc, info = env.step(a)
        if not np.allclose(nobs, env.observe()):
            return {"pass": False, "reason": "nobs_mismatch"}
        agent.buf.add(obs, a, r, nobs, done_for_bootstrap(term, trunc))
        if trunc and not term:
            saw_timeout = info.get("term") == "TIMEOUT"
            if done_for_bootstrap(term, trunc) != 0.0:
                return {"pass": False, "reason": "timeout_bootstrapped_as_terminal"}
            break
        obs = nobs
        if term:
            break
    # continuation bonuses are terminal and not bootstrapped
    kwargs = dict(prev_phi=0.0, prev_a=np.zeros(7), a=np.zeros(7), info={})
    base = step_reward(env.sim, events={}, **kwargs)
    both = step_reward(env.sim, events={"lift_success": True, "survival_12s": True}, **kwargs)
    return {
        "pass": bool(saw_timeout and done_for_bootstrap(True, False) == 1.0 and abs((both - base) - (EVT_LIFT + EVT_SURVIVAL)) < 1e-6),
        "saw_timeout": saw_timeout,
        "handoff_done": done_for_bootstrap(True, False),
        "continuation_bonus": float(both - base),
        "historical_replay": _historical_replay(),
    }


def _historical_replay() -> dict:
    if not R0_CKPT.is_file():
        return {"rate": None, "reason": "frozen R0 checkpoint missing"}
    blob = torch.load(R0_CKPT, map_location="cpu", weights_only=False)
    if not blob.get("replay"):
        return {
            "rate": None,
            "reason": "frozen R0 checkpoint has no replay; contamination rate not measurable",
        }
    return {"rate": None, "reason": "replay present but transitions are not paired with pre-step snapshots"}


def check_donors_and_detach() -> dict:
    meta = build()
    overlaps = meta["donor_overlaps"]
    overlap_ok = all(len(v) == 0 for v in overlaps.values())
    levels_ok = all(meta["levels_reachable"].values())
    # L1-L3 may be empty after physical filter; reachable means the sampler can still advance
    # only if that level has train rows. Critical: L0 train nonempty and no donor overlap.
    l0 = load_level("L0", "train")
    phys = [e for e in l0 if not e.get("synthetic")]
    bad = [e for e in phys if not e.get("detach_ok")]
    # R3 snap contract on a few stored roots
    import pickle
    roots = sorted(R3_RAW.glob("r3_*__root.pkl"))[:8]
    r3_bad = []
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    for p in roots:
        blob = pickle.loads(p.read_bytes())
        if blob.get("snap_kind") != "D":
            r3_bad.append("not_D")
            continue
        ev = blob.get("events") or {}
        flight = post_loss_flight_s(ev.get("first_ground_drop_t"), ev.get("first_sustained_loss_t"))
        if blob.get("airborne_s") is not None and flight is not None and abs(float(blob["airborne_s"]) - flight) > 1e-6:
            r3_bad.append("flight_vs_impact")
        env.reset({"snap": blob["snap"], "force_detached": True})
        from data_generation.oracles.plan_c.future_trajectory import pad_bilateral
        pb = pad_bilateral(env.sim)
        k = sample_kin(env.sim)
        ok, reason = detach_consistent(
            bilateral=bool(pb["bilateral"]), any_pad=bool(pb["any_pad"]),
            obj_z=float(k["obj_z"]), v_obj=k["v_obj"], force_detached=True,
        )
        if not ok:
            r3_bad.append(reason)
    # sampling stays inside the phase
    rng = np.random.default_rng(0)
    counts = {lv: 0 for lv in ("L0", "L1", "L2", "L3")}
    for _ in range(400):
        e = mixture_sample(rng, phase="L0")
        lv = e.get("level") or e.get("orig_level")
        counts[lv] = counts.get(lv, 0) + 1
        if lv not in phase_levels("L0"):
            return {"pass": False, "reason": "L0 sampled harder level", "meta_overlaps": overlaps}
    coll_train = set(meta["collision_donors"]) & set(meta["train_donors"])
    return {
        "pass": bool(overlap_ok and levels_ok and l0 and not bad and not r3_bad and not coll_train and counts["L0"] == 400),
        "overlap_ok": overlap_ok,
        "n_l0_train": len(l0),
        "n_l0_physical": len(phys),
        "bad_physical": len(bad),
        "r3_bad": r3_bad[:8],
        "l0_sample_counts": counts,
        "levels_reachable": meta["levels_reachable"],
        "physical_dropped": meta["physical_dropped_inconsistent"],
        "scores_separated": (not scores_comparable(False, True)) and scores_comparable(True, True),
    }


def check_resume_save() -> dict:
    cfg = SACConfig(obs_dim=OBS_DIM, act_dim=7, gamma=GAMMA, buffer_size=1000, batch_size=8, start_steps=0)
    agent = SACAgent(cfg, device="cpu")
    rng = np.random.default_rng(0)
    for _ in range(10):
        o = rng.normal(size=OBS_DIM).astype(np.float32)
        a = rng.normal(size=7).astype(np.float32)
        agent.buf.add(o, a, 0.1, o, 0.0)
    agent.update()
    path = R4_OUT / "_tmp_resume.pt"
    R4_OUT.mkdir(parents=True, exist_ok=True)
    agent.save(path, full=True, include_replay=True)
    other = SACAgent(cfg, device="cpu")
    blob = other.load(str(path), load_optim=True, load_replay=True)
    ok = other.buf.n == 10 and blob.get("pi_opt") is not None and blob.get("replay") is not None
    path.unlink(missing_ok=True)
    return {"pass": bool(ok), "buffer_n": other.buf.n}


def check_snap_selector() -> dict:
    snaps = {"A": {"id": "impact"}, "D": {"id": "detach"}, "E": {"id": "late"}}
    snap, kind = choose_detach_snap(snaps)
    no_a, kind_e = choose_detach_snap({"A": 1, "E": 2})
    return {
        "pass": bool(kind == "D" and snap["id"] == "detach" and kind_e == "E" and post_loss_flight_s(1.0, 0.2) == 0.8),
        "ignored_impact": "A" not in ("D", kind),
    }


def main() -> int:
    R4_OUT.mkdir(parents=True, exist_ok=True)
    # Need one real entry. Build curriculum first inside donor check, then isolation.
    donors = check_donors_and_detach()
    entry = load_level("L0", "train")[0]
    report = {
        "eval_isolation": check_eval_isolation(entry),
        "replay_timeout": check_replay_and_timeout(entry),
        "donors_detach_sampling": donors,
        "resume_save": check_resume_save(),
        "snap_selector": check_snap_selector(),
        "curriculum_meta": str(R4_CURR / "meta.json"),
    }
    critical = [
        report["eval_isolation"]["pass"],
        report["replay_timeout"]["pass"],
        report["donors_detach_sampling"]["pass"],
        report["resume_save"]["pass"],
        report["snap_selector"]["pass"],
    ]
    report["critical_pass"] = all(critical)
    (R4_OUT / "regression.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str), flush=True)
    return 0 if report["critical_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
