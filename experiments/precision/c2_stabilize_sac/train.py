"""Part F — SAC residual training (smoke then ~100k steps / seed)."""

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
from experiments.precision.c2_stabilize_sac.bank_expand import (  # noqa: E402
    load_train_bank,
    split_dev_from_train,
)
from experiments.precision.c2_stabilize_sac.env_stab import StabilizeEnv  # noqa: E402
from experiments.precision.c2_stabilize_sac.paths import (  # noqa: E402
    C2_CKPT,
    C2_OUT,
    C2_TMP,
    SEEDS,
    SMOKE_STEPS,
    TRAIN_STEPS,
)
from experiments.precision.c2_stabilize_sac.sac import SACAgent, SACConfig  # noqa: E402


def eval_policy(env: StabilizeEnv, agent: SACAgent | None, entries: list[dict], *, n: int = 40) -> dict:
    """Snapshot-level eval on provided entries (analytic if agent is None)."""
    from collections import defaultdict

    by_phase = defaultdict(list)
    primary = []
    rng = np.random.default_rng(0)
    # sample up to n, prioritize primary phases
    pool = list(entries)
    rng.shuffle(pool)
    prim = [e for e in pool if (e.get("meta") or {}).get("phase") in ("first_bilateral", "early_unstable")]
    prim_ids = {id(e) for e in prim}
    rest = [e for e in pool if id(e) not in prim_ids]
    use = (prim + rest)[:n]
    for e in use:
        obs, info = env.reset(options={"entry": e})
        done = False
        ep_r = 0.0
        last = {}
        while not done:
            if agent is None or not env.residual:
                a = np.zeros(7, np.float32)  # residual zero → pure analytic when residual=True
            else:
                a = agent.act(obs, deterministic=True, update_norm=False)
            if agent is None:
                # force analytic-only env
                pass
            obs, r, term, trunc, last = env.step(a)
            ep_r += r
            done = term or trunc
        row = {
            "phase": info.get("phase"),
            "ic_id": info.get("ic_id"),
            "event_id": info.get("event_id"),
            "stable": bool(last.get("stable") or last.get("term") in ("LIFT_OK", "HOLD_DROP")),
            "lift_success": bool(last.get("lift_success") or last.get("term") == "LIFT_OK"),
            "survival_12s": bool(last.get("survival_12s")),
            "term": last.get("term"),
            "return": ep_r,
            "residual_norm": last.get("residual_norm"),
            "sat_frac": last.get("sat_frac"),
            "v_rel": last.get("v_rel"),
            "w_rel": last.get("w_rel"),
            "fn": last.get("fn"),
        }
        by_phase[row["phase"]].append(row)
        if row["phase"] in ("first_bilateral", "early_unstable"):
            primary.append(row)

    def agg(rows):
        if not rows:
            return {"n": 0}
        return {
            "n": len(rows),
            "stable_rate": float(np.mean([r["stable"] for r in rows])),
            "lift_rate": float(np.mean([r["lift_success"] for r in rows])),
            "survival_rate": float(np.mean([r["survival_12s"] for r in rows])),
            "return_mean": float(np.mean([r["return"] for r in rows])),
            "drop_stabilize": float(np.mean([r["term"] in ("DROP", "LOST_GRASP") for r in rows])),
            "hold_drop": float(np.mean([r["term"] == "HOLD_DROP" for r in rows])),
        }

    return {
        "primary": agg(primary),
        "by_phase": {k: agg(v) for k, v in by_phase.items()},
        "all": agg(primary + [r for rows in by_phase.values() for r in rows if r not in primary]),
    }


def train_seed(
    seed: int,
    train_entries: list,
    dev_entries: list,
    *,
    total_steps: int,
    device: str,
    tag: str,
) -> dict:
    sim, _ = make_ground_sim()
    env = StabilizeEnv(sim, train_entries, residual=True, rng=np.random.default_rng(seed))
    eval_env_b = StabilizeEnv(sim, dev_entries, residual=True, rng=np.random.default_rng(seed + 1))
    eval_env_a = StabilizeEnv(sim, dev_entries, residual=True, rng=np.random.default_rng(seed + 1))

    cfg = SACConfig(start_steps=min(1000, total_steps // 5))
    agent = SACAgent(cfg, device=device)
    agent.rng = np.random.default_rng(seed)

    curve = []
    obs, _ = env.reset(seed=seed)
    ep_ret = 0.0
    ep_len = 0
    best_primary_surv = -1.0
    best_path = C2_CKPT / f"seed{seed}_{tag}_best.pt"
    last_path = C2_CKPT / f"seed{seed}_{tag}_last.pt"
    C2_CKPT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for t in range(1, total_steps + 1):
        if t < cfg.start_steps:
            a = env.action_space.sample().astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, info = env.step(a)
        done = term or trunc
        agent.buf.add(obs, a, r, nobs, float(done))
        obs = nobs
        ep_ret += r
        ep_len += 1
        if t >= cfg.start_steps:
            for _ in range(cfg.updates_per_step):
                agent.update()
        if done:
            obs, _ = env.reset()
            ep_ret = 0.0
            ep_len = 0
        if t % 10000 == 0 or t == total_steps or (total_steps <= 3000 and t % 2000 == 0):
            eval_env_a._eval_survival = True
            eval_env_b._eval_survival = True
            eval_env_a.residual = False
            a_stats = eval_policy(eval_env_a, None, dev_entries, n=16)
            eval_env_b.residual = True
            b_stats = eval_policy(eval_env_b, agent, dev_entries, n=16)
            row = {
                "step": t,
                "A_primary": a_stats["primary"],
                "B_primary": b_stats["primary"],
                "wall_s": time.time() - t0,
            }
            curve.append(row)
            print(json.dumps({"seed": seed, **row}), flush=True)
            surv = b_stats["primary"].get("survival_rate") or 0.0
            lift = b_stats["primary"].get("lift_rate") or 0.0
            score = surv + 0.5 * lift
            if score >= best_primary_surv:
                best_primary_surv = score
                agent.save(best_path)
            agent.save(last_path)

    return {
        "seed": seed,
        "steps": total_steps,
        "curve": curve,
        "best_ckpt": str(best_path).replace("\\", "/"),
        "last_ckpt": str(last_path).replace("\\", "/"),
        "best_primary_score": best_primary_surv,
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"  # smoke | train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    entries = load_train_bank()
    train_e, dev_e = split_dev_from_train(entries, frac=0.2, seed=42)
    C2_TMP.mkdir(parents=True, exist_ok=True)
    (C2_TMP / "dev_split_ics.json").write_text(json.dumps({
        "train_ics": sorted({(e.get("meta") or {}).get("ic_id") for e in train_e}),
        "dev_ics": sorted({(e.get("meta") or {}).get("ic_id") for e in dev_e}),
        "n_train_snap": len(train_e),
        "n_dev_snap": len(dev_e),
    }, indent=1))
    steps = SMOKE_STEPS if mode == "smoke" else TRAIN_STEPS
    tag = mode
    results = []
    seeds = SEEDS if mode != "smoke" else (20,)
    for seed in seeds:
        results.append(train_seed(seed, train_e, dev_e, total_steps=steps, device=device, tag=tag))
    out = C2_OUT / f"train_{tag}.json"
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out)
