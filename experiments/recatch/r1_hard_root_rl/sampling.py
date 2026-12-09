"""Part D — Adaptive hard-root training distribution (train donors only)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.precision.c0_standalone_recatch.panel import load_roots
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r1_hard_root_rl.paths import HARD_EST_ROLLS, R0_FROZEN, R1_POOLS, R1_OUT


def _unique_by_donor(entries: list[dict]) -> list[dict]:
    by = {}
    for e in entries:
        d = e.get("donor", e["ic_id"])
        if d not in by:
            by[d] = e
        elif by[d].get("synthetic") and not e.get("synthetic"):
            by[d] = e
    return list(by.values())


def expand_physical_train_roots(*, exclude: set[str], n_extra: int = 80, seed: int = 4242) -> list[dict]:
    sealed = set(SEALED_P64_C_TAGS) | set(exclude)
    roots = [r for r in load_roots(limit=None, seed=seed) if r["ic_id"] not in sealed]
    rng = np.random.default_rng(seed)
    # Prefer non-expert; preserve shuffle within each preference class (stable sort).
    rng.shuffle(roots)
    roots = sorted(roots, key=lambda r: (r.get("was_accepted_expert", False),))
    out = []
    for r in roots:
        if len(out) >= n_extra:
            break
        if r["ic_id"] in sealed:
            continue
        out.append({
            "ic_id": r["ic_id"],
            "donor": r["ic_id"],
            "snap": r["snap"],
            "ref": r["ref"],
            "level": "physical_expand",
            "features": None,
            "synthetic": False,
            "force_detached": False,
            "source": "physical_collision_expand",
            "was_accepted_expert": bool(r.get("was_accepted_expert")),
        })
        sealed.add(r["ic_id"])
    return out


def estimate_success(env, agent, entry, *, n_rolls: int, rng: np.random.Generator) -> dict:
    """Bounded stochastic difficulty estimate.

    Uses lift_success under short-hold proxy as a fast stand-in for survival
    probability (full 12s is reserved for continue/eval). Bucket labels remain
    easy / learnable_hard / unsolved; zero successes ≠ physical infeasibility.
    """
    succ = []
    for i in range(n_rolls):
        obs, _ = env.reset(entry)
        done = False
        info = {}
        while not done:
            a = agent.act(obs, deterministic=False, update_norm=False)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        # Prefer survival if present; else lift/stable proxy
        if info.get("survival_12s") is not None and env.run_survival:
            succ.append(float(bool(info.get("survival_12s"))))
        else:
            succ.append(float(bool(info.get("lift_success") or info.get("stable_recatch"))))
    p = float(np.mean(succ))
    if p >= 0.75:
        bucket = "easy"
    elif p > 0.0:
        bucket = "learnable_hard"
    else:
        bucket = "unsolved"
    return {"p_surv": p, "bucket": bucket, "n_rolls": n_rolls, "metric": "lift_proxy_or_survival"}


def build_adaptive_pools(*, n_rolls: int = HARD_EST_ROLLS) -> dict[str, Any]:
    R1_POOLS.mkdir(parents=True, exist_ok=True)
    # CPU inference to avoid contending with GPU training jobs.
    device = "cpu"
    blob = torch.load(R0_FROZEN, map_location=device, weights_only=False)
    agent = SACAgent(SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA), device=device)
    agent.load(str(R0_FROZEN), load_optim=False)

    # Base train curriculum + collision
    base = []
    for lv in ("L0", "L1", "L2", "L3"):
        base.extend(load_split(lv, "train"))
    base.extend(load_collision())
    base = _unique_by_donor(base)
    exclude = {e["donor"] for e in base}
    # also exclude curriculum all splits + regression later handled in eval
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            exclude |= {e.get("donor", e["ic_id"]) for e in load_split(lv, sp)}

    expanded = expand_physical_train_roots(exclude=exclude, n_extra=40, seed=4242)
    pool = base + expanded

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    rng = np.random.default_rng(20)

    estimates = []
    for i, e in enumerate(pool):
        est = estimate_success(env, agent, e, n_rolls=n_rolls, rng=rng)
        row = {**e, **est}
        # drop heavy snap from JSON summary later
        estimates.append(row)
        if (i + 1) % 15 == 0:
            print(json.dumps({"est": i + 1, "n": len(pool), "bucket": est["bucket"], "p": est["p_surv"]}), flush=True)

    easy = [e for e in estimates if e["bucket"] == "easy"]
    hard = [e for e in estimates if e["bucket"] == "learnable_hard"]
    unsolved = [e for e in estimates if e["bucket"] == "unsolved"]
    mastered = [e for e in estimates if e.get("synthetic") or e["bucket"] == "easy"]
    # unselected = non-expert physical
    unselected = [e for e in estimates if not e.get("was_accepted_expert") and not e.get("synthetic")]

    summary = {
        "n_pool": len(estimates),
        "n_expanded": len(expanded),
        "n_easy": len(easy),
        "n_learnable_hard": len(hard),
        "n_unsolved": len(unsolved),
        "n_unselected": len(unselected),
        "mixture_target": {"hard": 0.50, "unselected": 0.30, "mastered_curriculum": 0.20},
        "note": "Zero successes ≠ physical infeasibility; stochastic rolls only.",
    }
    (R1_POOLS / "estimates.pkl").write_bytes(pickle.dumps(estimates))
    (R1_POOLS / "summary.json").write_text(json.dumps(summary, indent=1))
    # compact list without snaps for metrics
    compact = [{
        "ic_id": e["ic_id"], "donor": e["donor"], "bucket": e["bucket"], "p_surv": e["p_surv"],
        "synthetic": bool(e.get("synthetic")), "source": e.get("source"),
        "was_accepted_expert": bool(e.get("was_accepted_expert")),
    } for e in estimates]
    (R1_OUT / "sampling_distribution.json").write_text(json.dumps({"summary": summary, "roots": compact}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return {"summary": summary, "estimates": estimates}


class AdaptiveSampler:
    def __init__(self, estimates: list[dict], *, rng: np.random.Generator, mode: str = "adaptive"):
        self.rng = rng
        self.mode = mode  # adaptive | original
        self.estimates = estimates
        self.min_prob = 0.02 / max(len(estimates), 1)
        self._rebuild()

    def _rebuild(self):
        hard = [e for e in self.estimates if e["bucket"] in ("learnable_hard", "unsolved")]
        # prioritize intermittent (learnable_hard) but keep unsolved
        learn = [e for e in hard if e["bucket"] == "learnable_hard"]
        unsol = [e for e in hard if e["bucket"] == "unsolved"]
        unselected = [e for e in self.estimates if not e.get("was_accepted_expert") and not e.get("synthetic")]
        mastered = [e for e in self.estimates if e["bucket"] == "easy" or e.get("synthetic")]
        self.buckets = {
            "hard": learn + unsol if (learn or unsol) else hard,
            "hard_learn": learn or hard,
            "hard_unsol": unsol or hard,
            "unselected": unselected or self.estimates,
            "mastered": mastered or self.estimates,
            "all": self.estimates,
        }

    def update_from_outcome(self, entry: dict, survival: bool):
        # EMA update on matching donor
        d = entry.get("donor", entry["ic_id"])
        for e in self.estimates:
            if e.get("donor", e["ic_id"]) == d:
                p = 0.7 * float(e.get("p_surv", 0.0)) + 0.3 * float(survival)
                e["p_surv"] = p
                if p >= 0.75:
                    e["bucket"] = "easy"
                elif p > 0:
                    e["bucket"] = "learnable_hard"
                else:
                    e["bucket"] = "unsolved"
                break
        self._rebuild()

    def sample(self) -> dict:
        if self.mode == "original":
            # recreate R0 mixture_sample distribution over curriculum train only
            from experiments.recatch.r0_direct_rl.curriculum import mixture_sample
            return mixture_sample(self.rng, phase="L3")
        # 50% hard (70% learnable / 30% unsolved within), 30% unselected, 20% mastered
        u = float(self.rng.random())
        if u < 0.50:
            if float(self.rng.random()) < 0.70 and self.buckets["hard_learn"]:
                pool = self.buckets["hard_learn"]
            else:
                pool = self.buckets["hard_unsol"] or self.buckets["hard"]
        elif u < 0.80:
            pool = self.buckets["unselected"]
        else:
            pool = self.buckets["mastered"]
        # epsilon mix toward all roots
        if float(self.rng.random()) < 0.05:
            pool = self.buckets["all"]
        return pool[int(self.rng.integers(0, len(pool)))]


def load_estimates() -> list[dict]:
    p = R1_POOLS / "estimates.pkl"
    if not p.is_file():
        return []
    return pickle.loads(p.read_bytes())


if __name__ == "__main__":
    build_adaptive_pools()
