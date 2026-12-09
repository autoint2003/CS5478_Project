"""Part E — Conditional recovery-only SAC fine-tune (bounded budget)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c2_stabilize_sac.bank_expand import load_train_bank, split_dev_from_train  # noqa: E402
from experiments.precision.c2_stabilize_sac.env_stab import StabilizeEnv  # noqa: E402
from experiments.precision.c2_stabilize_sac.sac import SACAgent, SACConfig  # noqa: E402
from experiments.precision.c21_recovery_handoff.paths import C21_CKPT, C21_OUT, SEED22_CKPT  # noqa: E402


def should_train(eval_summary: dict) -> dict:
    """Train only if recovery-only C beats full B and is promising but below native/analytic live targets."""
    live = eval_summary.get("live_integrated") or {}
    dev = eval_summary.get("train_side_dev_primary") or {}

    def surv(block, arm):
        b = block.get(arm) or {}
        # prefer conditional
        c = b.get("conditional_on_recatch") or {}
        if c.get("n_recatch"):
            return c.get("survival_12s_rate")
        u = b.get("unconditional") or {}
        return u.get("survival_12s_rate")

    c_live = surv(live, "C")
    b_live = surv(live, "B")
    a_live = surv(live, "A")
    o_live = surv(live, "O")
    c_dev = surv(dev, "C")
    b_dev = surv(dev, "B")

    promising = (
        c_live is not None and b_live is not None and c_live >= b_live - 1e-9
        and (c_live > (a_live or 0) + 1e-9 or c_live > (o_live or 0) + 1e-9)
    )
    insufficient = promising and (c_live or 0) < 0.5  # still room to improve
    # Also require C not worse than B on train-side primary survival
    not_worse_dev = (c_dev is None or b_dev is None or c_dev + 1e-9 >= b_dev)
    do = bool(promising and insufficient and not_worse_dev)
    return {
        "train": do,
        "c_live": c_live,
        "b_live": b_live,
        "a_live": a_live,
        "o_live": o_live,
        "c_dev": c_dev,
        "b_dev": b_dev,
        "reason": (
            "recovery-only promising vs B and better than A/O on live but surv<0.5"
            if do else
            "skip: frozen ablation insufficiently promising or already saturated / not better than B"
        ),
    }


def train_recovery_only(*, steps: int = 50_000, seed: int = 22):
    """Fine-tune from seed22 with early episode truncation at stable handoff (+ nominal lift reward)."""
    from experiments.precision.c21_recovery_handoff.controllers import run_from_first_contact

    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = SACAgent(SACConfig(), device=device)
    agent.load(str(SEED22_CKPT))
    agent.rng = np.random.default_rng(seed)

    entries = load_train_bank()
    train_e, dev_e = split_dev_from_train(entries, frac=0.2, seed=42)
    primary = [e for e in train_e if (e.get("meta") or {}).get("phase") in ("first_bilateral", "early_unstable")]
    if not primary:
        primary = train_e

    sim, _ = make_ground_sim()
    env = StabilizeEnv(sim, primary, residual=True, rng=np.random.default_rng(seed),
                       phase_weights={"first_bilateral": 0.5, "early_unstable": 0.5,
                                      "stable_recatch": 0.0, "pre_lift": 0.0})
    # Training: truncate when stable (handoff) — use env but stop when mem.stable
    curve = []
    obs, info = env.reset(seed=seed)
    C21_CKPT.mkdir(parents=True, exist_ok=True)
    best = -1.0
    best_path = C21_CKPT / f"recovery_only_seed{seed}_best.pt"

    for t in range(1, steps + 1):
        if t < 500:
            a = env.action_space.sample().astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False, update_norm=True)
        nobs, r, term, trunc, last = env.step(a)
        # Extra terminal if stable handoff: run nominal lift continuation for physical outcome
        done = term or trunc
        if env._mem is not None and env._mem.stable and not done:
            # Handoff: disable residual, finish with analytic lift inside a short continuation
            env.residual = False
            for _ in range(200):
                nobs, r2, term, trunc, last = env.step(np.zeros(7, np.float32))
                r += r2
                if term or trunc:
                    done = True
                    break
            env.residual = True
            done = True
            # Terminal bonus only if lift+proxy survival
            if last.get("lift_success") and last.get("survival_proxy_0p5s"):
                r += 3.0
            elif last.get("lift_success"):
                r += 1.0
            else:
                r -= 1.0
        agent.buf.add(obs, a, r, nobs, float(done))
        obs = nobs
        if t >= 500:
            agent.update()
        if done:
            obs, info = env.reset()
        if t % 10000 == 0 or t == steps:
            # Dev eval via arm C
            from experiments.precision.c21_recovery_handoff.evaluate import _agg

            rows = []
            for e in [x for x in dev_e if (x.get("meta") or {}).get("phase") in ("first_bilateral", "early_unstable")][:20]:
                rows.append(run_from_first_contact(sim, e, arm_id="C", agent=agent))
            stats = _agg(rows)
            curve.append({"step": t, "dev_primary": stats})
            print(json.dumps({"seed": seed, "step": t, "dev": stats}), flush=True)
            score = (stats.get("survival_12s_rate") or 0) + 0.5 * (stats.get("lift_success_rate") or 0)
            if score >= best:
                best = score
                agent.save(best_path)
            # Early stop if not improving vs first checkpoint window
            if t >= 30000 and len(curve) >= 3:
                if (curve[-1]["dev_primary"].get("survival_12s_rate") or 0) + 1e-9 < (
                    curve[0]["dev_primary"].get("survival_12s_rate") or 0
                ):
                    print("early_stop_no_improve", flush=True)
                    break

    out = {"seed": seed, "steps": t, "curve": curve, "best_ckpt": str(best_path), "best_score": best}
    (C21_OUT / "train_recovery.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    summary_path = C21_OUT / "eval_summary.json"
    if not summary_path.is_file():
        print("missing eval_summary; run evaluate first")
        sys.exit(1)
    decision = should_train(json.loads(summary_path.read_text()))
    (C21_OUT / "train_decision.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps(decision, indent=1))
    if decision["train"]:
        train_recovery_only(steps=int(sys.argv[1]) if len(sys.argv) > 1 else 50_000)
    else:
        print("no training")
