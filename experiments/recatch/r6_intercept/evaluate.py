"""Matched evaluation: frozen P / R0 / R6 on identical Strict Snap D donors."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r6_intercept.env import InterceptEnv
from experiments.recatch.r6_intercept.paths import R0_CKPT, R6_CKPT, R6_CURR, R6_OUT
from experiments.recatch.r6_intercept.train import eval_panel


def _load_agent(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(path), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True
    return agent


def _run_legacy_r0(env: DirectRecatchEnv, agent, entries) -> dict:
    rows = []
    for e in entries:
        obs, _ = env.reset({**e, "force_detached": True})
        done = False
        info = {}
        while not done:
            a = agent.act(obs, deterministic=True, update_norm=False)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        rows.append({
            "ic_id": e.get("ic_id"),
            "first_contact": info.get("t_first_contact") is not None,
            "bilateral_contact": bool(info.get("airborne_recatch") or info.get("t_effective_bil") is not None),
            "capture": bool(info.get("airborne_recatch")),
            "stable": bool(info.get("stable_recatch")),
            "lift": bool(info.get("lift_success")),
            "survival": bool(info.get("survival_12s")),
            "term": info.get("term"),
        })

    def rate(k):
        return float(np.mean([r[k] for r in rows])) if rows else None

    return {"n": len(rows), "first_contact": rate("first_contact"), "bilateral_contact": rate("bilateral_contact"),
            "capture": rate("capture"), "stable": rate("stable"), "lift": rate("lift"), "survival": rate("survival"),
            "rows": rows}


def _try_run_p(entries) -> dict | None:
    """Best-effort frozen P baseline if C0/C2 helpers exist."""
    try:
        from experiments.precision.c0_standalone_recatch.evaluate import run_panel_P  # type: ignore
    except Exception:
        try:
            from experiments.recatch.r0_direct_rl.evaluate import run_p
            sim, _ = make_ground_sim()
            return run_p(sim, entries)
        except Exception as e:
            return {"n": len(entries), "error": str(e), "available": False}
    return None


def evaluate(*, fresh: bool = False) -> dict:
    R6_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    analytic_kind = "c2"
    diag = R6_OUT / "analytic_diag.json"
    if diag.is_file():
        analytic_kind = json.loads(diag.read_text()).get("frozen_analytic", "c2")

    phys_dev = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    openable_dev = pickle.loads((R6_CURR / "openable_dev.pkl").read_bytes())
    panel = phys_dev
    panel_name = "phys_dev_strict_D"
    if fresh:
        test = pickle.loads((R6_CURR / "phys_test.pkl").read_bytes())
        if len(test) >= 16:
            panel = test
            panel_name = "phys_test_strict_D"

    r0 = _load_agent(R0_CKPT, device)
    r6_path = R6_CKPT / "r6_seed20_best.pt"
    if not r6_path.is_file():
        r6_path = R6_CKPT / "r6_seed20_last.pt"
    r6 = _load_agent(r6_path, device) if r6_path.is_file() else None

    sim, _ = make_ground_sim()
    env_r0 = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    m_r0 = _run_legacy_r0(env_r0, r0, panel)

    m_r6 = None
    if r6 is not None:
        env_r6 = InterceptEnv(make_ground_sim()[0], train_mode=False, run_survival=True, analytic_kind=analytic_kind)
        m_r6 = eval_panel(env_r6, r6, panel)

    m_p_raw = _try_run_p(panel)
    if isinstance(m_p_raw, list):
        m_p = {
            "n": len(m_p_raw),
            "capture": float(np.mean([bool(r.get("airborne_recatch")) for r in m_p_raw])) if m_p_raw else None,
            "stable": float(np.mean([bool(r.get("stable_recatch")) for r in m_p_raw])) if m_p_raw else None,
            "survival": float(np.mean([bool(r.get("survival_12s")) for r in m_p_raw])) if m_p_raw else None,
            "available": True,
        }
    else:
        m_p = m_p_raw

    # Also openable_dev for learning-aligned view
    m_r6_open = None
    if r6 is not None:
        env_r6b = InterceptEnv(make_ground_sim()[0], train_mode=False, run_survival=True, analytic_kind=analytic_kind)
        m_r6_open = eval_panel(env_r6b, r6, openable_dev)

    def _counts(m, n, keys):
        return {k: int(round((m.get(k) or 0) * n)) for k in keys}

    out = {
        "panel": panel_name,
        "n": len(panel),
        "analytic_kind": analytic_kind,
        "P": m_p,
        "R0": {k: m_r0[k] for k in m_r0 if k != "rows"},
        "R6": m_r6,
        "R6_openable_dev": m_r6_open,
        "counts_R0": _counts(m_r0, len(panel), ("first_contact", "capture", "stable", "survival")),
        "counts_R6": _counts(m_r6 or {}, len(panel), ("first_contact", "capture", "stable", "survival")),
    }
    (R6_OUT / ("eval_fresh.json" if fresh else "eval_dev.json")).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


if __name__ == "__main__":
    evaluate(fresh=False)
