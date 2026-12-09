"""Matched eval: frozen P / R0 / R6 / R7 on identical Strict-D roots.

Each policy uses its original action mapping (R0/R6 legacy; R7 symmetric18).
"""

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
from experiments.recatch.r6_intercept.train import eval_panel as eval_panel_r6
from experiments.recatch.r7_open_audit.env import InterceptEnvR7
from experiments.recatch.r7_open_audit.paths import (
    GRIP_MAP,
    LEGALIZE_FINGERS,
    R0_CKPT,
    R6_CKPT,
    R6_CURR,
    R6_OUT,
    R7_CKPT,
    R7_OUT,
    TAU_OPEN,
)
from experiments.recatch.r7_open_audit.train import eval_panel as eval_panel_r7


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
            "recoverable": bool(info.get("stable_recatch") or info.get("lift_success")),
            "term": info.get("term"),
        })

    def rate(k):
        return float(np.mean([r[k] for r in rows])) if rows else None

    return {
        "n": len(rows),
        "first_contact": rate("first_contact"),
        "bilateral_contact": rate("bilateral_contact"),
        "capture": rate("capture"),
        "recoverable": rate("recoverable"),
        "stable": rate("stable"),
        "lift": rate("lift"),
        "survival": rate("survival"),
        "grip_map": "legacy",
        "rows": rows,
    }


def _try_run_p(entries) -> dict | None:
    try:
        from experiments.recatch.r0_direct_rl.evaluate import run_p
        sim, _ = make_ground_sim()
        return run_p(sim, entries)
    except Exception as e:
        return {"n": len(entries), "error": str(e), "available": False}


def _paired(r6_rows, r7_rows, key="capture"):
    if not r6_rows or not r7_rows:
        return None
    by6 = {r["ic_id"]: r for r in r6_rows}
    rescue = regression = 0
    for r7 in r7_rows:
        a = by6.get(r7["ic_id"])
        if a is None:
            continue
        if (not a.get(key)) and r7.get(key):
            rescue += 1
        if a.get(key) and (not r7.get(key)):
            regression += 1
    return {"rescue": rescue, "regression": regression, "key": key}


def evaluate(*, survival: bool = True) -> dict:
    R7_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    analytic_kind = "c2"
    diag = R6_OUT / "analytic_diag.json"
    if diag.is_file():
        analytic_kind = json.loads(diag.read_text()).get("frozen_analytic", "c2")

    phys_dev = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    openable_dev = pickle.loads((R6_CURR / "openable_dev.pkl").read_bytes())

    r0 = _load_agent(R0_CKPT, device) if Path(R0_CKPT).is_file() else None
    r6 = _load_agent(R6_CKPT, device) if Path(R6_CKPT).is_file() else None
    r7_path = R7_CKPT / "r7_seed20_best.pt"
    if not r7_path.is_file():
        r7_path = R7_CKPT / "r7_seed20_last.pt"
    r7 = _load_agent(r7_path, device) if r7_path.is_file() else None

    m_r0 = None
    if r0 is not None:
        env_r0 = DirectRecatchEnv(make_ground_sim()[0], run_survival=survival, short_hold_proxy=False)
        m_r0 = _run_legacy_r0(env_r0, r0, phys_dev)

    m_r6 = None
    r6_rows = None
    if r6 is not None:
        env_r6 = InterceptEnv(
            make_ground_sim()[0], train_mode=False, run_survival=survival, analytic_kind=analytic_kind,
        )
        # Collect row-level via manual loop for pairing
        rows = []
        for e in phys_dev:
            obs, _ = env_r6.reset(e)
            info = {}
            done = False
            while not done:
                a = r6.act(obs, deterministic=True, update_norm=False)
                obs, _, term, trunc, info = env_r6.step(a)
                done = term or trunc
            rows.append({
                "ic_id": e.get("ic_id"),
                "first_contact": bool(info.get("first_contact")),
                "bilateral_contact": bool(info.get("bilateral_contact")),
                "capture": bool(info.get("capture")),
                "recoverable": bool(info.get("recoverable")),
                "stable": bool(info.get("stable_recatch")),
                "lift": bool(info.get("lift_success")),
                "survival": bool(info.get("survival_12s")),
            })
        r6_rows = rows
        m_r6 = eval_panel_r6(
            InterceptEnv(make_ground_sim()[0], train_mode=False, run_survival=False, analytic_kind=analytic_kind),
            r6, [],
        )
        # rebuild summary from rows to avoid double survival cost
        def _sum(rows):
            def rate(k):
                return float(np.mean([r[k] for r in rows])) if rows else None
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
                "grip_map": "legacy",
            }
        m_r6 = _sum(rows)

    m_r7 = None
    r7_rows = None
    if r7 is not None:
        env_r7 = InterceptEnvR7(
            make_ground_sim()[0],
            train_mode=False,
            run_survival=survival,
            analytic_kind=analytic_kind,
            grip_map=GRIP_MAP,
            tau_open=TAU_OPEN,
            legalize_fingers=LEGALIZE_FINGERS,
        )
        rows = []
        for e in phys_dev:
            obs, _ = env_r7.reset(e)
            info = {}
            done = False
            while not done:
                a = r7.act(obs, deterministic=True, update_norm=False)
                obs, _, term, trunc, info = env_r7.step(a)
                done = term or trunc
            rows.append({
                "ic_id": e.get("ic_id"),
                "first_contact": bool(info.get("first_contact")),
                "bilateral_contact": bool(info.get("bilateral_contact")),
                "capture": bool(info.get("capture")),
                "recoverable": bool(info.get("recoverable")),
                "stable": bool(info.get("stable_recatch")),
                "lift": bool(info.get("lift_success")),
                "survival": bool(info.get("survival_12s")),
            })
        r7_rows = rows

        def _sum7(rows):
            def rate(k):
                return float(np.mean([r[k] for r in rows])) if rows else None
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
                "grip_map": GRIP_MAP,
                "tau_open": TAU_OPEN,
            }
        m_r7 = _sum7(rows)

    m_p = _try_run_p(phys_dev)

    # openable view for R7 learning alignment
    m_r7_open = None
    if r7 is not None:
        env_o = InterceptEnvR7(
            make_ground_sim()[0], train_mode=False, run_survival=False,
            analytic_kind=analytic_kind, grip_map=GRIP_MAP, tau_open=TAU_OPEN,
            legalize_fingers=LEGALIZE_FINGERS,
        )
        m_r7_open = eval_panel_r7(env_o, r7, openable_dev)

    out = {
        "panel": "phys_dev_strict_D",
        "n": len(phys_dev),
        "analytic_kind": analytic_kind,
        "P": m_p,
        "R0": {k: m_r0[k] for k in m_r0 if k != "rows"} if m_r0 else None,
        "R6": m_r6,
        "R7": m_r7,
        "R7_openable_dev": m_r7_open,
        "paired_R6_R7_capture": _paired(r6_rows, r7_rows, "capture"),
        "paired_R6_R7_recoverable": _paired(r6_rows, r7_rows, "recoverable"),
        "interface": {
            "R0_R6_map": "legacy tau=-8-10a (open=+2)",
            "R7_map": f"{GRIP_MAP} tau=-{TAU_OPEN}*a",
            "legalize_fingers": LEGALIZE_FINGERS,
            "physical_model_changed": False,
        },
    }
    (R7_OUT / "eval_dev.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


if __name__ == "__main__":
    evaluate(survival=True)
