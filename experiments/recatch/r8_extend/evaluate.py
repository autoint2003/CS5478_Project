"""Matched + independent Strict-D evaluation for R8."""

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
from experiments.recatch.r7_open_audit.env import InterceptEnvR7
from experiments.recatch.r8_extend.env import InterceptEnvR8
from experiments.recatch.r8_extend.paths import (
    GRIP_MAP,
    R0_CKPT,
    R6_CKPT,
    R7_CKPT,
    R8_CKPT,
    R8_CURR,
    R8_OUT,
    TAU_OPEN,
)
from experiments.recatch.r8_extend.train import _failure_panel


def _load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(path), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True
    return agent


def _run_r0(entries, device):
    agent = _load(R0_CKPT, device)
    env = DirectRecatchEnv(make_ground_sim()[0], run_survival=True, short_hold_proxy=False)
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
            "opened": True,  # not measured in R0 path
            "first_contact": info.get("t_first_contact") is not None,
            "bilateral_contact": bool(info.get("airborne_recatch") or info.get("t_effective_bil") is not None),
            "capture": bool(info.get("airborne_recatch")),
            "recoverable": bool(info.get("stable_recatch") or info.get("lift_success")),
            "stable": bool(info.get("stable_recatch")),
            "lift": bool(info.get("lift_success")),
            "survival": bool(info.get("survival_12s")),
        })
    return _summarize(rows, grip_map="legacy")


def _summarize(rows, **extra):
    def rate(k):
        vals = [r[k] for r in rows if k in r and r[k] is not None]
        return float(np.mean(vals)) if vals else None
    return {"n": len(rows), **{k: rate(k) for k in (
        "opened", "first_contact", "bilateral_contact", "capture",
        "recoverable", "stable", "lift", "survival",
    )}, "rows": rows, **extra}


def _paired(a_rows, b_rows, key="capture"):
    by = {r["ic_id"]: r for r in (a_rows or [])}
    rescue = regression = 0
    for r in b_rows or []:
        a = by.get(r["ic_id"])
        if a is None:
            continue
        if (not a.get(key)) and r.get(key):
            rescue += 1
        if a.get(key) and (not r.get(key)):
            regression += 1
    return {"rescue": rescue, "regression": regression, "key": key}


def evaluate(*, panel: str = "phys_dev", survival: bool = True) -> dict:
    R8_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if panel == "phys_test":
        entries = pickle.loads((R8_CURR / "phys_test.pkl").read_bytes())
        panel_name = "phys_test_independent"
    else:
        entries = pickle.loads((R8_CURR / "phys_dev.pkl").read_bytes())
        panel_name = "phys_dev_strict_D"

    r0 = _run_r0(entries, device) if Path(R0_CKPT).is_file() else None

    def run_intercept(agent, env_cls, **ekw):
        env = env_cls(make_ground_sim()[0], train_mode=False, run_survival=survival, analytic_kind="c2", **ekw)
        return _failure_panel(env, agent, entries)

    r6 = None
    r6_rows = None
    if Path(R6_CKPT).is_file():
        a = _load(R6_CKPT, device)
        m = run_intercept(a, InterceptEnv)
        r6_rows = m.get("rows")
        r6 = {k: m[k] for k in m if k != "rows"}
        r6["grip_map"] = "legacy"

    r7 = None
    r7_rows = None
    if Path(R7_CKPT).is_file():
        a = _load(R7_CKPT, device)
        m = run_intercept(a, InterceptEnvR7, grip_map=GRIP_MAP, tau_open=TAU_OPEN, legalize_fingers=True)
        r7_rows = m.get("rows")
        r7 = {k: m[k] for k in m if k != "rows"}
        r7["grip_map"] = "symmetric18+legalize"

    r8 = None
    r8_rows = None
    r8_path = R8_CKPT / "r8_seed20_best.pt"
    if not r8_path.is_file():
        r8_path = R8_CKPT / "r8_seed20_last.pt"
    if r8_path.is_file():
        a = _load(r8_path, device)
        # Legacy-protocol fair compare vs R7 (legalize on)
        m_leg = run_intercept(
            a, InterceptEnvR7, grip_map=GRIP_MAP, tau_open=TAU_OPEN, legalize_fingers=True,
        )
        # R8 native protocol (no qpos clip)
        m_nat = run_intercept(a, InterceptEnvR8)
        r8_rows = m_leg.get("rows")
        r8 = {
            "legacy_protocol_legalize": {k: m_leg[k] for k in m_leg if k != "rows"},
            "native_protocol_no_clip": {k: m_nat[k] for k in m_nat if k != "rows"},
            "grip_map": GRIP_MAP,
            "checkpoint": str(r8_path),
        }

    # Frozen P best-effort
    try:
        from experiments.recatch.r0_direct_rl.evaluate import run_p
        P = run_p(make_ground_sim()[0], entries)
        if isinstance(P, list):
            P = {
                "n": len(P),
                "capture": float(np.mean([bool(r.get("airborne_recatch")) for r in P])),
                "stable": float(np.mean([bool(r.get("stable_recatch")) for r in P])),
                "survival": float(np.mean([bool(r.get("survival_12s")) for r in P])),
            }
    except Exception as e:
        P = {"available": False, "error": str(e)}

    out = {
        "panel": panel_name,
        "n": len(entries),
        "P": P,
        "R0": {k: r0[k] for k in r0 if k != "rows"} if r0 else None,
        "R6": r6,
        "R7_100k": r7,
        "R8": r8,
        "paired_R7_R8_capture_legacy": _paired(r7_rows, r8_rows, "capture"),
        "paired_R7_R8_recoverable_legacy": _paired(r7_rows, r8_rows, "recoverable"),
        "note": (
            "legacy_protocol_legalize matches R7 reset (clip qpos); "
            "native_protocol_no_clip is R8 corrected reset"
        ),
    }
    name = "eval_test.json" if panel == "phys_test" else "eval_dev.json"
    (R8_OUT / name).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--panel", choices=("phys_dev", "phys_test"), default="phys_dev")
    args = p.parse_args()
    evaluate(panel=args.panel, survival=True)
