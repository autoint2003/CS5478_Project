"""Frozen A/B/C/D diagnostic: learned grip vs analytic grip override."""

from __future__ import annotations

import json
import pickle

import numpy as np
import torch

from data_generation.oracles.plan_c.future_trajectory import sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r7_open_audit.env import InterceptEnvR7
from experiments.recatch.r7_open_audit.paths import GRIP_MAP, TAU_OPEN
from experiments.recatch.r9_analytic_grip.analytic_grip import (
    GripState,
    analytic_grip_tau,
    grip_action_from_tau,
)
from experiments.recatch.r9_analytic_grip.paths import R6_CURR, R7_CKPT, R8_CKPT, R9_OUT


def _load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(path), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True
    return agent


def _summarize(rows):
    def rate(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return float(np.mean(vals)) if vals else None

    statuses = {r.get("survival_status") for r in rows}
    surv_status = (
        "EVALUATED" if statuses == {"EVALUATED"}
        else ("MIXED" if "EVALUATED" in statuses else "NOT_EVALUATED")
    )
    return {
        "n": len(rows),
        "opened": rate("opened"),
        "first_contact": rate("first_contact"),
        "bilateral": rate("bilateral"),
        "capture": rate("capture"),
        "stable": rate("stable"),
        "lift": rate("lift"),
        "survival": rate("survival"),
        "survival_status": surv_status,
        "premature_close": rate("premature_close"),
        "rows": rows,
    }


def _paired(a, b, key="capture"):
    by = {r["ic_id"]: r for r in (a.get("rows") or [])}
    res = reg = 0
    for r in b.get("rows") or []:
        x = by.get(r["ic_id"])
        if x is None:
            continue
        if (not x.get(key)) and r.get(key):
            res += 1
        if x.get(key) and (not r.get(key)):
            reg += 1
    return {"rescue": res, "regression": reg, "key": key}


def _rollout(env, agent, entries, *, mode: str, survival: bool):
    """mode: learned | analytic_override."""
    env.run_survival = bool(survival)
    rows = []
    dt = float(env.dt_pol)
    for e in entries:
        obs, _ = env.reset(e)
        gst = GripState()
        done = False
        info = {}
        max_o = float(sample_kin(env.sim)["opening"])
        premature = False
        saw_open_phase = False
        while not done:
            a = np.asarray(agent.act(obs, deterministic=True, update_norm=False), np.float32).copy()
            if mode == "analytic_override":
                tau, gst = analytic_grip_tau(env.sim, gst, dt=dt)
                a[6] = grip_action_from_tau(tau)
                if gst.phase == "OPEN":
                    saw_open_phase = True
                if gst.phase == "CLOSE" and saw_open_phase and not info.get("first_contact"):
                    # close before any contact may be premature depending on geometry
                    from experiments.recatch.r9_analytic_grip.analytic_grip import _capture_region
                    if not _capture_region(env.sim):
                        premature = True
            obs, _, term, trunc, info = env.step(a)
            max_o = max(max_o, float(sample_kin(env.sim)["opening"]))
            done = term or trunc
        if survival:
            surv = bool(info.get("survival_12s"))
            surv_status = "EVALUATED"
        else:
            surv = None
            surv_status = "NOT_EVALUATED"
        rows.append({
            "ic_id": e.get("ic_id"),
            "opened": max_o >= 0.02,
            "first_contact": bool(info.get("first_contact")),
            "bilateral": bool(info.get("bilateral_contact")),
            "capture": bool(info.get("capture")),
            "stable": bool(info.get("stable_recatch")),
            "lift": bool(info.get("lift_success")),
            "survival": surv,
            "survival_status": surv_status,
            "premature_close": premature if mode == "analytic_override" else None,
            "grip_phase_end": gst.phase if mode == "analytic_override" else "learned",
        })
    return _summarize(rows)


def _make_env(*, legalize: bool, survival: bool) -> InterceptEnvR7:
    return InterceptEnvR7(
        make_ground_sim()[0],
        train_mode=False,
        run_survival=survival,
        analytic_kind="c2",
        grip_map=GRIP_MAP,
        tau_open=TAU_OPEN,
        legalize_fingers=legalize,
    )


def run_diag(*, survival: bool = True) -> dict:
    R9_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    r7 = _load(R7_CKPT, device)
    r8 = _load(R8_CKPT, device)

    A = _rollout(_make_env(legalize=True, survival=survival), r7, phys, mode="learned", survival=survival)
    B = _rollout(_make_env(legalize=True, survival=survival), r8, phys, mode="learned", survival=survival)
    C = _rollout(_make_env(legalize=True, survival=survival), r7, phys, mode="analytic_override", survival=survival)
    D = _rollout(_make_env(legalize=True, survival=survival), r8, phys, mode="analytic_override", survival=survival)
    raw_D = _rollout(
        _make_env(legalize=False, survival=False), r8, phys, mode="analytic_override", survival=False,
    )

    out = {
        "panel": "phys_dev_n23",
        "clipped_protocol": {
            "A_R7_learned_grip": {k: A[k] for k in A if k != "rows"},
            "B_R8_learned_grip": {k: B[k] for k in B if k != "rows"},
            "C_R7_arm_analytic_grip": {k: C[k] for k in C if k != "rows"},
            "D_R8_arm_analytic_grip": {k: D[k] for k in D if k != "rows"},
            "paired_B_to_D_capture": _paired(B, D, "capture"),
            "paired_B_to_D_survival": _paired(B, D, "survival"),
            "paired_A_to_C_capture": _paired(A, C, "capture"),
        },
        "raw_protocol": {
            "D_raw_R8_arm_analytic_grip": {k: raw_D[k] for k in raw_D if k != "rows"},
            "note": "raw remains effectively unopenable without qpos clip",
        },
        "rows": {"A": A["rows"], "B": B["rows"], "C": C["rows"], "D": D["rows"], "raw_D": raw_D["rows"]},
    }
    (R9_OUT / "frozen_diag.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out["clipped_protocol"], indent=1, default=str), flush=True)
    print(json.dumps(out["raw_protocol"], indent=1, default=str), flush=True)
    return out


if __name__ == "__main__":
    run_diag(survival=True)
