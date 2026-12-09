"""Part G — Post-handoff quality audit at stable gate (same nominal continuation)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_generation.oracles.plan_c.dynamic_catch import jaw_state  # noqa: E402
from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, pad_bilateral, sample_kin  # noqa: E402
from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import GAMMA  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r2_conservative_ft.donors import load_partition  # noqa: E402
from experiments.recatch.r2_conservative_ft.paths import R2_CKPT, R2_FROZEN, R2_OUT  # noqa: E402


def _load(path: Path, device: str) -> SACAgent:
    blob = torch.load(path, map_location=device, weights_only=False)
    ag = SACAgent(SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA), device=device)
    ag.load(str(path), load_optim=False, load_replay=False)
    ag.freeze_obs_norm = True
    return ag


def rollout_handoff(env, agent, entry) -> dict | None:
    obs, _ = env.reset(entry)
    done = False
    info = {}
    handoff = None
    while not done:
        a = agent.act(obs, deterministic=True, update_norm=False)
        obs, _, term, trunc, info = env.step(a)
        # capture first moment stable_recatch becomes true
        if handoff is None and info.get("stable_recatch"):
            k = sample_kin(env.sim)
            js = jaw_state(env.sim)
            pb = pad_bilateral(env.sim)
            pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z])
            handoff = {
                "v_rel": float(np.linalg.norm(k["v_obj"] - k["v_hand"])),
                "w_rel": float(np.linalg.norm(k["w_obj"] - k["w_hand"])),
                "obj_in_jaw_dist": float(np.linalg.norm(k["p_obj"] - pinch)),
                "opening": float(js["opening_m"]),
                "lat": float(js["lateral_offset"]),
                "ax": float(js["axial_from_pinch"]),
                "any_pad": bool(pb["any_pad"]),
                "bilateral": bool(pb.get("bilateral")),
            }
        done = term or trunc
    if handoff is None:
        return None
    handoff.update({
        "ic_id": entry["ic_id"],
        "lift_success": bool(info.get("lift_success")),
        "survival_12s": bool(info.get("survival_12s")),
        "drop_stage": info.get("drop_stage"),
        "fail_lift": bool(info.get("lift_success") is False and info.get("stable_recatch")),
        "fail_hold": bool(info.get("lift_success") and not info.get("survival_12s")),
    })
    return handoff


def main():
    R2_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    part = load_partition()
    # use phys_dev + train physical for handoff comparison
    entries = [e for e in part["phys_dev"] + part["train_pool"] if not e.get("synthetic")]
    by = {}
    for e in entries:
        by.setdefault(e.get("donor", e["ic_id"]), e)
    entries = list(by.values())[:40]

    r0 = _load(R2_FROZEN, device)
    # selected r2
    sel = R2_CKPT / "r2_selected.pt"
    if not sel.is_file():
        # pick best among D/C/B that exists
        for arm in ("D", "C", "B"):
            p = R2_CKPT / f"r2_{arm}_best.pt"
            if p.is_file():
                sel = p
                break
    r2 = _load(sel if sel.is_file() else R2_FROZEN, device)

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)

    rows_r0, rows_r2 = [], []
    for e in entries:
        h0 = rollout_handoff(env, r0, e)
        h2 = rollout_handoff(env, r2, e)
        if h0:
            rows_r0.append(h0)
        if h2:
            rows_r2.append(h2)

    def agg(rows):
        if not rows:
            return {"n": 0}
        keys = ["v_rel", "w_rel", "obj_in_jaw_dist", "opening", "lat", "ax"]
        out = {"n": len(rows)}
        for k in keys:
            out[f"{k}_mean"] = float(np.mean([r[k] for r in rows]))
        out["surv_rate"] = float(np.mean([r["survival_12s"] for r in rows]))
        out["lift_rate"] = float(np.mean([r["lift_success"] for r in rows]))
        out["fail_hold_rate"] = float(np.mean([r["fail_hold"] for r in rows]))
        out["fail_lift_rate"] = float(np.mean([r["fail_lift"] for r in rows]))
        return out

    # paired where both handed off
    both = []
    m0 = {r["ic_id"]: r for r in rows_r0}
    m2 = {r["ic_id"]: r for r in rows_r2}
    for k in set(m0) & set(m2):
        both.append({
            "ic_id": k,
            "dv_rel": m2[k]["v_rel"] - m0[k]["v_rel"],
            "d_opening": m2[k]["opening"] - m0[k]["opening"],
            "d_jaw": m2[k]["obj_in_jaw_dist"] - m0[k]["obj_in_jaw_dist"],
            "r0_surv": m0[k]["survival_12s"],
            "r2_surv": m2[k]["survival_12s"],
        })

    out = {
        "selected_ckpt": str(sel).replace("\\", "/"),
        "R0_handoff": agg(rows_r0),
        "R2_handoff": agg(rows_r2),
        "paired_deltas_mean": {
            "dv_rel": float(np.mean([b["dv_rel"] for b in both])) if both else None,
            "d_opening": float(np.mean([b["d_opening"] for b in both])) if both else None,
            "d_jaw": float(np.mean([b["d_jaw"] for b in both])) if both else None,
            "n_paired": len(both),
        },
        "interpretation": (
            "Same stable gate and nominal continuation. Differences in handoff kinematics "
            "indicate fine-tuning may alter grasp quality at the threshold without changing the gate."
        ),
        "gate_unchanged": True,
        "nominal_controller_unchanged": True,
    }
    (R2_OUT / "handoff_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
