"""R8 bottleneck diagnosis on phys_dev with frozen best checkpoint (no more training)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, pad_bilateral, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.precision.c1_causal_interception.planner import _time_to_ground_ballistic
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r7_open_audit.env import InterceptEnvR7
from experiments.recatch.r8_extend.paths import GRIP_MAP, R8_CKPT, R8_CURR, R8_OUT, TAU_OPEN


def _load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(path), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True
    return agent, int(blob.get("env_steps") or -1)


def _sat_frac(a: np.ndarray) -> float:
    return float(np.mean(np.abs(a[:6]) > 0.95))


def diagnose() -> dict:
    R8_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = R8_CKPT / "r8_seed20_best.pt"
    if not ckpt.is_file():
        ckpt = R8_CKPT / "r8_seed20_last.pt"
    agent, env_steps = _load(ckpt, device)
    phys = pickle.loads((R8_CURR / "phys_dev.pkl").read_bytes())

    # R7-protocol (legalize) — matches reported capture rates
    env = InterceptEnvR7(
        make_ground_sim()[0], train_mode=False, run_survival=False,
        analytic_kind="c2", grip_map=GRIP_MAP, tau_open=TAU_OPEN, legalize_fingers=True,
    )

    rows = []
    for e in phys:
        obs, info0 = env.reset(e)
        k0 = sample_kin(env.sim)
        js0 = jaw_state(env.sim)
        tg = _time_to_ground_ballistic(float(k0["obj_z"]), float(k0["v_obj"][2]))
        o0 = float(k0["opening"])
        need = float(js0["need_clear"])
        pinch0 = k0["p_hand"] + k0["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
        err0 = float(np.linalg.norm(k0["p_obj"] - pinch0))
        vrel0 = float(np.linalg.norm(k0["v_obj"] - k0["v_hand"]))
        wrel0 = float(np.linalg.norm(k0["w_obj"] - k0["w_hand"]))

        done = False
        info = {}
        max_open = o0
        t_open20 = None
        t_need = None
        sat_vals = []
        grip_trace = []
        a_last = None
        while not done:
            a = agent.act(obs, deterministic=True, update_norm=False)
            a_last = a
            sat_vals.append(_sat_frac(a))
            grip_trace.append(float(a[6]))
            obs, _, term, trunc, info = env.step(a)
            k = sample_kin(env.sim)
            o = float(k["opening"])
            max_open = max(max_open, o)
            t_ep = float(info.get("t_first_contact") or env.t_ep)
            if t_open20 is None and o >= 0.02:
                t_open20 = float(env.t_ep)
            if t_need is None and o + 1e-9 >= need:
                t_need = float(env.t_ep)
            done = term or trunc

        opened = max_open >= 0.02
        fc = bool(info.get("first_contact"))
        bil = bool(info.get("bilateral_contact"))
        cap = bool(info.get("capture"))
        st = bool(info.get("stable_recatch"))
        lift = bool(info.get("lift_success"))
        surv = bool(info.get("survival_12s"))
        if not opened:
            stage = "failed_opening"
        elif not fc:
            stage = "opened_but_missed"
        elif not bil:
            stage = "fc_without_bilateral"
        elif not cap:
            stage = "bilateral_without_capture"
        elif not st:
            stage = "capture_without_stable"
        elif not lift:
            stage = "stable_without_lift"
        elif not surv:
            stage = "lift_without_survival"
        else:
            stage = "full_success"

        # kinematics at first contact / end
        k_end = sample_kin(env.sim)
        js_end = jaw_state(env.sim)
        pinch_e = k_end["p_hand"] + k_end["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
        err_e = float(np.linalg.norm(k_end["p_obj"] - pinch_e))
        vrel_e = float(np.linalg.norm(k_end["v_obj"] - k_end["v_hand"]))

        rows.append({
            "ic_id": e.get("ic_id"),
            "stage": stage,
            "opened": opened,
            "first_contact": fc,
            "bilateral": bil,
            "capture": cap,
            "stable": st,
            "lift": lift,
            "survival": surv,
            "opening0": o0,
            "need_clear": need,
            "max_opening": max_open,
            "t_open20": t_open20,
            "t_need": t_need,
            "t_ground0": None if tg is None else float(tg),
            "remain_after_open20": (
                None if (t_open20 is None or tg is None) else float(tg) - float(t_open20)
            ),
            "err0": err0,
            "err_end": err_e,
            "vrel0": vrel0,
            "vrel_end": vrel_e,
            "wrel0": wrel0,
            "lat0": float(js0["lateral_offset"]),
            "ax0": float(js0["axial_from_pinch"]),
            "lat_end": float(js_end["lateral_offset"]),
            "ax_end": float(js_end["axial_from_pinch"]),
            "mean_sat6": float(np.mean(sat_vals)) if sat_vals else None,
            "frac_open_cmd": float(np.mean([g < 0 for g in grip_trace])) if grip_trace else None,
            "frac_close_cmd": float(np.mean([g >= 0 for g in grip_trace])) if grip_trace else None,
            "t_first_contact": info.get("t_first_contact"),
            "t_capture": info.get("t_capture"),
            "v_rel_at_contact": info.get("v_rel_at_contact"),
            "term": info.get("term"),
        })

    def subset(stage=None, pred=None):
        if stage is not None:
            return [r for r in rows if r["stage"] == stage]
        return [r for r in rows if pred(r)]

    def mean(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    stages = {}
    for r in rows:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1

    # Funnel
    n = len(rows)
    funnel = {
        "n": n,
        "opened": sum(r["opened"] for r in rows) / n,
        "first_contact": sum(r["first_contact"] for r in rows) / n,
        "bilateral": sum(r["bilateral"] for r in rows) / n,
        "capture": sum(r["capture"] for r in rows) / n,
        "stable": sum(r["stable"] for r in rows) / n,
        "lift": sum(r["lift"] for r in rows) / n,
        "survival": sum(r["survival"] for r in rows) / n,
    }
    # Conditional conversions
    n_open = sum(r["opened"] for r in rows) or 1
    n_fc = sum(r["first_contact"] for r in rows) or 1
    n_bil = sum(r["bilateral"] for r in rows) or 1
    n_cap = sum(r["capture"] for r in rows) or 1
    n_st = sum(r["stable"] for r in rows) or 1
    cond = {
        "P(FC|opened)": sum(r["first_contact"] for r in rows if r["opened"]) / n_open,
        "P(bil|FC)": sum(r["bilateral"] for r in rows if r["first_contact"]) / n_fc,
        "P(cap|bil)": sum(r["capture"] for r in rows if r["bilateral"]) / n_bil,
        "P(stable|cap)": sum(r["stable"] for r in rows if r["capture"]) / n_cap,
        "P(lift|stable)": sum(r["lift"] for r in rows if r["stable"]) / n_st,
        "P(surv|lift)": sum(r["survival"] for r in rows if r["lift"]) / max(1, sum(r["lift"] for r in rows)),
    }

    miss = subset(stage="opened_but_missed")
    fail_open = subset(stage="failed_opening")
    cap_no_st = subset(stage="capture_without_stable")
    st_no_lift = subset(stage="stable_without_lift")

    bottleneck = {
        "primary_interception": None,
        "secondary_post_capture": None,
        "evidence": {},
    }
    # Rank interception mass
    inter_mass = {
        "failed_opening": stages.get("failed_opening", 0),
        "opened_but_missed": stages.get("opened_but_missed", 0),
        "fc_without_bilateral": stages.get("fc_without_bilateral", 0),
        "bilateral_without_capture": stages.get("bilateral_without_capture", 0),
    }
    post_mass = {
        "capture_without_stable": stages.get("capture_without_stable", 0),
        "stable_without_lift": stages.get("stable_without_lift", 0),
        "lift_without_survival": stages.get("lift_without_survival", 0),
    }
    bottleneck["primary_interception"] = max(inter_mass, key=inter_mass.get)
    bottleneck["secondary_post_capture"] = max(post_mass, key=post_mass.get)
    bottleneck["evidence"] = {
        "interception_counts": inter_mass,
        "post_capture_counts": post_mass,
        "miss_mean_err0": mean(miss, "err0"),
        "miss_mean_err_end": mean(miss, "err_end"),
        "miss_mean_vrel0": mean(miss, "vrel0"),
        "miss_mean_remain_after_open20": mean(miss, "remain_after_open20"),
        "miss_mean_sat": mean(miss, "mean_sat6"),
        "fail_open_mean_max_opening": mean(fail_open, "max_opening"),
        "fail_open_mean_t_ground": mean(fail_open, "t_ground0"),
        "all_mean_sat": mean(rows, "mean_sat6"),
        "cap_mean_v_rel_at_contact": mean([r for r in rows if r["capture"]], "v_rel_at_contact"),
        "note_arm_limits": (
            "AIRBORNE_V3 velocity limits / TRACK gains not changed in R8; "
            "saturation frac reported for diagnosis only"
        ),
    }

    out = {
        "checkpoint": str(ckpt),
        "env_steps": env_steps,
        "protocol": "r7_legalize_on_phys_dev",
        "funnel": funnel,
        "conditional": cond,
        "stages": stages,
        "bottleneck": bottleneck,
        "by_stage_means": {
            s: {
                "n": len(subset(stage=s)),
                "err0": mean(subset(stage=s), "err0"),
                "err_end": mean(subset(stage=s), "err_end"),
                "vrel0": mean(subset(stage=s), "vrel0"),
                "t_ground0": mean(subset(stage=s), "t_ground0"),
                "t_open20": mean(subset(stage=s), "t_open20"),
                "remain_after_open20": mean(subset(stage=s), "remain_after_open20"),
                "mean_sat6": mean(subset(stage=s), "mean_sat6"),
                "max_opening": mean(subset(stage=s), "max_opening"),
            }
            for s in sorted(stages)
        },
        "rows": rows,
    }
    (R8_OUT / "bottleneck.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({
        "funnel": funnel,
        "conditional": cond,
        "stages": stages,
        "bottleneck": bottleneck,
        "by_stage_means": out["by_stage_means"],
    }, indent=1), flush=True)
    return out


if __name__ == "__main__":
    diagnose()
