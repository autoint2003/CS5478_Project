"""Part C — Hard-root failure diagnosis on training-side donors only."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_generation.oracles.plan_c.dynamic_catch import jaw_state  # noqa: E402
from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, pad_bilateral, sample_kin  # noqa: E402
from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import GAMMA  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import R0_FROZEN_COPY, R1_OUT  # noqa: E402


LABELS = (
    "missed_interception",
    "insufficient_gripper_opening",
    "premature_closure",
    "delayed_closure",
    "excessive_relative_velocity",
    "wrist_geometric_misalignment",
    "insufficient_time_to_ground",
    "unstable_post_contact",
    "lift_hold_failure",
    "success",
)


def classify(info: dict, trace: dict) -> str:
    # With short-hold proxy, treat lift_success as diagnostic "success" proxy;
    # survival_12s may be absent/False.
    if info.get("survival_12s") or info.get("lift_success"):
        return "success"
    if info.get("airborne_recatch") and not info.get("stable_recatch"):
        return "unstable_post_contact"
    if info.get("stable_recatch") and not info.get("lift_success"):
        return "lift_hold_failure"
    # pre-recatch
    if trace.get("t_ground0", 1.0) < 0.18:
        return "insufficient_time_to_ground"
    if trace.get("min_opening", 1.0) < 0.5 * max(trace.get("need_clear0", 0.03), 0.02) and not trace.get("any_pad"):
        return "insufficient_gripper_opening"
    if trace.get("closed_before_near") and not trace.get("any_pad"):
        return "premature_closure"
    if trace.get("any_pad") and not info.get("airborne_recatch") and trace.get("open_when_near", 0) > 0.02:
        return "delayed_closure"
    if trace.get("v_rel0", 0) > 1.2 or (trace.get("v_rel_at_closest") or 0) > 1.5:
        return "excessive_relative_velocity"
    if abs(trace.get("lat0", 0)) > 0.025 or abs(trace.get("ax0", 0)) > 0.05 or trace.get("align0", 1) < 0.5:
        return "wrist_geometric_misalignment"
    if not trace.get("any_pad"):
        return "missed_interception"
    return "unstable_post_contact"


def rollout(env, agent, entry, *, stochastic=False) -> dict:
    obs, _ = env.reset(entry)
    js0 = jaw_state(env.sim)
    k0 = sample_kin(env.sim)
    feat0 = entry.get("features") or {}
    trace = {
        "dist0": float(feat0.get("dist_capture", np.linalg.norm(k0["p_obj"] - (k0["p_hand"] + k0["R_hand"] @ np.array([0, 0, PINCH_Z]))))),
        "v_rel0": float(feat0.get("v_rel", np.linalg.norm(k0["v_obj"] - k0["v_hand"]))),
        "w_rel0": float(feat0.get("w_rel", np.linalg.norm(k0["w_obj"] - k0["w_hand"]))),
        "t_ground0": float(feat0.get("t_ground", 1.0)),
        "opening0": float(js0["opening_m"]),
        "need_clear0": float(js0["need_clear"]),
        "lat0": float(js0["lateral_offset"]),
        "ax0": float(js0["axial_from_pinch"]),
        "align0": float(feat0.get("align", 0.0)),
        "min_opening": float(js0["opening_m"]),
        "max_opening": float(js0["opening_m"]),
        "any_pad": False,
        "closed_before_near": False,
        "open_when_near": None,
        "min_dist": 1e9,
        "v_rel_at_closest": None,
        "sat_frac": [],
    }
    done = False
    info = {}
    while not done:
        a = agent.act(obs, deterministic=not stochastic, update_norm=False)
        trace["sat_frac"].append(float(np.mean(np.abs(a) >= 0.999)))
        obs, _, term, trunc, info = env.step(a)
        js = jaw_state(env.sim)
        k = sample_kin(env.sim)
        pb = pad_bilateral(env.sim)
        pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z])
        dist = float(np.linalg.norm(k["p_obj"] - pinch))
        trace["min_opening"] = min(trace["min_opening"], float(js["opening_m"]))
        trace["max_opening"] = max(trace["max_opening"], float(js["opening_m"]))
        if pb["any_pad"]:
            trace["any_pad"] = True
        if dist < trace["min_dist"]:
            trace["min_dist"] = dist
            trace["v_rel_at_closest"] = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
            trace["open_when_near"] = float(js["opening_m"])
        if dist < 0.05 and float(a[6]) > 0.5 and not pb["any_pad"]:
            # closing while still not contacting and not yet very near earlier
            pass
        if dist > 0.06 and float(a[6]) > 0.5 and float(js["opening_m"]) < 0.02:
            trace["closed_before_near"] = True
        done = term or trunc
    trace["sat_frac_mean"] = float(np.mean(trace["sat_frac"])) if trace["sat_frac"] else 0.0
    lab = classify(info, trace)
    return {
        "ic_id": entry["ic_id"],
        "donor": entry.get("donor", entry["ic_id"]),
        "source": entry.get("source"),
        "synthetic": bool(entry.get("synthetic")),
        "label": lab,
        "airborne_recatch": bool(info.get("airborne_recatch")),
        "stable_recatch": bool(info.get("stable_recatch")),
        "lift_success": bool(info.get("lift_success")),
        "survival_12s": bool(info.get("survival_12s")),
        "retention_no_detach": bool(info.get("retention_no_detach")),
        "drop_stage": info.get("drop_stage"),
        "term": info.get("term"),
        "trace": {k: v for k, v in trace.items() if k != "sat_frac"},
    }


def training_pool() -> list[dict]:
    """Training-side only: curriculum train splits + collision train donors."""
    pool = []
    for lv in ("L0", "L1", "L2", "L3"):
        pool.extend(load_split(lv, "train"))
    # collision roots whose donors appear in train (approx: all collision from curriculum scan)
    # Use collision entries but exclude regression/fresh — collision list is training-side corpus
    seen = {e["ic_id"] for e in pool}
    for e in load_collision():
        if e["ic_id"] not in seen:
            pool.append(e)
            seen.add(e["ic_id"])
    return pool


def main():
    R1_OUT.mkdir(parents=True, exist_ok=True)
    # Prefer CPU so diagnosis can overlap GPU replica/continue training.
    device = "cpu"
    from experiments.recatch.r1_hard_root_rl.paths import R0_FROZEN
    ckpt = R0_FROZEN if R0_FROZEN.is_file() else R0_FROZEN_COPY
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    agent = SACAgent(SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA), device=device)
    agent.load(str(ckpt), load_optim=False)

    sim, _ = make_ground_sim()
    # Short-hold proxy for diagnosis speed; lift_hold_failure uses lift_success without full 12s.
    env = DirectRecatchEnv(sim, run_survival=False, short_hold_proxy=True)
    pool = training_pool()
    # one deterministic rollout per unique donor (prefer non-synth, then collision)
    by_donor = {}
    for e in pool:
        d = e.get("donor", e["ic_id"])
        cur = by_donor.get(d)
        if cur is None:
            by_donor[d] = e
        else:
            # prefer non-synthetic; else prefer collision source
            if cur.get("synthetic") and not e.get("synthetic"):
                by_donor[d] = e
            elif cur.get("source") != "physical_collision_root" and e.get("source") == "physical_collision_root":
                by_donor[d] = e
    entries = list(by_donor.values())
    print(json.dumps({"n_donors": len(entries)}), flush=True)

    rows = []
    for i, e in enumerate(entries):
        row = rollout(env, agent, e, stochastic=False)
        rows.append(row)
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(entries)}", flush=True)

    counts = Counter(r["label"] for r in rows)
    pre = [r for r in rows if r["label"] not in ("success", "unstable_post_contact", "lift_hold_failure")]
    summary = {
        "n_donors": len(rows),
        "label_counts": dict(counts),
        "label_rates": {k: counts[k] / max(len(rows), 1) for k in LABELS if k in counts or True},
        "pre_recatch_n": len(pre),
        "success_n": counts.get("success", 0),
        "airborne_rate": float(np.mean([r["airborne_recatch"] for r in rows])),
        "stable_rate": float(np.mean([r["stable_recatch"] for r in rows])),
        "survival_rate": float(np.mean([r["survival_12s"] for r in rows])),
        "pre_recatch_feature_means": {
            "dist0": float(np.mean([r["trace"]["dist0"] for r in pre])) if pre else None,
            "v_rel0": float(np.mean([r["trace"]["v_rel0"] for r in pre])) if pre else None,
            "t_ground0": float(np.mean([r["trace"]["t_ground0"] for r in pre])) if pre else None,
            "opening0": float(np.mean([r["trace"]["opening0"] for r in pre])) if pre else None,
            "min_dist": float(np.mean([r["trace"]["min_dist"] for r in pre])) if pre else None,
        },
        "rows_compact": [{
            "donor": r["donor"], "label": r["label"], "air": r["airborne_recatch"],
            "st": r["stable_recatch"], "surv": r["survival_12s"], "synth": r["synthetic"],
            "dist0": r["trace"]["dist0"], "v_rel0": r["trace"]["v_rel0"], "tg0": r["trace"]["t_ground0"],
        } for r in rows],
    }
    (R1_OUT / "hard_root_diagnosis.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({"wrote": "hard_root_diagnosis.json", "counts": dict(counts)}, indent=1))


if __name__ == "__main__":
    main()
