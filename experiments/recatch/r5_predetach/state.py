"""Capture / restore sim + DirectRecatchEnv episode state for arm B."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from envs.outcomes.ground_drop import export_state, restore_state as restore_drop
from experiments.precision.c1_causal_interception.planner import _time_to_ground_ballistic
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from training.recovery_execution import make_snap, restore_ballistic


ENV_KEYS = (
    "prev_a", "prev_phi", "t0", "t_ep", "steps",
    "start_bilateral", "had_detach", "contact_free_run",
    "first_contact", "effective_bil", "airborne_recatch", "stable",
    "bil_run_s", "lost_run_s", "open_while_bil_streak",
    "t_first_contact", "t_effective_bil", "t_stable", "v_rel_at_contact",
    "retention_no_detach", "lift_success", "survival_12s", "drop_stage",
)


def capture_sim(sim) -> dict:
    snap = make_snap(sim)
    # Preserve measured friction; make_snap forces 1.0 for ballistic roots.
    snap["friction"] = float(getattr(sim, "friction", snap.get("friction", 1.0)))
    snap["mass"] = float(getattr(sim, "mass", snap.get("mass", 0.35)))
    snap["ground_drop"] = export_state(sim)
    fsm = sim.fsm
    snap["v_des"] = np.asarray(fsm.v_des, float).copy() if getattr(fsm, "v_des", None) is not None else None
    snap["w_des"] = np.asarray(fsm.w_des, float).copy() if getattr(fsm, "w_des", None) is not None else None
    if hasattr(sim.data, "act"):
        snap["act"] = np.array(sim.data.act, float).copy()
    if hasattr(sim.data, "qacc_warmstart"):
        snap["qacc_warmstart"] = np.array(sim.data.qacc_warmstart, float).copy()
    return snap


def restore_sim(sim, snap: dict) -> None:
    restore_ballistic(sim, snap)
    if snap.get("v_des") is not None:
        sim.fsm.v_des = np.asarray(snap["v_des"], float).copy()
    if snap.get("w_des") is not None:
        sim.fsm.w_des = np.asarray(snap["w_des"], float).copy()
    if snap.get("act") is not None and hasattr(sim.data, "act"):
        sim.data.act[:] = np.asarray(snap["act"], float)
    if snap.get("qacc_warmstart") is not None and hasattr(sim.data, "qacc_warmstart"):
        sim.data.qacc_warmstart[:] = np.asarray(snap["qacc_warmstart"], float)
    restore_drop(sim, snap.get("ground_drop"))
    import mujoco
    mujoco.mj_forward(sim.model, sim.data)


def capture_env(env: DirectRecatchEnv) -> dict:
    out = {}
    for k in ENV_KEYS:
        v = getattr(env, k)
        out[k] = np.array(v, float).copy() if isinstance(v, np.ndarray) else v
    out["obs"] = env.observe().copy()
    return out


def restore_env(env: DirectRecatchEnv, blob: dict) -> None:
    for k in ENV_KEYS:
        if k not in blob:
            continue
        v = blob[k]
        if isinstance(getattr(env, k), np.ndarray) and v is not None:
            setattr(env, k, np.asarray(v, np.float32).copy())
        else:
            setattr(env, k, v)


def capture_bundle(env: DirectRecatchEnv) -> dict:
    return {"sim": capture_sim(env.sim), "env": capture_env(env)}


def restore_bundle(env: DirectRecatchEnv, bundle: dict) -> np.ndarray:
    restore_sim(env.sim, bundle["sim"])
    restore_env(env, bundle["env"])
    # Traces are not part of physics restore; clear so B metrics are local.
    env.action_trace = []
    env.opening_trace = []
    return env.observe()


def physical_features(sim) -> dict[str, Any]:
    k = sample_kin(sim)
    js = jaw_state(sim)
    pb = pad_bilateral(sim)
    pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, 0.095], float)
    # Capture region: grasp point near object center (P2-ish axial 0)
    from data_generation.oracles.plan_c.future_trajectory import grasp_point
    p_g = grasp_point(k["p_obj"], k["u_obj"], 0.0)
    dist = float(np.linalg.norm(p_g - pinch))
    v_rel = k["v_obj"] - k["v_hand"]
    w_rel = k["w_obj"] - k["w_hand"]
    t_g = _time_to_ground_ballistic(float(k["obj_z"]), float(k["v_obj"][2]))
    # Simple intercept reachability proxy: distance / remaining flight
    reach_v = dist / max(float(t_g) if t_g is not None else 0.05, 0.05)
    return {
        "p_rel": (k["p_obj"] - k["p_hand"]).astype(float).tolist(),
        "u_obj": np.asarray(k["u_obj"], float).tolist(),
        "v_rel": v_rel.astype(float).tolist(),
        "w_rel": w_rel.astype(float).tolist(),
        "v_hand": np.asarray(k["v_hand"], float).tolist(),
        "v_obj": np.asarray(k["v_obj"], float).tolist(),
        "opening_m": float(js["opening_m"]),
        "need_clear": float(js["need_clear"]),
        "dist_capture": dist,
        "t_ground": None if t_g is None else float(t_g),
        "reach_vreq": float(reach_v),
        "obj_z": float(k["obj_z"]),
        "bilateral": bool(pb["bilateral"]),
        "any_pad": bool(pb["any_pad"]),
        "fnL": float(pb["fnL"]),
        "fnR": float(pb["fnR"]),
        "lat": float(js["lateral_offset"]),
        "ax": float(js["axial_from_pinch"]),
    }


def feat_delta(a: dict, c: dict) -> dict:
    keys = ("dist_capture", "t_ground", "reach_vreq", "opening_m", "obj_z", "lat", "ax")
    out = {}
    for k in keys:
        va, vc = a.get(k), c.get(k)
        if va is None or vc is None:
            out[k] = None
        else:
            out[k] = float(vc) - float(va)
    # relative speed magnitude
    def nrm(v):
        return float(np.linalg.norm(np.asarray(v, float)))
    out["v_rel_norm"] = nrm(c.get("v_rel")) - nrm(a.get("v_rel"))
    out["w_rel_norm"] = nrm(c.get("w_rel")) - nrm(a.get("w_rel"))
    out["v_hand_norm"] = nrm(c.get("v_hand")) - nrm(a.get("v_hand"))
    return out
