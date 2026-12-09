"""Part C — Causal observation for direct continuous recatch."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, pad_bilateral, sample_kin
from experiments.precision.c1_causal_interception.planner import _time_to_ground_ballistic
from experiments.precision.c1_causal_interception.prediction import predict_grasp

# Simulator-only features (forces): marked in OBS_META; still causal at runtime in MuJoCo.
SIM_ONLY = ("fnL", "fnR")

PRED_HORIZONS = (0.06, 0.12, 0.20)


def build_obs(sim, prev_a: np.ndarray, *, ctrl_state: dict | None = None) -> np.ndarray:
    """Compact physically scaled observation. No future tape / expert / root id."""
    k = sample_kin(sim)
    js = jaw_state(sim)
    pb = pad_bilateral(sim)
    Rh = np.asarray(k["R_hand"], float)
    p_rel = Rh.T @ (k["p_obj"] - k["p_hand"])
    v_rel = Rh.T @ (k["v_obj"] - k["v_hand"])
    w_rel = Rh.T @ (k["w_obj"] - k["w_hand"])
    u_hand = Rh.T @ k["u_obj"]
    g_hand = Rh.T @ np.array([0.0, 0.0, -1.0], float)
    pinch = k["p_hand"] + Rh @ np.array([0.0, 0.0, PINCH_Z], float)

    t_g = _time_to_ground_ballistic(float(k["obj_z"]), float(k["v_obj"][2]))
    t_g_f = 2.0 if t_g is None else float(np.clip(t_g, 0.0, 2.0))

    pred_feats = []
    for h in PRED_HORIZONS:
        pr = predict_grasp(k["p_obj"], k["v_obj"], k["w_obj"], k["u_obj"], 0.0, h, "P2")
        err = pr["p_grasp"] - pinch
        pred_feats.extend([*(Rh.T @ err), float(np.linalg.norm(pr["v_grasp"] - k["v_hand"]))])

    cs = ctrl_state or {}
    prev = np.asarray(prev_a, np.float32).reshape(7)
    # Physical scales: metres, m/s, rad/s — avoid hard clip of large velocities
    vec = np.concatenate([
        p_rel,                          # 3  object in hand frame
        u_hand,                         # 3
        v_rel,                          # 3
        w_rel,                          # 3
        k["v_obj"],                     # 3 world
        k["v_hand"],                    # 3
        k["w_obj"],                     # 3
        g_hand,                         # 3 gravity in hand
        [js["opening_m"], js["opening_vel"],
         js["lateral_offset"], js["axial_from_pinch"], js["jaw_clearance"]],
        [float(pb["nL"]), float(pb["nR"]), float(pb["bilateral"]), float(pb["any_pad"]),
         float(pb["fnL"]), float(pb["fnR"])],  # fn*: SIM_ONLY
        prev,
        [t_g_f, float(k["obj_z"]),
         float(cs.get("bil_run_s", 0.0)),
         float(cs.get("lost_run_s", 0.0)),
         float(cs.get("t_ep", 0.0)),
         float(cs.get("had_detach", 0.0)),
         float(cs.get("had_effective_bil", 0.0)),
         float(cs.get("stable", 0.0))],
        np.asarray(pred_feats, float),
    ]).astype(np.float32)
    return vec


# Layout: 24 kin + 5 jaw + 6 contact + 7 prev_a + 8 ctrl + 12 P2 = 62
OBS_DIM = 62


def obs_meta() -> dict[str, Any]:
    return {
        "obs_dim": OBS_DIM,
        "sim_only_features": list(SIM_ONLY),
        "p2_horizons_s": list(PRED_HORIZONS),
        "notes": (
            "P2 features are causal ballistic aids, not motion commands. "
            "fnL/fnR are MuJoCo contact forces (simulator-only)."
        ),
    }
