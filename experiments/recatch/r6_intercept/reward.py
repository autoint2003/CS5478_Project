"""Interception-focused reward. Episode ends at capture or failure."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import (
    PINCH_Z,
    grasp_point,
    grasp_point_vel,
    pad_bilateral,
    sample_kin,
)
from experiments.recatch.r6_intercept.paths import DT_POL

EVT_CAPTURE = 4.0
EVT_RECOVERABLE = 8.0  # analytic stable/lift bonus injected at terminal continuation
EVT_SURVIVAL = 12.0    # eval-only path may skip; train uses recoverable proxy
EVT_DROP = -8.0
EVT_EMPTY_CLOSE = -0.5


def potential(sim) -> float:
    k = sample_kin(sim)
    js = jaw_state(sim)
    pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
    p_g = grasp_point(k["p_obj"], k["u_obj"], 0.0)
    v_g = grasp_point_vel(k["v_obj"], k["w_obj"], k["u_obj"], 0.0)
    dist = float(np.linalg.norm(p_g - pinch))
    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    w_rel = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))
    phi = 0.0
    phi -= 2.2 * min(dist, 0.30)
    phi -= 0.9 * min(v_rel, 2.5)
    phi -= 0.12 * min(w_rel, 10.0)
    phi -= 1.5 * min(abs(float(js["lateral_offset"])), 0.05)
    phi -= 0.8 * min(abs(float(js["axial_from_pinch"])), 0.08)
    need = float(js["need_clear"])
    open_m = float(js["opening_m"])
    if open_m + 1e-6 < need * 0.85:
        phi -= 0.6 * (need * 0.85 - open_m)
    else:
        phi += 0.12 * min(float(js["jaw_clearance"]), 0.02)
    phi -= 0.35 * min(float(np.linalg.norm(v_g - k["v_hand"])), 2.5)
    return float(phi)


def step_reward(
    sim,
    *,
    prev_phi: float,
    prev_a: np.ndarray,
    a: np.ndarray,
    events: dict[str, bool],
    info: dict[str, Any],
) -> float:
    phi = potential(sim)
    r = (phi - prev_phi)
    pb = pad_bilateral(sim)
    k = sample_kin(sim)
    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    dense = 0.0
    # Approach / match — no repeated raw contact bonuses
    dense += 0.35 * float(np.exp(-2.0 * v_rel))
    dense -= 0.03 * float(np.linalg.norm(np.asarray(a[:6]) - np.asarray(prev_a[:6])))
    # Mild grip change cost only (do not punish fast hand motion)
    dense -= 0.02 * abs(float(a[6]) - float(prev_a[6]))
    r += dense * DT_POL

    if events.get("capture"):
        r += EVT_CAPTURE
    if events.get("recoverable"):
        r += EVT_RECOVERABLE
    if events.get("survival_12s"):
        r += EVT_SURVIVAL
    if events.get("drop"):
        r += EVT_DROP
    # Closing empty gripper
    if info.get("punish_empty_close"):
        r += EVT_EMPTY_CLOSE * DT_POL

    info["phi"] = phi
    return float(r)


def reward_docs() -> dict:
    return {
        "structure": "r = (Phi'-Phi) + dense*dt + capture/recoverable/drop events",
        "no_repeated_contact_bonus": True,
        "empty_close_penalty": True,
        "learned_episode_ends_at": "capture_or_failure",
        "analytic_quality_feedback": "recoverable via frozen analytic continuation",
        "events": {
            "capture": EVT_CAPTURE,
            "recoverable": EVT_RECOVERABLE,
            "survival_12s": EVT_SURVIVAL,
            "drop": EVT_DROP,
        },
    }
