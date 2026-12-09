"""Part F — Task-oriented potential + event rewards (time-scaled)."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, grasp_point, grasp_point_vel, pad_bilateral, sample_kin
from experiments.recatch.r0_direct_rl.paths import DT_POL


# Initial one-time event scales (not claimed optimal)
EVT_AIRBORNE = 2.0
EVT_STABLE = 5.0
EVT_LIFT = 5.0
EVT_SURVIVAL = 15.0
EVT_DROP = -10.0


def potential(sim) -> float:
    """Phi(s): higher is better capture geometry / relative motion."""
    k = sample_kin(sim)
    js = jaw_state(sim)
    pb = pad_bilateral(sim)
    pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
    p_g = grasp_point(k["p_obj"], k["u_obj"], 0.0)
    v_g = grasp_point_vel(k["v_obj"], k["w_obj"], k["u_obj"], 0.0)
    dist = float(np.linalg.norm(p_g - pinch))
    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    w_rel = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))
    # Capture-region proximity (pinch vs grasp point + lateral/axial jaw fit)
    phi = 0.0
    phi -= 2.0 * min(dist, 0.25)
    phi -= 0.8 * min(v_rel, 2.0)
    phi -= 0.15 * min(w_rel, 8.0)
    phi -= 1.5 * min(abs(float(js["lateral_offset"])), 0.05)
    phi -= 0.8 * min(abs(float(js["axial_from_pinch"])), 0.08)
    # Prefer opening that clears object without being fully open forever
    need = float(js["need_clear"])
    open_m = float(js["opening_m"])
    if open_m + 1e-6 < need * 0.85:
        phi -= 0.5 * (need * 0.85 - open_m)
    else:
        phi += 0.15 * min(js["jaw_clearance"], 0.02)
    if pb["bilateral"]:
        phi += 0.6
        phi += 0.4 * float(np.exp(-2.0 * v_rel))
    elif pb["any_pad"]:
        phi += 0.15
    # Match grasp-point velocity residual
    phi -= 0.3 * min(float(np.linalg.norm(v_g - k["v_hand"])), 2.0)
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
    """gamma*Phi' - Phi + events - penalties; dense terms × dt_pol for Hz invariance."""
    phi = potential(sim)
    # Potential shaping with γ≈1 over one step; use (Phi'-Phi) * scale
    r = (phi - prev_phi) * 1.0
    # Time-scaled dense contact / motion terms
    pb = pad_bilateral(sim)
    k = sample_kin(sim)
    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    dense = 0.0
    dense += 0.3 * float(pb["bilateral"])
    dense += 0.08 * float(pb["any_pad"] and not pb["bilateral"])
    dense += 0.4 * float(np.exp(-2.0 * v_rel))
    dense -= 0.05 * float(np.linalg.norm(np.asarray(a) - np.asarray(prev_a)))
    # Force penalty (bounded)
    fn = float(pb["fnL"] + pb["fnR"])
    if fn > 45.0:
        dense -= 0.02 * min(fn - 45.0, 80.0)
    r += dense * DT_POL

    # One-time events (not dt-scaled)
    if events.get("airborne_recatch"):
        r += EVT_AIRBORNE
    if events.get("stable_recatch"):
        r += EVT_STABLE
    if events.get("lift_success"):
        r += EVT_LIFT
    if events.get("survival_12s"):
        r += EVT_SURVIVAL
    if events.get("drop"):
        r += EVT_DROP

    # Anti-hacking: punish intentional release after effective bilateral
    if info.get("punish_release"):
        r -= 3.0
    if info.get("punish_flicker_open"):
        r -= 0.5 * DT_POL

    info["phi"] = phi
    return float(r)


def reward_docs() -> dict:
    return {
        "structure": "r = (Phi' - Phi) + dense*dt_pol + events - penalties",
        "events": {
            "airborne_recatch": EVT_AIRBORNE,
            "stable_recatch": EVT_STABLE,
            "lift_success": EVT_LIFT,
            "survival_12s": EVT_SURVIVAL,
            "drop": EVT_DROP,
        },
        "dt_pol": DT_POL,
        "anti_hacking": [
            "release_after_effective_bilateral",
            "flicker_open_while_bilateral",
            "excessive_contact_force",
            "action_jerk",
        ],
    }
