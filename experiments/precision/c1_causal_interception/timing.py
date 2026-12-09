"""Part B — Timing and physical feasibility from matched detach roots."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import measure_actuator_response
from data_generation.oracles.plan_c.future_trajectory import (
    hold_action,
    pad_bilateral,
    record_no_intervention_future,
    sample_kin,
)
from data_generation.oracles.plan_c.interception import finger_opening_m
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c1_causal_interception.paths import HAND_V_MAX
from training.recovery_execution import restore_ballistic


def measure_root_timing(sim, snap, *, cfg: dict | None = None) -> dict[str, Any]:
    """Common causal start = restored root snap (post-impact detach entry).

    Roots already encode a fixed branch (prefer A). Online policies do not re-select snaps.
    Event times below are relative to this common start unless noted.
    """
    del cfg
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    k0 = sample_kin(sim)
    pb0 = pad_bilateral(sim)
    t_start = float(sim.data.time)

    # Actuator response from this snap
    act = measure_actuator_response(sim, snap, max_s=0.35)

    # No-intervention future for time-to-ground / free-flight window
    future = record_no_intervention_future(sim, snap, max_s=0.90)
    t_ground = future.get("t_ground_drop")
    t_free = future.get("first_contact_free_t")

    # Closure latency: command close from open-ish, measure opening drop / contact
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    # force open briefly
    for _ in range(4):
        a = hold_action(-1.0)
        a[6] = -1.0
        step_legal(sim, a)
    open_cmd_t = float(sim.data.time)
    open_at_cmd = finger_opening_m(sim)
    for _ in range(20):
        a = hold_action(1.0)
        a[6] = 1.0
        step_legal(sim, a)
        if finger_opening_m(sim) <= open_at_cmd - 0.008:
            break
    close_latency = float(sim.data.time) - open_cmd_t

    # Tracking lag diagnostic: max legal chase for 100 ms, measure displacement
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    k_a = sample_kin(sim)
    p0 = k_a["p_hand"].copy()
    for _ in range(5):
        a = np.zeros(7, np.float32)
        a[2] = 1.0
        a[6] = -1.0
        step_legal(sim, a)
    k_b = sample_kin(sim)
    disp = float(np.linalg.norm(k_b["p_hand"] - p0))
    v_mean = float(np.linalg.norm(k_b["v_hand"]))
    # Rough accel proxy from 0.1 s burst
    accel_proxy = (v_mean - float(np.linalg.norm(k_a["v_hand"]))) / 0.10

    intercept_window = None
    if t_ground is not None:
        intercept_window = max(0.0, float(t_ground) - float(close_latency) - 0.02)

    return {
        "t0_definition": "restore root snap (common causal start; no A–E reselection)",
        "start_bilateral": bool(pb0["bilateral"]),
        "start_any_pad": bool(pb0["any_pad"]),
        "start_obj_z": float(k0["obj_z"]),
        "start_v_obj_norm": float(np.linalg.norm(k0["v_obj"])),
        "start_v_rel_norm": float(np.linalg.norm(k0["v_obj"] - k0["v_hand"])),
        "t_contact_free_s": t_free,
        "t_ground_drop_s": t_ground,
        "object_time_to_ground_s": t_ground,
        "available_intercept_window_s": intercept_window,
        "gripper_closure_latency_s": float(close_latency),
        "open_t_to_0p04": act.get("open_hold", {}).get("t_to_0p04"),
        "open_rate_m_s": act.get("open_hold", {}).get("open_rate_m_s"),
        "max_v_hand_down": act.get("max_down", {}).get("max_v_hand"),
        "hand_v_cmd_limit": HAND_V_MAX,
        "hand_disp_0p1s_maxdown_m": disp,
        "hand_accel_proxy_mps2": float(accel_proxy),
        "ik_sat_note": "Cartesian TRACK + AIRBORNE_V3 clips; no separate IK solver — saturation = velocity/torque limits",
        "future_pure_free_flight": bool(future.get("pure_free_flight")),
        "timing_clock_note": (
            "Oracle first_bil_t and C0 t_first_recatch_s are both measured from the same "
            "root-snap restore (common causal start). They are comparable; they are NOT "
            "measured from initial ball impact unless the root snap is impact-coincident."
        ),
    }


def aggregate_timing(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}

    def mean(key):
        v = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.mean(v)) if v else None

    def pctl(key, q):
        v = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.percentile(v, q)) if v else None

    return {
        "n": len(rows),
        "t_ground_drop_s_mean": mean("t_ground_drop_s"),
        "t_ground_drop_s_p10": pctl("t_ground_drop_s", 10),
        "t_ground_drop_s_p90": pctl("t_ground_drop_s", 90),
        "t_contact_free_s_mean": mean("t_contact_free_s"),
        "available_intercept_window_s_mean": mean("available_intercept_window_s"),
        "gripper_closure_latency_s_mean": mean("gripper_closure_latency_s"),
        "open_t_to_0p04_mean": mean("open_t_to_0p04"),
        "hand_disp_0p1s_maxdown_m_mean": mean("hand_disp_0p1s_maxdown_m"),
        "hand_accel_proxy_mps2_mean": mean("hand_accel_proxy_mps2"),
        "max_v_hand_down_mean": mean("max_v_hand_down"),
        "start_v_rel_norm_mean": mean("start_v_rel_norm"),
        "pure_free_flight_rate": float(np.mean([bool(r.get("future_pure_free_flight")) for r in rows])),
        "clock_alignment": rows[0].get("timing_clock_note") if rows else None,
    }
