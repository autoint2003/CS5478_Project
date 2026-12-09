"""Opening / closure latency under the R0/R4 legal controller."""

from __future__ import annotations

import json

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state, measure_actuator_response
from data_generation.oracles.plan_c.future_trajectory import hold_action
from envs.simulation.ground_sim import make_ground_sim
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.recatch.r5_predetach.paths import R5_OUT
from training.recovery_execution import restore_ballistic


def measure_closure_latency(sim, *, drop_m: float = 0.008, max_s: float = 0.40) -> float | None:
    """Time for opening to fall by drop_m after a close command at 100 Hz (n_sub=5)."""
    open0 = float(jaw_state(sim)["opening_m"])
    t0 = float(sim.data.time)
    act = hold_action(1.0)
    while float(sim.data.time) - t0 < max_s:
        step_legal_nsub(sim, act, 5)
        if open0 - float(jaw_state(sim)["opening_m"]) >= drop_m - 1e-9:
            return float(sim.data.time) - t0
    return None


def measure_controller_timing(donors: list[dict], *, n: int = 24) -> dict:
    R5_OUT.mkdir(parents=True, exist_ok=True)
    sim, _ = make_ground_sim()
    open_ts = []
    close_ts = []
    for d in donors[:n]:
        try:
            m = measure_actuator_response(sim, d["snap_A"])
            oh = m.get("open_hold") or {}
            if oh.get("t_to_0p04") is not None:
                open_ts.append(float(oh["t_to_0p04"]))
        except Exception:
            pass
        restore_ballistic(sim, d["snap_A"])
        for _ in range(15):
            step_legal_nsub(sim, hold_action(-1.0), 5)
        ct = measure_closure_latency(sim)
        if ct is not None:
            close_ts.append(ct)
    out = {
        "n_open": len(open_ts),
        "n_close": len(close_ts),
        "open_t_to_0p04_mean": float(np.mean(open_ts)) if open_ts else None,
        "open_t_to_0p04_std": float(np.std(open_ts)) if open_ts else None,
        "gripper_closure_latency_s_mean": float(np.mean(close_ts)) if close_ts else None,
        "gripper_closure_latency_s_std": float(np.std(close_ts)) if close_ts else None,
        "controller": "step_legal / step_legal_nsub n_sub=5 (100 Hz)",
        "note": "Not assumed sequential; simultaneous open/track/close possible.",
    }
    (R5_OUT / "timing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return out
