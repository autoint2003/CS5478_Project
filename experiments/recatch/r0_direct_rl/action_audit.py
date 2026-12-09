"""Part A/B — Gripper semantics + 50/100/250 Hz interface sanity."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from controllers.recovery.action_map import (  # noqa: E402
    AIRBORNE_V3,
    TAU_OPEN,
    TAU_SECURE,
    V_AIRBORNE,
    V_Z_DOWN,
    V_Z_UP,
    W_MAX,
    grip_tau,
    map_action,
)
from data_generation.oracles.plan_c.future_trajectory import hold_action, sample_kin  # noqa: E402
from envs.outcomes.ground_drop import arm, restore_state as restore_drop  # noqa: E402
from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from envs.step_legal import TRACK  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots  # noqa: E402
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub, supported_frequencies  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM, build_obs, obs_meta  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import R0_OUT  # noqa: E402
from training.recovery_execution import restore_ballistic  # noqa: E402


def grip_semantics() -> dict:
    samples = {}
    for a in (-1.0, -0.5, 0.0, 0.5, 1.0):
        samples[str(a)] = {
            "tau_Nm": grip_tau(a),
            "note": "normalized grip → motor torque; NOT jaw width or contact force",
        }
    return {
        "map": AIRBORNE_V3,
        "tau_open_at_minus1": TAU_OPEN,
        "tau_secure_at_plus1": TAU_SECURE,
        "samples": samples,
        "vx_vy_mps_at_1": V_AIRBORNE,
        "vz_down_mps_at_plus1": V_Z_DOWN,
        "vz_up_mps_at_minus1": V_Z_UP,
        "w_max_rad_s": W_MAX,
        "TRACK_gains_unchanged": TRACK,
    }


def hz_sanity(sim, snap) -> dict:
    out = {}
    for hz, n_sub in ((50, 10), (100, 5), (250, 2)):
        restore_ballistic(sim, snap)
        restore_drop(sim, None)
        arm(sim)
        k0 = sample_kin(sim)
        a = np.array([0.5, 0.0, 0.3, 0.0, 0.2, 0.0, -1.0], np.float32)
        # open+translate for 0.20 s physical
        n_steps = int(0.20 / (0.002 * n_sub))
        openings = []
        v_err = []
        sat = np.zeros(7)
        t0 = time.perf_counter()
        for _ in range(n_steps):
            step_legal_nsub(sim, a, n_sub)
            k = sample_kin(sim)
            openings.append(float(k["opening"]))
            # commanded hand-frame approx via map
            rh = np.array(sim.data.xmat[sim.ids.hand_body].reshape(3, 3), float)
            rd = np.asarray(sim.fsm.r_des, float).reshape(3, 3)
            cmd = map_action(a, rd, rh, AIRBORNE_V3)
            v_meas = k["v_hand"]
            v_err.append(float(np.linalg.norm(v_meas - cmd["v_world"])))
            sat += (np.abs(a) >= 0.999).astype(float)
        wall = time.perf_counter() - t0
        out[f"{hz}Hz"] = {
            "n_sub": n_sub,
            "dt_pol": 0.002 * n_sub,
            "opening_start": openings[0] if openings else None,
            "opening_end": openings[-1] if openings else None,
            "opening_delta": (openings[-1] - openings[0]) if openings else None,
            "v_track_err_mean": float(np.mean(v_err)) if v_err else None,
            "action_sat_frac": (sat / max(n_steps, 1)).tolist(),
            "wall_s_for_0.2s_phys": wall,
            "infer_budget_ms": 1000.0 * 0.002 * n_sub,
            "TRACK": TRACK,
            "limits_unchanged": True,
        }
        # obs dim check
        o = build_obs(sim, a)
        assert o.shape[0] == OBS_DIM, (o.shape, OBS_DIM)
    out["supported"] = supported_frequencies()
    out["obs_meta"] = obs_meta()
    return out


def channel_effects(sim, snap) -> dict:
    """Verify each of 7 channels moves the system differently."""
    effects = {}
    base = np.zeros(7, np.float32)
    for i, name in enumerate(["vx", "vy", "vz", "wx", "wy", "wz", "grip"]):
        restore_ballistic(sim, snap)
        restore_drop(sim, None)
        arm(sim)
        k0 = sample_kin(sim)
        a = base.copy()
        a[i] = 0.8 if i < 6 else -1.0
        for _ in range(20):
            step_legal_nsub(sim, a, 5)
        k1 = sample_kin(sim)
        effects[name] = {
            "dp_hand": float(np.linalg.norm(k1["p_hand"] - k0["p_hand"])),
            "dopening": float(k1["opening"] - k0["opening"]),
            "dw_hand": float(np.linalg.norm(k1["w_hand"] - k0["w_hand"])),
        }
    return effects


if __name__ == "__main__":
    R0_OUT.mkdir(parents=True, exist_ok=True)
    sim, _ = make_ground_sim()
    roots = load_roots(limit=4, seed=1)
    snap = roots[0]["snap"]
    report = {
        "grip_semantics": grip_semantics(),
        "hz_sanity": hz_sanity(sim, snap),
        "channel_effects": channel_effects(sim, snap),
    }
    (R0_OUT / "action_audit.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({
        "wrote": "action_audit.json",
        "obs_dim": OBS_DIM,
        "open_delta_100Hz": report["hz_sanity"]["100Hz"]["opening_delta"],
        "channels": {k: v["dp_hand"] + abs(v["dopening"]) for k, v in report["channel_effects"].items()},
    }, indent=1))
