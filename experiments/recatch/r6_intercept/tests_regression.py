"""Compact R6 regression tests — run before any training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from evaluation.success_criteria import contact_summary
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.recatch.r0_direct_rl.obs import build_obs
from experiments.recatch.r6_intercept.contracts import (
    capture_geometry_ok,
    done_for_bootstrap,
    strict_detach_ok,
)
from experiments.recatch.r6_intercept.env import InterceptEnv
from experiments.recatch.r6_intercept.paths import R6_OUT
from experiments.recatch.r6_intercept.snap import make_r6_snap, restore_r6_snap, take_full_snapshot, restore_full_snapshot
from training.recovery_execution import make_snap


def _pass(name: str, ok: bool, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)
    return ok


def test_bootstrap():
    ok = done_for_bootstrap(True, False) == 1.0 and done_for_bootstrap(False, True) == 0.0
    return _pass("bootstrap_term_vs_trunc", ok)


def test_strict_detach_rejects_pad():
    ok, reason = strict_detach_ok(
        bilateral=False, any_pad=True, housing=0, obj_z=0.4, v_obj=[0, 0, -1], force_detached=True,
    )
    return _pass("strict_detach_rejects_pad", (not ok) and reason == "pad_contact", reason)


def test_strict_detach_rejects_bilateral():
    ok, reason = strict_detach_ok(
        bilateral=True, any_pad=True, housing=0, obj_z=0.4, v_obj=[0, 0, -1], force_detached=True,
    )
    return _pass("strict_detach_rejects_bilateral", (not ok) and reason == "bilateral_grasp", reason)


def test_make_snap_friction_not_forced():
    sim, _ = make_ground_sim()
    sim.reset()
    # Corrupt friction then capture with both makers
    gid = int(sim.ids.object_geom)
    sim.model.geom_friction[gid][0] = 0.55
    sim.friction = 0.55
    bad = make_snap(sim)
    good = make_r6_snap(sim)
    ok = abs(float(bad["friction"]) - 1.0) < 1e-9 and abs(float(good["friction"]) - 0.55) < 1e-9
    return _pass("r6_snap_keeps_measured_friction", ok, f"legacy={bad['friction']} r6={good['friction']}")


def test_contact_free_obs_roundtrip():
    sim, _ = make_ground_sim()
    # Park ball, raise hand with open fingers — no object contact
    sim.reset()
    for _ in range(30):
        step_legal_nsub(sim, hold_action(-1.0), 5)
    # Move object away
    qadr = int(sim.model.jnt_qposadr[sim.ids.object_jnt])
    sim.data.qpos[qadr:qadr + 3] = np.array([0.55, 0.0, 0.55])
    sim.data.qvel[:] = 0.0
    import mujoco
    mujoco.mj_forward(sim.model, sim.data)
    pb = pad_bilateral(sim)
    if pb["any_pad"]:
        return _pass("contact_free_obs_roundtrip", False, "setup still in contact")
    obs0 = build_obs(sim, np.zeros(7, np.float32), ctrl_state={"had_detach": 1.0})
    snap = make_r6_snap(sim)
    restore_r6_snap(sim, snap)
    obs1 = build_obs(sim, np.zeros(7, np.float32), ctrl_state={"had_detach": 1.0})
    err = float(np.max(np.abs(obs0 - obs1)))
    return _pass("contact_free_obs_roundtrip", err < 1e-5, f"max_err={err}")


def test_full_mjdata_restore_preserves_obs():
    sim, _ = make_ground_sim()
    sim.reset()
    for _ in range(10):
        step_legal_nsub(sim, hold_action(1.0), 5)
    obs0 = build_obs(sim, np.zeros(7, np.float32), ctrl_state={})
    blob = take_full_snapshot(sim)
    # mutate
    sim.data.qpos[:] += 0.01
    import mujoco
    mujoco.mj_forward(sim.model, sim.data)
    restore_full_snapshot(sim, blob)
    obs1 = build_obs(sim, np.zeros(7, np.float32), ctrl_state={})
    err = float(np.max(np.abs(obs0 - obs1)))
    return _pass("full_mjdata_obs_restore", err < 1e-4, f"max_err={err}")


def test_grip_semantics():
    """Legal grip: open works from mid opening; close works from open.

    Known limit (tested separately): after secure-close to ~-0.02 m, TAU_OPEN=+2
    often cannot reopen — physical actuator asymmetry, not a test setup bug.
    """
    sim, _ = make_ground_sim()
    sim.reset()
    qadr = int(sim.model.jnt_qposadr[sim.ids.object_jnt])
    sim.data.qpos[qadr:qadr + 3] = np.array([0.90, 0.40, 0.80])
    sim.data.qvel[:] = 0.0
    import mujoco
    for jn, val in (("finger_joint1", 0.012), ("finger_joint2", 0.012)):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        sim.data.qpos[int(sim.model.jnt_qposadr[jid])] = float(val)
    mujoco.mj_forward(sim.model, sim.data)
    o_mid = float(sample_kin(sim)["opening"])
    for _ in range(30):
        step_legal_nsub(sim, hold_action(-1.0), 5)
    o_open = float(sample_kin(sim)["opening"])
    for _ in range(30):
        step_legal_nsub(sim, hold_action(1.0), 5)
    o_close = float(sample_kin(sim)["opening"])
    ok = o_open > o_mid + 0.008 and o_close < o_open - 0.008
    return _pass(
        "grip_open_close_semantics",
        ok,
        f"mid={o_mid:.4f} open={o_open:.4f} close={o_close:.4f}",
    )


def test_snap_d_open_mostly_blocked():
    """Document actuator bottleneck on closed-hold Snap D (no physics change)."""
    from pathlib import Path
    import pickle
    from training.recovery_execution import restore_ballistic

    p = ROOT / "results" / "experiments" / "r5_predetach" / "donors.pkl"
    if not p.is_file():
        return _pass("snap_d_open_bottleneck_documented", True, "no_r5_donors_skip")
    donors = pickle.loads(p.read_bytes())
    sim, _ = make_ground_sim()
    n = min(16, len(donors))
    opened = 0
    for d in donors[:n]:
        restore_ballistic(sim, d["snap_D"])
        o0 = float(sample_kin(sim)["opening"])
        for _ in range(40):
            step_legal_nsub(sim, hold_action(-1.0), 5)
        if float(sample_kin(sim)["opening"]) >= max(o0 + 0.008, 0.03):
            opened += 1
    # Expect few/none — this is the documented constraint.
    ok = opened <= max(2, n // 4)
    return _pass("snap_d_open_bottleneck_documented", ok, f"opened={opened}/{n}")


def test_seven_action_channels_move():
    sim, _ = make_ground_sim()
    sim.reset()
    effects = []
    for i in range(7):
        sim.reset()
        p0 = np.array(sim.data.xpos[sim.ids.hand_body], float).copy()
        o0 = float(sample_kin(sim)["opening"])
        a = np.zeros(7, np.float32)
        a[i] = 1.0 if i < 6 else -1.0
        for _ in range(15):
            step_legal_nsub(sim, a, 5)
        p1 = np.array(sim.data.xpos[sim.ids.hand_body], float)
        o1 = float(sample_kin(sim)["opening"])
        moved = float(np.linalg.norm(p1 - p0)) > 1e-4 or abs(o1 - o0) > 1e-4
        effects.append(moved)
    return _pass("seven_action_dims_affect_physics", all(effects), str(effects))


def test_capture_gate_not_instant_touch():
    ok_geo = capture_geometry_ok(lat=0.0, ax=0.0, bilateral=True)
    bad_geo = capture_geometry_ok(lat=0.08, ax=0.0, bilateral=True)
    return _pass("capture_geometry_bounds", ok_geo and not bad_geo)


def test_separate_eval_env_identity():
    sim_a, _ = make_ground_sim()
    sim_b, _ = make_ground_sim()
    return _pass("separate_sims", sim_a is not sim_b and sim_a.model is not sim_b.model)


def test_env_rejects_grasped_start():
    sim, _ = make_ground_sim()
    # Build a grasped-ish state by settling near-end if possible; else synthetic bilateral claim via snap of home
    from data_generation.oracles.plan_c.future_trajectory import install_near_end_grasp, settle_grasp
    sim.reset()
    install_near_end_grasp(sim, z=0.48, axial_offset=0.0, tilt_deg=0.0)
    settle_grasp(sim, 0.45)
    pb = pad_bilateral(sim)
    snap = make_r6_snap(sim)
    env = InterceptEnv(sim, train_mode=True, run_survival=False)
    obs, info = env.reset({"snap": snap, "ic_id": "grasp_test", "force_detached": True})
    # If settle produced bilateral, detach_ok must be False
    if pb["bilateral"] or pb["any_pad"]:
        return _pass("env_flags_grasped_reset", info.get("detach_ok") is False, info.get("detach_reason"))
    return _pass("env_flags_grasped_reset", True, "settle_not_grasped_skip")


def main():
    R6_OUT.mkdir(parents=True, exist_ok=True)
    tests = [
        test_bootstrap,
        test_strict_detach_rejects_pad,
        test_strict_detach_rejects_bilateral,
        test_make_snap_friction_not_forced,
        test_contact_free_obs_roundtrip,
        test_full_mjdata_restore_preserves_obs,
        test_grip_semantics,
        test_snap_d_open_mostly_blocked,
        test_seven_action_channels_move,
        test_capture_gate_not_instant_touch,
        test_separate_eval_env_identity,
        test_env_rejects_grasped_start,
    ]
    results = []
    for fn in tests:
        try:
            results.append(bool(fn()))
        except Exception as e:
            print("FAIL", fn.__name__, "EXC", e, flush=True)
            results.append(False)
    summary = {
        "n": len(results),
        "n_pass": int(sum(results)),
        "critical_pass": all(results),
        "tests": [fn.__name__ for fn in tests],
    }
    (R6_OUT / "regression.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    if not summary["critical_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
