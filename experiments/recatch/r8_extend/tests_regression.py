"""R8 regression tests — run before training."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_generation.oracles.plan_c.future_trajectory import sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r6_intercept.snap import restore_r6_snap
from experiments.recatch.r7_open_audit.grip_map import grip_tau_symmetric
from experiments.recatch.r8_extend.env import InterceptEnvR8
from experiments.recatch.r8_extend.paths import R6_CURR, R7_CKPT, R8_OUT
from experiments.recatch.r8_extend.train import validate_resume


def _pass(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)
    return ok


def test_no_qpos_clip_on_reset():
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    sim, _ = make_ground_sim()
    env = InterceptEnvR8(sim, legalize_fingers=False, clear_close_latch=True)
    restore_r6_snap(sim, phys[0]["snap"])
    import mujoco
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")
    q_before = float(sim.data.qpos[sim.model.jnt_qposadr[jid]])
    env.reset(phys[0])
    q_after = float(sim.data.qpos[sim.model.jnt_qposadr[jid]])
    # Must not project negative qpos up to 0
    if q_before < -1e-6:
        ok = abs(q_after - q_before) < 1e-9 or q_after < -1e-6
    else:
        ok = True
    return _pass("no_qpos_clip_on_reset", ok, f"q_before={q_before:.5f} q_after={q_after:.5f}")


def test_latch_clear_only():
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    sim, _ = make_ground_sim()
    env = InterceptEnvR8(sim, clear_close_latch=True)
    env.reset(phys[0])
    ok = abs(float(sim.data.ctrl[7])) < 1e-9
    return _pass("latch_cleared_on_reset", ok, f"ctrl7={sim.data.ctrl[7]}")


def test_symmetric_map():
    ok = abs(grip_tau_symmetric(-1.0) - 18.0) < 1e-9 and abs(grip_tau_symmetric(1.0) + 18.0) < 1e-9
    return _pass("symmetric18", ok)


def test_checkpoint_resume():
    blob = torch.load(R7_CKPT, map_location="cpu", weights_only=False)
    v = validate_resume(blob)
    return _pass("ckpt_resume_complete", v["ok"], str(v))


def test_xml_unchanged():
    xml = (ROOT / "assets" / "panda_torque.xml").read_text(encoding="utf-8")
    ok = 'name="actuator8" tendon="split" gear="1" ctrlrange="-50 50" forcerange="-50 50"' in xml
    return _pass("xml_unchanged", ok)


def run_all() -> dict:
    R8_OUT.mkdir(parents=True, exist_ok=True)
    tests = [
        test_no_qpos_clip_on_reset,
        test_latch_clear_only,
        test_symmetric_map,
        test_checkpoint_resume,
        test_xml_unchanged,
    ]
    results = []
    for fn in tests:
        try:
            results.append(bool(fn()))
        except Exception as e:
            print("FAIL", fn.__name__, e, flush=True)
            results.append(False)
    out = {"n": len(results), "passed": int(sum(results)), "all_ok": all(results)}
    (R8_OUT / "regression.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    if not out["all_ok"]:
        raise SystemExit(1)
    return out


if __name__ == "__main__":
    run_all()
