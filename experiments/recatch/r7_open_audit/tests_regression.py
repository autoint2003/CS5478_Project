"""R7 regression tests — run before training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from controllers.recovery.action_map import TAU_SECURE, grip_tau
from data_generation.oracles.plan_c.future_trajectory import hold_action, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r6_intercept.contracts import done_for_bootstrap, strict_detach_ok
from experiments.recatch.r7_open_audit.finger_fix import project_fingers_legal
from experiments.recatch.r7_open_audit.grip_map import (
    grip_tau_legacy,
    grip_tau_symmetric,
)
from experiments.recatch.r7_open_audit.paths import R6_CURR, R7_OUT
from experiments.recatch.r7_open_audit.step import legacy_tau_matches_action_map, step_legal_nsub_r7


def _pass(name: str, ok: bool, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)
    return ok


def test_bootstrap():
    ok = done_for_bootstrap(True, False) == 1.0 and done_for_bootstrap(False, True) == 0.0
    return _pass("bootstrap", ok)


def test_legacy_map_unchanged():
    ok = legacy_tau_matches_action_map()
    pts = {a: grip_tau_legacy(a) for a in (-1.0, 0.0, 1.0)}
    ok = ok and abs(pts[-1.0] - 2.0) < 1e-9 and abs(pts[1.0] - TAU_SECURE) < 1e-9
    return _pass("legacy_map_endpoints", ok, str(pts))


def test_symmetric_map():
    pts = {a: grip_tau_symmetric(a, tau_abs=18.0) for a in (-1.0, 0.0, 1.0)}
    ok = abs(pts[-1.0] - 18.0) < 1e-9 and abs(pts[0.0]) < 1e-9 and abs(pts[1.0] + 18.0) < 1e-9
    return _pass("symmetric18_endpoints", ok, str(pts))


def test_xml_allows_18():
    sim, _ = make_ground_sim()
    lo, hi = float(sim.ids.ctrl_low[7]), float(sim.ids.ctrl_high[7])
    ok = lo <= -18.0 and hi >= 18.0 and lo <= -50.0 + 1e-9 and hi >= 50.0 - 1e-9
    return _pass("xml_ctrlrange_allows_18", ok, f"ctrl=[{lo},{hi}]")


def test_tau_open_is_software():
    """Historical +2 is not the XML limit."""
    sim, _ = make_ground_sim()
    hi = float(sim.ids.ctrl_high[7])
    ok = abs(grip_tau(-1.0) - 2.0) < 1e-9 and hi >= 50.0 - 1e-6
    return _pass("TAU_OPEN_software_not_xml", ok, f"grip_tau(-1)={grip_tau(-1.0)} xml_hi={hi}")


def test_legalize_does_not_preopen():
    """Projection clips illegal qpos; does not set a capture aperture."""
    import mujoco
    import pickle

    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    sim, _ = make_ground_sim()
    from experiments.recatch.r6_intercept.snap import restore_r6_snap
    restore_r6_snap(sim, phys[0]["snap"])
    info = project_fingers_legal(sim)
    o = float(sample_kin(sim)["opening"])
    # After legalize: at/near closed joint limit, not pre-opened
    ok = o < 0.005 and not info["after"]["finger_joint1"]["below_limit"]
    return _pass("legalize_no_preopen", ok, f"opening={o:.5f} proj={info['projected']}")


def test_symmetric_opens_faster_than_legacy2():
    import pickle
    from experiments.recatch.r6_intercept.snap import restore_r6_snap

    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    sim, _ = make_ground_sim()
    # legalize then open with legacy +2 vs symmetric +18
    times = {}
    for name, gmap in (("legacy", "legacy"), ("sym", "symmetric18")):
        restore_r6_snap(sim, phys[0]["snap"])
        project_fingers_legal(sim)
        t_20 = None
        for i in range(40):
            a = hold_action(-1.0)
            step_legal_nsub_r7(sim, a, 5, grip_map=gmap)
            o = float(sample_kin(sim)["opening"])
            if t_20 is None and o >= 0.02:
                t_20 = (i + 1) * 0.01
                break
        times[name] = t_20
    ok = times["sym"] is not None and (times["legacy"] is None or times["sym"] < times["legacy"] - 1e-9)
    return _pass("sym18_faster_than_legacy2", ok, str(times))


def test_close_endpoint_unchanged():
    sim, _ = make_ground_sim()
    a = hold_action(1.0)
    step_legal_nsub_r7(sim, a, 5, grip_map="symmetric18")
    ok = abs(float(sim.data.ctrl[7]) - TAU_SECURE) < 1e-6
    return _pass("close_endpoint_minus18", ok, f"ctrl7={sim.data.ctrl[7]}")


def test_strict_detach_still_rejects_pad():
    ok, reason = strict_detach_ok(
        bilateral=False, any_pad=True, housing=0, obj_z=0.4, v_obj=[0, 0, -1], force_detached=True,
    )
    return _pass("strict_detach_rejects_pad", (not ok) and reason == "pad_contact", reason)


def test_physical_model_untouched():
    """XML forcerange still ±50; we do not rewrite assets."""
    xml = (ROOT / "assets" / "panda_torque.xml").read_text(encoding="utf-8")
    ok = 'name="actuator8" tendon="split" gear="1" ctrlrange="-50 50" forcerange="-50 50"' in xml
    return _pass("xml_actuator_unchanged", ok)


def run_all() -> dict:
    R7_OUT.mkdir(parents=True, exist_ok=True)
    tests = [
        test_bootstrap,
        test_legacy_map_unchanged,
        test_symmetric_map,
        test_xml_allows_18,
        test_tau_open_is_software,
        test_legalize_does_not_preopen,
        test_symmetric_opens_faster_than_legacy2,
        test_close_endpoint_unchanged,
        test_strict_detach_still_rejects_pad,
        test_physical_model_untouched,
    ]
    results = []
    for fn in tests:
        try:
            results.append(bool(fn()))
        except Exception as e:
            print("FAIL", fn.__name__, str(e), flush=True)
            results.append(False)
    out = {"n": len(results), "passed": int(sum(results)), "all_ok": all(results)}
    (R7_OUT / "regression.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    if not out["all_ok"]:
        raise SystemExit(1)
    return out


if __name__ == "__main__":
    run_all()
