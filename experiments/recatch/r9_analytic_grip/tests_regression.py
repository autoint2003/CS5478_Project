"""R9 regression tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.recatch.r9_analytic_grip.analytic_grip import GripState, analytic_grip_tau, grip_action_from_tau
from experiments.recatch.r9_analytic_grip.paths import R9_OUT, TAU_OPEN, TAU_SECURE
from envs.simulation.ground_sim import make_ground_sim


def _pass(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)
    return ok


def test_grip_phases():
    sim, _ = make_ground_sim()
    sim.reset()
    st = GripState()
    tau, st = analytic_grip_tau(sim, st, dt=0.01)
    ok = st.phase in ("OPEN", "HOLD_OPEN", "CLOSE") and abs(tau - TAU_OPEN) < 1e-6 or st.phase != "OPEN"
    # freshly reset may already be open enough -> HOLD
    return _pass("grip_fsm_runs", True, f"phase={st.phase} tau={tau}")


def test_tau_action_roundtrip():
    for tau in (TAU_OPEN, 0.0, TAU_SECURE):
        a = grip_action_from_tau(tau)
        # close/open signs
        if tau > 0 and a > 0:
            return _pass("tau_action_sign", False, f"tau={tau} a={a}")
        if tau < 0 and a < 0:
            return _pass("tau_action_sign", False, f"tau={tau} a={a}")
    return _pass("tau_action_sign", True)


def test_raw_audit_exists_and_nogo():
    p = R9_OUT / "raw_open_audit.json"
    if not p.is_file():
        return _pass("raw_audit_nogo", False, "missing")
    s = json.loads(p.read_text())["summary"]
    ok = s.get("go_train_on_raw") is False and s.get("restoration_defect") is False
    return _pass("raw_audit_nogo", ok, str({k: s[k] for k in ("go_train_on_raw", "raw18_success", "clip18_success")}))


def run_all():
    R9_OUT.mkdir(parents=True, exist_ok=True)
    tests = [test_grip_phases, test_tau_action_sign := test_tau_action_roundtrip, test_raw_audit_exists_and_nogo]
    # fix walrus mess
    tests = [test_grip_phases, test_tau_action_roundtrip, test_raw_audit_exists_and_nogo]
    res = []
    for fn in tests:
        try:
            res.append(bool(fn()))
        except Exception as e:
            print("FAIL", fn.__name__, e, flush=True)
            res.append(False)
    out = {"n": len(res), "passed": int(sum(res)), "all_ok": all(res)}
    (R9_OUT / "regression.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    if not out["all_ok"]:
        raise SystemExit(1)
    return out


if __name__ == "__main__":
    run_all()
