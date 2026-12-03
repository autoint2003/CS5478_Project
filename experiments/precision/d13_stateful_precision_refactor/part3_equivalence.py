"""Part 3 — On-policy equivalence: production Oracle vs TX-patched Oracle."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.oracles.precision.state_machine import run_precision
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d13_stateful_precision_refactor.io_util import write_json
from experiments.precision.d13_stateful_precision_refactor.on_policy_patch import (
    assert_dualloop_unit_equivalence,
    patched_on_policy_controllers,
)
from experiments.precision.d13_stateful_precision_refactor.paths import (
    ACTION_ATOL,
    ACTION_RTOL,
    MANIFEST_045,
    OUT,
)
from experiments.precision.d13_stateful_precision_refactor.precision_state import (
    initialize_precision_state,
    serialize_precision_state,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)


def _pick_family_ics() -> list[dict]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by: dict[str, list] = {}
    for r in train:
        by.setdefault(str(r.get("family")), []).append(r)
    out = []
    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        pool = sorted(by.get(fam) or [], key=lambda r: int(r.get("n_motion") or 10**9))
        if pool:
            out.append(pool[0])
    return out


def _actions_equiv(a0: list, a1: list) -> dict[str, Any]:
    if len(a0) != len(a1):
        return {"pass": False, "equal_len": False, "n0": len(a0), "n1": len(a1)}
    mism = []
    mx = 0.0
    for t, (x, y) in enumerate(zip(a0, a1)):
        d = float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float))))
        mx = max(mx, d)
        if not np.allclose(x, y, atol=ACTION_ATOL, rtol=ACTION_RTOL):
            mism.append(t)
    return {
        "pass": len(mism) == 0,
        "equal_len": True,
        "n": len(a0),
        "n_mismatch": len(mism),
        "first_mismatch_t": mism[0] if mism else None,
        "max_abs": mx,
    }


def _success_new(res) -> bool:
    if res is None:
        return False
    hand = getattr(res, "handoff", None) or {}
    if isinstance(hand, dict) and hand.get("SUCCESS_NEW"):
        return True
    return bool(getattr(res, "success_new", False))


def _phases(res) -> list:
    return list(getattr(res, "phases", None) or [])


def run_production_oracle(env, blob):
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    res = run_precision(env, blob, "D", production_cfg())
    restore_default_dynamics(env.sim, defaults)
    return res


def run_patched_oracle(env, blob):
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    with patched_on_policy_controllers():
        res = run_precision(env, blob, "D", production_cfg())
    restore_default_dynamics(env.sim, defaults)
    return res


def run_on_policy_equivalence() -> dict[str, Any]:
    unit = assert_dualloop_unit_equivalence(n=60, seed=13)
    write_json(OUT / "DUALLOOP_UNIT_EQUIVALENCE.json", unit)

    # PrecisionState roundtrip smoke
    st0 = initialize_precision_state(plan_id="D", action_budget=2500)
    st0.done_dx = True
    st0.dualloop.ctl.reset(a0=0.7, fn0=5.0, fn_target=6.5)
    st0.dualloop.ctl.slip.stick_count = 3
    ser_path = OUT / "precision_state_roundtrip.json"
    serialize_precision_state(st0, ser_path)
    st1 = st0.clone()
    clone_ok = (
        st1.done_dx
        and abs(st1.dualloop.ctl.force.a - 0.7) < 1e-12
        and st1.dualloop.ctl.slip.stick_count == 3
        and st1 is not st0
        and st1.dualloop.ctl is not st0.dualloop.ctl
    )
    write_json(
        OUT / "PRECISION_STATE_CLONE_RESTORE.json",
        {
            "clone_ok": clone_ok,
            "serialized": str(ser_path).replace("\\", "/"),
            "fields_documented": list(st0.to_serializable().keys()),
        },
    )

    path_map = load_ic_path_map()
    env = make_env()
    rows = []
    all_pass = bool(unit["pass"] and clone_ok)

    for row in _pick_family_ics():
        tid = row["traj_id"]
        fam = str(row.get("family"))
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D13 P3] on-policy equiv {fam} {tid}", flush=True)

        # Same entrypoint, same IC: production vs TX-patched DualLoop/HoldMode
        res0 = run_production_oracle(env, blob)
        res1 = run_patched_oracle(env, blob)

        a0 = list(getattr(res0, "actions", None) or [])
        a1 = list(getattr(res1, "actions", None) or [])
        eq = _actions_equiv(a0, a1)
        sn0 = _success_new(res0)
        sn1 = _success_new(res1)
        ph0 = _phases(res0)
        ph1 = _phases(res1)
        status0 = getattr(res0, "status", None)
        status1 = getattr(res1, "status", None)
        phases_eq = ph0 == ph1
        status_eq = status0 == status1

        ok = bool(eq["pass"] and sn0 == sn1 and phases_eq and status_eq)
        all_pass = all_pass and ok
        rows.append(
            {
                "family": fam,
                "traj_id": tid,
                "pass": ok,
                "actions": eq,
                "success_new_prod": sn0,
                "success_new_tx": sn1,
                "status_prod": status0,
                "status_tx": status1,
                "phases_equal": phases_eq,
                "n_prod_actions": len(a0),
                "n_tx_actions": len(a1),
                "phases_sample": ph0[:20],
                "terminal_n_actions_match": len(a0) == len(a1),
            }
        )
        print(
            f"  pass={ok} n={eq.get('n')} max_abs={eq.get('max_abs')} "
            f"SN {sn0}->{sn1} phases_eq={phases_eq}",
            flush=True,
        )

    out = {
        "all_pass": all_pass,
        "dualloop_unit": unit,
        "clone_ok": clone_ok,
        "rows": rows,
        "atol": ACTION_ATOL,
        "rtol": ACTION_RTOL,
        "note": (
            "A = production run_precision; B = run_precision with DualLoop/HoldMode "
            "propose→commit_on_policy patch. Compare action tape, phases, status, "
            "SUCCESS_NEW. (record_d_expert step counts differ due to Stage-1 live "
            "eligibility step_legal traffic — not used as the A/B tape.)"
        ),
        "stop_if_fail": True,
    }
    write_json(OUT / "ON_POLICY_EQUIVALENCE.json", out)
    return out
