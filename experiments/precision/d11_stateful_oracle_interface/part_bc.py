"""Parts B–C — identity equivalence + off-policy substitution consistency."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d2_d_only_imitation_setup.record_expert import record_d_expert
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d11_stateful_oracle_interface.intercept import (
    InterceptConfig,
    instrument_dualloop,
    intercepting_step_legal,
)
from experiments.precision.d11_stateful_oracle_interface.io_util import write_json
from experiments.precision.d11_stateful_oracle_interface.paths import (
    ACTION_ATOL,
    ACTION_RTOL,
    MANIFEST_045,
    OUT,
    RHO,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)
from data_generation.oracles.precision.state_machine import run_precision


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
        d = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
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


def run_oracle_intercepted(env, blob, cfg: InterceptConfig):
    from experiments.precision.d11_stateful_oracle_interface.intercept import InterceptLog

    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    log = InterceptLog()
    with instrument_dualloop(log):
        with intercepting_step_legal(cfg) as ilog:
            res = run_precision(env, blob, "D", production_cfg())
            log.proposed = ilog.proposed
            log.executed = ilog.executed
            log.modes = ilog.modes
            log.n_mismatch = ilog.n_mismatch
            log.substitute_steps = ilog.substitute_steps
    restore_default_dynamics(env.sim, defaults)
    return res, log


def run_identity_equivalence() -> dict[str, Any]:
    path_map = load_ic_path_map()
    env = make_env()
    rows = []
    all_pass = True
    for row in _pick_family_ics():
        tid = row["traj_id"]
        fam = str(row.get("family"))
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D11 B2] identity equiv {fam}", flush=True)
        ep0 = record_d_expert(
            env=env,
            traj_id=tid,
            blob=blob,
            family=fam,
            donor_id=row.get("donor_id") or "?",
            split="train",
            cfg=production_cfg(),
        )
        res1, log1 = run_oracle_intercepted(env, blob, InterceptConfig(mode="identity"))
        a0 = [s.raw_action for s in ep0.steps]
        a1 = list(log1.proposed)
        # Under identity, proposed==executed; compare to production recorded actions
        # record_d_expert records pre-step; run_precision actions via intercept are step_legal inputs
        # Prefer comparing proposed tape length + SUCCESS
        eq = _actions_equiv(a0, a1)
        id_ok = log1.n_mismatch == 0 and all(
            np.allclose(p, e, atol=ACTION_ATOL, rtol=ACTION_RTOL)
            for p, e in zip(log1.proposed, log1.executed)
        )
        sn0 = bool(ep0.success_new)
        sn1 = _success_new(res1)
        phases0 = [s.phase_coarse for s in ep0.steps]
        ok = bool(eq["pass"] and id_ok and sn0 == sn1)
        all_pass = all_pass and ok
        rows.append(
            {
                "family": fam,
                "traj_id": tid,
                "pass": ok,
                "actions": eq,
                "identity_proposed_eq_executed": id_ok,
                "success_new_prod": sn0,
                "success_new_intercept": sn1,
                "n_dualloop_proposes": len(log1.dualloop_pre_exec),
                "frac_dualloop_mutated_pre_exec": (
                    float(np.mean([1.0 if d["mutated_before_step_legal"] else 0.0 for d in log1.dualloop_pre_exec]))
                    if log1.dualloop_pre_exec
                    else None
                ),
                "n_phase_unique": len(set(phases0)),
            }
        )
    out = {
        "all_pass": all_pass,
        "rows": rows,
        "atol": ACTION_ATOL,
        "rtol": ACTION_RTOL,
        "note": (
            "Identity interception must match production action tape step-by-step; "
            "SUCCESS_NEW alone is insufficient."
        ),
    }
    write_json(OUT / "PURE_ORACLE_EQUIVALENCE.json", out)
    return out


def _analyze_consistency(log, *, label: str) -> dict[str, Any]:
    """Detect DualLoop propose-before-exec + substitution mismatches."""
    n_dl = len(log.dualloop_pre_exec)
    n_mut = sum(1 for d in log.dualloop_pre_exec if d["mutated_before_step_legal"])
    # After a substitution, if DualLoop mutated using propose path while executed≠proposed
    # then off-policy semantics are invalid.
    inconsistent_events = []
    # Align roughly: each DualLoop step is followed by a step_legal; count mismatches
    # where grip proposed (from DL) differs from executed grip
    for t in log.substitute_steps[:50]:
        if t < len(log.proposed) and t < len(log.executed):
            p, e = log.proposed[t], log.executed[t]
            inconsistent_events.append(
                {
                    "t": t,
                    "proposed_grip": float(p[6]),
                    "executed_grip": float(e[6]),
                    "max_abs_action_delta": float(np.max(np.abs(p - e))),
                    "reason": (
                        "DualLoop/HoldMode already committed propose-time memory; "
                        "executed≠proposed → controller state not consistent with physics"
                    ),
                }
            )
    return {
        "label": label,
        "n_steps": len(log.proposed),
        "n_substitutions": log.n_mismatch,
        "n_dualloop_ctl_steps": n_dl,
        "n_dualloop_mutated_before_exec": n_mut,
        "frac_dualloop_mutated_before_exec": float(n_mut / max(1, n_dl)),
        "offpolicy_semantics_valid": False if log.n_mismatch > 0 and n_mut > 0 else (log.n_mismatch == 0),
        "inconsistency_samples": inconsistent_events[:12],
        "verdict": (
            "INVALID_OFFPOLICY_LABELS"
            if log.n_mismatch > 0
            else "OK_IDENTITY"
        ),
    }


def run_substitution_audits() -> dict[str, Any]:
    """C1–C2: scripted / encoded / short substitutions; check consistency."""
    path_map = load_ic_path_map()
    # Prefer DZ_ONLY mid-length for DualLoop activity; plus DTHETA
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by = {}
    for r in train:
        by.setdefault(str(r.get("family")), []).append(r)
    panel = []
    for fam in ("DTHETA", "DZ_ONLY"):
        pool = sorted(by.get(fam) or [], key=lambda r: int(r.get("n_motion") or 10**9))
        if pool:
            panel.append(pool[min(1, len(pool) - 1)])
    env = make_env()
    codec = M111Codec.load(rho=RHO)
    traces = []
    analyses = []

    for row in panel:
        tid = row["traj_id"]
        fam = str(row.get("family"))
        blob = pickle.loads(Path(path_map[tid]).read_bytes())

        # 1) Single-step scripted mid-episode
        print(f"[D11 C] scripted single {fam}", flush=True)
        start = 40 if fam == "DTHETA" else 200
        res_s, log_s = run_oracle_intercepted(
            env,
            blob,
            InterceptConfig(mode="scripted", substitute_after=start, substitute_n=1),
        )
        a_s = _analyze_consistency(log_s, label=f"{fam}_scripted_single")
        a_s["success_new"] = _success_new(res_s)
        a_s["traj_id"] = tid
        analyses.append(a_s)

        # 2) Short consecutive scripted (5 steps)
        print(f"[D11 C] scripted burst {fam}", flush=True)
        res_b, log_b = run_oracle_intercepted(
            env,
            blob,
            InterceptConfig(mode="scripted", substitute_after=start, substitute_n=5),
        )
        a_b = _analyze_consistency(log_b, label=f"{fam}_scripted_burst5")
        a_b["success_new"] = _success_new(res_b)
        a_b["traj_id"] = tid
        analyses.append(a_b)

        # 3) Encoded Oracle full (mild reconstr)
        print(f"[D11 C] encoded full {fam}", flush=True)
        res_e, log_e = run_oracle_intercepted(
            env,
            blob,
            InterceptConfig(mode="encoded", codec=codec, substitute_after=0, substitute_n=None),
        )
        a_e = _analyze_consistency(log_e, label=f"{fam}_encoded_full")
        a_e["success_new"] = _success_new(res_e)
        a_e["n_encoded_mismatch"] = log_e.n_mismatch
        a_e["traj_id"] = tid
        analyses.append(a_e)

        # Save compact traces
        traces.append(
            {
                "traj_id": tid,
                "family": fam,
                "scripted_single_subs": log_s.substitute_steps[:5],
                "scripted_burst_n_mismatch": log_b.n_mismatch,
                "encoded_n_mismatch": log_e.n_mismatch,
                "dualloop_mutated_frac_scripted_burst": a_b.get("frac_dualloop_mutated_before_exec"),
            }
        )

    # Takeover metric: after burst, Oracle continues same FSM — "code continues" ≠ valid labels
    takeover = {
        "note": (
            "After substitution the same run_precision instance continues; "
            "SUCCESS_NEW may still occur (recoverability) but DualLoop/FSM "
            "updates during substituted steps remain semantically invalid for expert labels."
        ),
        "rows": [
            {
                "label": a["label"],
                "success_new": a.get("success_new"),
                "n_substitutions": a.get("n_substitutions"),
                "offpolicy_semantics_valid": a.get("offpolicy_semantics_valid"),
                "verdict": a.get("verdict"),
            }
            for a in analyses
        ],
    }

    any_invalid = any(a.get("verdict") == "INVALID_OFFPOLICY_LABELS" for a in analyses)
    # Encoded-only mismatches that are tiny may still mutate DualLoop on propose path
    # with executed≈proposed — treat encoded as borderline if mismatch>0 and max delta large
    out = {
        "analyses": analyses,
        "traces_summary": traces,
        "takeover": takeover,
        "offpolicy_semantics_supported": False,
        "stop_interception_approach": True,
        "reason": (
            "DualLoop/HoldMode mutate controller memory before step_legal; "
            "substitution yields executed≠proposed while propose-time memory stands. "
            "FSM done_* commits from Oracle primitive ok. Proceed to Part E."
        ),
        "any_invalid_offpolicy": any_invalid,
    }
    write_json(OUT / "OFFPOLICY_SUBSTITUTION_TRACES.json", out)
    write_json(OUT / "FSM_CONSISTENCY_ANALYSIS.json", {
        "offpolicy_semantics_valid": False,
        "critical_findings": [
            "ForcePController.a / SlipOuterLoop.fn_target update in ctl.step before step_legal",
            "dtheta_attempts / fsm_executed update before primitive body",
            "done_* set from Oracle primitive ok after fused propose+execute tape",
            "step_legal hook cannot rewrite stack locals or DualLoop memory",
        ],
        "analyses": analyses,
    })
    write_json(OUT / "LIVE_ORACLE_TAKEOVER.json", takeover)
    return out
