"""Part G — Matched A/B eval on locked bank + integrated P→stabilize."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_generation.oracles.plan_c.dynamic_catch import dynamic_catch_sequence  # noqa: E402
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral  # noqa: E402
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop  # noqa: E402
from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from envs.step_legal import step_legal  # noqa: E402
from experiments.precision.c0_standalone_recatch.metrics import hold_survival  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots  # noqa: E402
from experiments.precision.c1_causal_interception.controllers import capture_bank_state  # noqa: E402
from experiments.precision.c1_causal_interception.planner import plan_interception  # noqa: E402
from experiments.precision.c2_stabilize_sac.analytic import AnalyticParams, analytic_action, init_memory  # noqa: E402
from experiments.precision.c2_stabilize_sac.bank_expand import load_eval_bank, load_train_bank, split_dev_from_train  # noqa: E402
from experiments.precision.c2_stabilize_sac.env_stab import StabilizeEnv  # noqa: E402
from experiments.precision.c2_stabilize_sac.paths import C2_CKPT, C2_OUT, C2_TMP, PRIMARY_PHASES, SEEDS  # noqa: E402
from experiments.precision.c2_stabilize_sac.restore import deterministic_continuation, validate_full_restore  # noqa: E402
from experiments.precision.c2_stabilize_sac.sac import SACAgent, SACConfig  # noqa: E402
from training.recovery_execution import make_snap, restore_ballistic  # noqa: E402


def _agg(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}

    def rate(k):
        return float(np.mean([bool(r.get(k)) for r in rows]))

    return {
        "n": len(rows),
        "stable_recatch_rate": rate("stable_recatch"),
        "lift_success_rate": rate("lift_success"),
        "survival_12s_rate": rate("survival_12s"),
        "drop_before_stabilize_rate": rate("drop_before_stabilize"),
        "drop_during_lift_rate": rate("drop_during_lift"),
        "drop_during_hold_rate": rate("drop_during_hold"),
        "t_stable_s_mean": float(np.mean([r["t_stable_s"] for r in rows if r.get("t_stable_s") is not None])) if any(r.get("t_stable_s") is not None for r in rows) else None,
        "v_rel_mean": float(np.mean([r["v_rel"] for r in rows if r.get("v_rel") is not None])) if any(r.get("v_rel") is not None for r in rows) else None,
        "w_rel_mean": float(np.mean([r["w_rel"] for r in rows if r.get("w_rel") is not None])) if any(r.get("w_rel") is not None for r in rows) else None,
        "fn_mean": float(np.mean([r["fn"] for r in rows if r.get("fn") is not None])) if any(r.get("fn") is not None for r in rows) else None,
        "residual_norm_mean": float(np.mean([r["residual_norm"] for r in rows if r.get("residual_norm") is not None])) if any(r.get("residual_norm") is not None for r in rows) else None,
        "sat_frac_mean": float(np.mean([r["sat_frac"] for r in rows if r.get("sat_frac") is not None])) if any(r.get("sat_frac") is not None for r in rows) else None,
    }


def _donor_agg(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r.get("ic_id") or "?"].append(r)
    # donor success if any snapshot from donor survives (optimistic) AND mean rates
    donor_rows = []
    for ic, rs in by.items():
        donor_rows.append({
            "ic_id": ic,
            "stable_recatch": any(r.get("stable_recatch") for r in rs),
            "lift_success": any(r.get("lift_success") for r in rs),
            "survival_12s": any(r.get("survival_12s") for r in rs),
            "drop_before_stabilize": all(r.get("drop_before_stabilize") for r in rs),
            "drop_during_lift": any(r.get("drop_during_lift") for r in rs),
            "drop_during_hold": any(r.get("drop_during_hold") for r in rs),
        })
    return {"n_donors": len(donor_rows), **{k: v for k, v in _agg(donor_rows).items() if k != "n"}}


def run_matched(sim, entries: list[dict], agent: SACAgent | None, *, residual: bool) -> dict:
    env = StabilizeEnv(sim, entries, residual=residual, rng=np.random.default_rng(0))
    env._eval_survival = True
    rows = []
    for e in entries:
        obs, info = env.reset(options={"entry": e})
        done = False
        last = {}
        t_stable = None
        drop_before = drop_lift = drop_hold = False
        while not done:
            if not residual or agent is None:
                a = np.zeros(7, np.float32)
                env.residual = False
            else:
                env.residual = True
                a = agent.act(obs, deterministic=True)
            obs, r, term, trunc, last = env.step(a)
            if last.get("stable") and t_stable is None:
                t_stable = env._step_i * 0.02
            done = term or trunc
        term = last.get("term")
        lift = bool(last.get("lift_success") or term == "LIFT_OK")
        surv = bool(last.get("survival_12s"))
        if term in ("DROP", "LOST_GRASP") and not lift:
            drop_before = not last.get("lift_mode")
            drop_lift = bool(last.get("lift_mode"))
        if term == "HOLD_DROP":
            drop_hold = True
        rows.append({
            "phase": info.get("phase"),
            "ic_id": info.get("ic_id"),
            "event_id": info.get("event_id"),
            "stable_recatch": bool(last.get("stable") or lift),
            "lift_success": lift,
            "survival_12s": surv,
            "drop_before_stabilize": drop_before,
            "drop_during_lift": drop_lift,
            "drop_during_hold": drop_hold,
            "t_stable_s": t_stable,
            "v_rel": last.get("v_rel"),
            "w_rel": last.get("w_rel"),
            "fn": last.get("fn"),
            "residual_norm": last.get("residual_norm") if residual else 0.0,
            "sat_frac": last.get("sat_frac"),
            "term": term,
        })
    primary = [r for r in rows if r["phase"] in PRIMARY_PHASES]
    return {
        "snapshot_all": _agg(rows),
        "snapshot_primary": _agg(primary),
        "snapshot_by_phase": {p: _agg([r for r in rows if r["phase"] == p]) for p in
                              ("first_bilateral", "early_unstable", "stable_recatch", "pre_lift")},
        "donor_primary": _donor_agg(primary),
        "donor_all": _donor_agg(rows),
    }


def integrated_eval(sim, roots: list[dict], agent: SACAgent | None, *, residual: bool, max_roots: int = 16) -> dict:
    """P causal catch → switch at first bilateral → analytic or learned stabilize/lift."""
    rows = []
    for root in roots[:max_roots]:
        snap, ref = root["snap"], root["ref"]
        restore_ballistic(sim, snap)
        plan = plan_interception(sim, source="causal_P2", future=None)
        if plan.get("params") is None:
            rows.append({"ic_id": root["ic_id"], "recatch": False, "stable_recatch": False,
                         "lift_success": False, "survival_12s": False, "reason": "no_plan"})
            continue
        catch = dynamic_catch_sequence(sim, snap, ref, plan["params"], plan["cand"], horizon_s=0.70)
        acts = list(catch.get("capture_actions") or [])
        # Replay until first bilateral, then switch
        restore_ballistic(sim, snap)
        restore_drop(sim, None)
        arm(sim)
        switched = False
        entry = None
        for a in acts:
            step_legal(sim, np.asarray(a, np.float32))
            if pad_bilateral(sim)["bilateral"]:
                entry = capture_bank_state(sim, meta={
                    "phase": "first_bilateral", "ic_id": root["ic_id"],
                    "controller": "P_integrated", "event_id": f"int_{root['ic_id']}",
                })
                switched = True
                break
            if latched(sim):
                break
        if not switched or entry is None:
            rows.append({
                "ic_id": root["ic_id"], "recatch": False, "stable_recatch": False,
                "lift_success": False, "survival_12s": False, "reason": "no_recatch",
            })
            continue
        # Stabilize from switch with A or B
        env = StabilizeEnv(sim, [entry], residual=residual, rng=np.random.default_rng(0))
        env._eval_survival = True
        obs, _ = env.reset(options={"entry": entry})
        if not residual:
            env.residual = False
        done = False
        last = {}
        while not done:
            a = np.zeros(7, np.float32) if (not residual or agent is None) else agent.act(obs, deterministic=True)
            if not residual:
                env.residual = False
            obs, r, term, trunc, last = env.step(a)
            done = term or trunc
        lift = bool(last.get("lift_success") or last.get("term") == "LIFT_OK")
        rows.append({
            "ic_id": root["ic_id"],
            "recatch": True,
            "stable_recatch": bool(last.get("stable") or lift),
            "lift_success": lift,
            "survival_12s": bool(last.get("survival_12s")),
            "term": last.get("term"),
        })
    n = len(rows)
    rec = [r for r in rows if r.get("recatch")]
    return {
        "n_roots": n,
        "unconditional": {
            "recatch_rate": float(np.mean([r.get("recatch") for r in rows])) if rows else 0,
            "stable_rate": float(np.mean([r.get("stable_recatch") for r in rows])) if rows else 0,
            "lift_rate": float(np.mean([r.get("lift_success") for r in rows])) if rows else 0,
            "survival_rate": float(np.mean([r.get("survival_12s") for r in rows])) if rows else 0,
        },
        "conditional_on_recatch": {
            "n": len(rec),
            "stable_rate": float(np.mean([r["stable_recatch"] for r in rec])) if rec else None,
            "lift_rate": float(np.mean([r["lift_success"] for r in rec])) if rec else None,
            "survival_rate": float(np.mean([r["survival_12s"] for r in rec])) if rec else None,
        },
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim, _ = make_ground_sim()

    # Restore audit
    train = load_train_bank()
    eval_bank = load_eval_bank()
    audits = []
    for e in train[:3] + eval_bank[:2]:
        audits.append(validate_full_restore(sim, e))
        audits[-1]["det"] = deterministic_continuation(sim, e, n_steps=5)

    # Select best seed checkpoint by locked-eval primary survival (after training wrote them)
    # Use train-side dev for selection was done during training; here finalize on locked eval
    train_e, dev_e = split_dev_from_train(train, frac=0.2, seed=42)

    selected = {}
    matched = {}
    for seed in SEEDS:
        path = C2_CKPT / f"seed{seed}_train_best.pt"
        if not path.is_file():
            path = C2_CKPT / f"seed{seed}_smoke_best.pt"
        if not path.is_file():
            continue
        agent = SACAgent(SACConfig(), device=device)
        agent.load(str(path))
        # selection score on donor-disjoint DEV (not locked eval)
        m_dev = run_matched(sim, [e for e in dev_e if (e.get("meta") or {}).get("phase") in PRIMARY_PHASES][:40],
                            agent, residual=True)
        selected[seed] = {
            "ckpt": str(path).replace("\\", "/"),
            "dev_primary": m_dev["snapshot_primary"],
        }

    # pick best by dev primary survival then lift
    best_seed = None
    best_score = -1
    for seed, info in selected.items():
        p = info["dev_primary"]
        score = (p.get("survival_12s_rate") or 0) + 0.5 * (p.get("lift_success_rate") or 0)
        if score > best_score:
            best_score = score
            best_seed = seed

    agent = None
    if best_seed is not None:
        agent = SACAgent(SACConfig(), device=device)
        agent.load(selected[best_seed]["ckpt"])

    # Locked eval (never used in training)
    locked_primary = [e for e in eval_bank if (e.get("meta") or {}).get("phase") in PRIMARY_PHASES]
    matched["A_analytic"] = run_matched(sim, eval_bank, None, residual=False)
    matched["B_sac"] = run_matched(sim, eval_bank, agent, residual=True) if agent else None
    matched["A_primary_only"] = run_matched(sim, locked_primary, None, residual=False)
    matched["B_primary_only"] = run_matched(sim, locked_primary, agent, residual=True) if agent else None

    # Integrated on C0 panel roots excluding sealed / locked eval donors
    locked_ics = {(e.get("meta") or {}).get("ic_id") for e in eval_bank}
    roots = [r for r in load_roots(limit=24) if r["ic_id"] not in locked_ics]
    integ = {
        "A_analytic": integrated_eval(sim, roots, None, residual=False, max_roots=16),
        "B_sac": integrated_eval(sim, roots, agent, residual=True, max_roots=16) if agent else None,
    }

    out = {
        "restore_audit": {
            "n": len(audits),
            "all_ok": all(a["ok"] and a["det"]["ok"] for a in audits),
            "samples": audits,
        },
        "selected_seed": best_seed,
        "selection": selected,
        "matched_locked_eval": matched,
        "integrated": integ,
    }
    C2_OUT.mkdir(parents=True, exist_ok=True)
    (C2_OUT / "eval_summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({
        "selected_seed": best_seed,
        "A_primary": (matched.get("A_primary_only") or {}).get("snapshot_primary"),
        "B_primary": (matched.get("B_primary_only") or {}).get("snapshot_primary"),
        "integrated": integ,
    }, indent=1, default=str))


if __name__ == "__main__":
    main()
