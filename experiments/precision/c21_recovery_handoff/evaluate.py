"""C2.1 five-arm frozen ablation + residual-by-phase audit."""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots, panel_summary  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.precision.c2_stabilize_sac.bank_expand import split_dev_from_train  # noqa: E402
from experiments.precision.c21_recovery_handoff.controllers import (  # noqa: E402
    load_seed22,
    run_from_first_contact,
    run_live_integrated,
)
from experiments.precision.c21_recovery_handoff.paths import C21_OUT, C21_TMP, C2_BANK  # noqa: E402


def _agg(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}

    def rate(k):
        return float(np.mean([bool(r.get(k)) for r in rows]))

    return {
        "n": len(rows),
        "recatch_rate": rate("recatch"),
        "stable_recatch_rate": rate("stable_recatch"),
        "lift_success_rate": rate("lift_success"),
        "survival_12s_rate": rate("survival_12s"),
        "drop_before_stabilize_rate": rate("drop_before_stabilize"),
        "drop_during_lift_rate": rate("drop_during_lift"),
        "drop_during_hold_rate": rate("drop_during_hold"),
        "t_handoff_s_mean": float(np.mean([r["t_handoff_s"] for r in rows if r.get("t_handoff_s") is not None]))
        if any(r.get("t_handoff_s") is not None for r in rows) else None,
        "t_stable_s_mean": float(np.mean([r["t_stable_s"] for r in rows if r.get("t_stable_s") is not None]))
        if any(r.get("t_stable_s") is not None for r in rows) else None,
    }


def _cond_on_recatch(rows: list[dict]) -> dict:
    rec = [r for r in rows if r.get("recatch")]
    return {"n_recatch": len(rec), **{k: v for k, v in _agg(rec).items() if k != "n"}}


def residual_by_phase(rows: list[dict]) -> dict:
    buckets: dict[str, list] = defaultdict(list)
    for r in rows:
        for tr in r.get("residual_trace") or []:
            buckets[tr["phase"]].append(tr)
    out = {}
    for ph, items in buckets.items():
        if not items:
            continue
        ch = np.array([it["per_channel"] for it in items], float)
        out[ph] = {
            "n": len(items),
            "residual_norm_mean": float(np.mean([it["residual_norm"] for it in items])),
            "per_channel_mean": ch.mean(axis=0).tolist(),
            "sat_frac_mean": float(np.mean([it["sat_frac"] for it in items])),
            "fn_mean": float(np.mean([it["fn"] for it in items])),
            "fn_delta_vs_first_contact": None,
        }
    if "first_contact" in out and out["first_contact"]["fn_mean"] is not None:
        base = out["first_contact"]["fn_mean"]
        for ph in out:
            out[ph]["fn_delta_vs_first_contact"] = float(out[ph]["fn_mean"] - base)
    return out


def paired_rescue_regression(a_rows: list[dict], b_rows: list[dict], key: str = "survival_12s") -> dict:
    """Pair by ic_id / event_id."""
    am = {(r.get("event_id") or r.get("ic_id")): r for r in a_rows}
    bm = {(r.get("event_id") or r.get("ic_id")): r for r in b_rows}
    keys = sorted(set(am) & set(bm))
    rescue = reg = both = neither = 0
    for k in keys:
        a, b = bool(am[k].get(key)), bool(bm[k].get(key))
        if b and not a:
            rescue += 1
        elif a and not b:
            reg += 1
        elif a and b:
            both += 1
        else:
            neither += 1
    return {"n_paired": len(keys), "rescue": rescue, "regression": reg, "both_ok": both, "both_fail": neither}


def load_c2_train_bank():
    return pickle.loads((C2_BANK / "bank_train.pkl").read_bytes())


def load_c2_eval_bank_regression():
    """Existing C2 locked eval — regression panel only (not for selection)."""
    return pickle.loads((C2_BANK / "bank_eval_locked.pkl").read_bytes())


def fresh_panel(exclude: set[str], n: int = 12, seed: int = 9101):
    sealed = set(SEALED_P64_C_TAGS)
    roots = load_roots(limit=None, seed=seed)
    cand = [
        r for r in roots
        if r["ic_id"] not in sealed and r["ic_id"] not in exclude and not r.get("was_accepted_expert")
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    return sorted(cand[:n], key=lambda r: r["ic_id"])


def _subsample_primary(entries: list, *, n: int, seed: int = 0) -> list:
    """Cap snapshot count; keep phase mix; report counts separately from events."""
    rng = np.random.default_rng(seed)
    primary = [e for e in entries if (e.get("meta") or {}).get("phase") in ("first_bilateral", "early_unstable")]
    if len(primary) <= n:
        return primary
    # Prefer distinct event_ids
    by_ev: dict[str, list] = {}
    for e in primary:
        eid = (e.get("meta") or {}).get("event_id") or id(e)
        by_ev.setdefault(str(eid), []).append(e)
    keys = list(by_ev.keys())
    rng.shuffle(keys)
    out = []
    for k in keys:
        out.append(by_ev[k][0])
        if len(out) >= n:
            break
    return out


def eval_bank_panel(sim, entries, arms, agent, *, primary_only=True, max_n: int = 32) -> dict:
    if primary_only:
        entries = _subsample_primary(entries, n=max_n, seed=7)
    else:
        entries = _subsample_primary(entries, n=max_n, seed=7)
    out = {}
    for arm_id in arms:
        rows = []
        for e in entries:
            if arm_id == "O":
                # Bank lacks catch FSM — skip O on snapshots
                continue
            r = run_from_first_contact(sim, e, arm_id=arm_id, agent=agent if arm_id in ("B", "C", "D") else None)
            r["ic_id"] = (e.get("meta") or {}).get("ic_id")
            r["event_id"] = (e.get("meta") or {}).get("event_id")
            r["phase"] = (e.get("meta") or {}).get("phase")
            rows.append(r)
        if arm_id == "O":
            out[arm_id] = {"n": 0, "note": "O omitted on bank snapshots (catch FSM state not restorable)"}
            continue
        out[arm_id] = {
            "unconditional": _agg(rows),
            "conditional_on_recatch": _cond_on_recatch(rows),
            "residual_by_phase": residual_by_phase(rows) if arm_id in ("B", "C", "D") else {},
            "rows_lite": [{k: r.get(k) for k in (
                "ic_id", "event_id", "phase", "recatch", "stable_recatch", "lift_success",
                "survival_12s", "drop_before_stabilize", "drop_during_lift", "drop_during_hold",
                "t_handoff_s", "reason",
            )} for r in rows],
        }
    # paired C vs B, C vs A
    if "A" in out and "C" in out and "rows_lite" in out["A"]:
        out["paired_C_vs_A_survival"] = paired_rescue_regression(out["A"]["rows_lite"], out["C"]["rows_lite"])
    if "B" in out and "C" in out and "rows_lite" in out["B"]:
        out["paired_C_vs_B_survival"] = paired_rescue_regression(out["B"]["rows_lite"], out["C"]["rows_lite"])
    return out


def eval_live(sim, roots, arms, agent) -> dict:
    out = {}
    for arm_id in arms:
        rows = []
        for root in roots:
            r = run_live_integrated(
                sim, root["snap"], root["ref"],
                arm_id=arm_id,
                agent=agent if arm_id in ("B", "C", "D") else None,
            )
            r["ic_id"] = root["ic_id"]
            r["event_id"] = f"live_{root['ic_id']}"
            rows.append(r)
        out[arm_id] = {
            "unconditional": _agg(rows),
            "conditional_on_recatch": _cond_on_recatch(rows),
            "residual_by_phase": residual_by_phase(rows) if arm_id in ("B", "C", "D") else {},
            "n_unique_roots": len({r["ic_id"] for r in rows}),
            "rows_lite": [{k: r.get(k) for k in (
                "ic_id", "recatch", "stable_recatch", "lift_success", "survival_12s",
                "drop_before_stabilize", "drop_during_lift", "drop_during_hold",
                "t_handoff_s", "reason",
            )} for r in rows],
        }
    if "A" in out and "C" in out:
        out["paired_C_vs_A_survival"] = paired_rescue_regression(out["A"]["rows_lite"], out["C"]["rows_lite"])
    if "B" in out and "C" in out:
        out["paired_C_vs_B_survival"] = paired_rescue_regression(out["B"]["rows_lite"], out["C"]["rows_lite"])
    if "O" in out and "C" in out:
        out["paired_C_vs_O_survival"] = paired_rescue_regression(out["O"]["rows_lite"], out["C"]["rows_lite"])
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim, _ = make_ground_sim()
    agent = load_seed22(device)
    arms = ("O", "A", "B", "C", "D")

    train_bank = load_c2_train_bank()
    # Training-side development donors (donor-disjoint) — used for decisions, NOT locked C2 eval
    train_e, dev_e = split_dev_from_train(train_bank, frac=0.2, seed=42)
    primary_dev = [e for e in dev_e if (e.get("meta") or {}).get("phase") in ("first_bilateral", "early_unstable")]

    # Regression panel = C2 locked bank (report only; no selection)
    reg_bank = load_c2_eval_bank_regression()

    # Live roots: C0 panel minus sealed; fresh unselected donors
    c0 = load_roots(limit=24)
    locked_ics = {(e.get("meta") or {}).get("ic_id") for e in reg_bank}
    live_roots = [r for r in c0 if r["ic_id"] not in locked_ics][:16]
    fresh = fresh_panel(locked_ics | {r["ic_id"] for r in live_roots}, n=12)

    C21_TMP.mkdir(parents=True, exist_ok=True)
    C21_OUT.mkdir(parents=True, exist_ok=True)
    (C21_TMP / "panels.json").write_text(json.dumps({
        "dev_primary_n": len(primary_dev),
        "dev_ics": sorted({(e.get("meta") or {}).get("ic_id") for e in primary_dev}),
        "regression_n": len(reg_bank),
        "live_ics": [r["ic_id"] for r in live_roots],
        "fresh": panel_summary(fresh),
        "note": "Locked C2 eval bank used only as regression panel; selection uses train-side dev donors.",
    }, indent=1))

    print("eval train-side dev primary...", len(primary_dev), "-> subsample", flush=True)
    dev_res = eval_bank_panel(sim, primary_dev, arms, agent, primary_only=False, max_n=28)
    print("eval C2 regression bank...", flush=True)
    reg_res = eval_bank_panel(sim, reg_bank, arms, agent, primary_only=True, max_n=24)
    print("eval live P integrated...", len(live_roots), flush=True)
    live_res = eval_live(sim, live_roots[:12], arms, agent)
    print("eval fresh panel...", len(fresh), flush=True)
    fresh_res = eval_live(sim, fresh[:10], arms, agent)

    summary = {
        "train_side_dev_primary": {k: {kk: vv for kk, vv in v.items() if kk != "rows_lite"} if isinstance(v, dict) else v
                                   for k, v in dev_res.items()},
        "c2_bank_regression": {k: {kk: vv for kk, vv in v.items() if kk != "rows_lite"} if isinstance(v, dict) else v
                               for k, v in reg_res.items()},
        "live_integrated": {k: {kk: vv for kk, vv in v.items() if kk != "rows_lite"} if isinstance(v, dict) else v
                            for k, v in live_res.items()},
        "fresh_unselected": {k: {kk: vv for kk, vv in v.items() if kk != "rows_lite"} if isinstance(v, dict) else v
                             for k, v in fresh_res.items()},
    }
    # Keep rows for conditional training decision
    (C21_OUT / "eval_rows_dev.json").write_text(json.dumps({
        k: v.get("rows_lite") for k, v in dev_res.items() if isinstance(v, dict) and "rows_lite" in v
    }, indent=1))
    (C21_OUT / "eval_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({
        "dev_C": summary["train_side_dev_primary"].get("C"),
        "dev_B": summary["train_side_dev_primary"].get("B"),
        "dev_A": summary["train_side_dev_primary"].get("A"),
        "live_C": summary["live_integrated"].get("C"),
        "live_B": summary["live_integrated"].get("B"),
        "live_O": summary["live_integrated"].get("O"),
        "live_A": summary["live_integrated"].get("A"),
        "fresh_C": summary["fresh_unselected"].get("C"),
    }, indent=1, default=str))


if __name__ == "__main__":
    main()
