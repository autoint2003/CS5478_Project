"""C1 evaluation: timing, prediction, O/F/P/C0 ablation, control Hz, state bank."""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.c0_standalone_recatch.metrics import aggregate  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots, panel_summary  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.precision.c1_causal_interception.paths import C1_TMP  # noqa: E402

_G: dict[str, Any] = {}


def _init() -> None:
    from envs.simulation.ground_sim import make_ground_sim

    sim, _ = make_ground_sim()
    _G["sim"] = sim


def fresh_dev_panel(c0_panel: list[dict], *, n: int = 16, seed: int = 9001) -> list[dict]:
    """Unselected physical detach roots not in C0 panel and not sealed P64."""
    sealed = set(SEALED_P64_C_TAGS)
    c0_ids = {r["ic_id"] for r in c0_panel}
    all_roots = load_roots(limit=None, seed=seed)
    cand = [
        r for r in all_roots
        if r["ic_id"] not in c0_ids
        and r["ic_id"] not in sealed
        and not r["was_accepted_expert"]
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    return sorted(cand[:n], key=lambda r: r["ic_id"])


def _run_task(task: dict) -> dict[str, Any]:
    out = C1_TMP / "runs" / f"{task['kind']}_{task.get('ctl', '')}_{task['ic_id']}.pkl"
    if out.exists() and not task.get("force"):
        return {"key": out.name, "cached": True}
    if "sim" not in _G:
        _init()
    sim = _G["sim"]
    t0 = time.time()
    try:
        if task["kind"] == "timing":
            from experiments.precision.c1_causal_interception.timing import measure_root_timing

            rec = measure_root_timing(sim, task["snap"], cfg=task.get("cfg"))
        elif task["kind"] == "pred":
            from data_generation.oracles.plan_c.future_trajectory import record_no_intervention_future
            from experiments.precision.c1_causal_interception.prediction import evaluate_on_future_rows

            fut = record_no_intervention_future(sim, task["snap"], max_s=0.90)
            rec = evaluate_on_future_rows(
                fut.get("rows") or [],
                contact_free_t=fut.get("first_contact_free_t"),
                free_flight_only=False,
            )
            rec["t_ground_drop"] = fut.get("t_ground_drop")
            rec["pure_free_flight"] = fut.get("pure_free_flight")
        elif task["kind"] == "ctl":
            from experiments.precision.c1_causal_interception import controllers as C

            snap, ref = task["snap"], task["ref"]
            ctl = task["ctl"]
            if ctl == "O":
                rng = np.random.default_rng(int(task["seed"]))
                rec = C.run_O(sim, snap, ref, rng=rng, max_rollouts=int(task.get("max_rollouts", 16)))
            elif ctl == "F":
                rec = C.run_FP(sim, snap, ref, source="privileged_tape")
            elif ctl == "P":
                rec = C.run_FP(sim, snap, ref, source="causal_P2")
            elif ctl == "C0":
                rec = C.run_C0(sim, snap, ref)
            else:
                raise ValueError(ctl)
        elif task["kind"] == "hz":
            from experiments.precision.c1_causal_interception.controllers import run_P_at_hz

            rec = run_P_at_hz(sim, task["snap"], task["ref"], n_sub=int(task["n_sub"]))
        elif task["kind"] == "bank":
            from experiments.precision.c1_causal_interception.bank_build import collect_from_root

            rng = np.random.default_rng(int(task["seed"]))
            entries = collect_from_root(sim, task["snap"], task["ref"], ic_id=task["ic_id"], rng=rng)
            rec = {"entries": entries, "n": len(entries)}
        else:
            raise ValueError(task["kind"])
        rec["error"] = None
    except Exception:  # noqa: BLE001
        rec = {"error": traceback.format_exc()}
    rec["ic_id"] = task["ic_id"]
    rec["kind"] = task["kind"]
    if "ctl" in task:
        rec["ctl"] = task["ctl"]
    if "n_sub" in task:
        rec["n_sub"] = task["n_sub"]
    rec["was_accepted_expert"] = bool(task.get("was_accepted_expert"))
    rec["panel"] = task.get("panel", "c0")
    rec["wall_s"] = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(rec))
    return {"key": out.name, "err": (rec.get("error") or "")[-500:] or None, "wall": rec["wall_s"]}


def build_tasks(
    c0_panel: list[dict],
    fresh: list[dict],
    *,
    max_rollouts: int = 16,
    hz_ics: int = 12,
) -> list[dict]:
    ts: list[dict] = []
    seed = 5478

    def add_panel(panel, name):
        for r in panel:
            base = {
                "ic_id": r["ic_id"],
                "snap": r["snap"],
                "ref": r["ref"],
                "cfg": r.get("cfg"),
                "was_accepted_expert": r.get("was_accepted_expert", False),
                "panel": name,
                "seed": seed + hash(r["ic_id"]) % 10007,
            }
            ts.append({**base, "kind": "timing"})
            ts.append({**base, "kind": "pred"})
            for ctl in ("O", "F", "P", "C0"):
                ts.append({**base, "kind": "ctl", "ctl": ctl, "max_rollouts": max_rollouts})

    add_panel(c0_panel, "c0")
    add_panel(fresh, "fresh")

    # Frequency audit on first hz_ics of C0 panel
    for r in c0_panel[:hz_ics]:
        base = {
            "ic_id": r["ic_id"],
            "snap": r["snap"],
            "ref": r["ref"],
            "was_accepted_expert": r.get("was_accepted_expert", False),
            "panel": "c0",
            "kind": "hz",
            "seed": seed + hash(r["ic_id"]) % 10007,
        }
        for n_sub, tag in ((10, "50"), (5, "100"), (2, "250")):
            ts.append({**base, "n_sub": n_sub, "ctl": f"hz{tag}"})

    # State bank donors: half train / half eval from c0 panel
    for i, r in enumerate(c0_panel):
        ts.append({
            "kind": "bank",
            "ic_id": r["ic_id"],
            "snap": r["snap"],
            "ref": r["ref"],
            "was_accepted_expert": r.get("was_accepted_expert", False),
            "panel": "c0",
            "seed": seed + hash(r["ic_id"]) % 10007,
            "bank_split": "train_donors" if i % 2 == 0 else "eval_donors",
        })
    return ts


def _agg_ctl(rows: list[dict]) -> dict[str, Any]:
    # Ensure closure_without_usable_contact present
    for r in rows:
        r.setdefault("closure_without_usable_contact", False)
    base = aggregate(rows)
    base["closure_without_usable_contact_rate"] = float(
        np.mean([bool(r.get("closure_without_usable_contact")) for r in rows])
    ) if rows else None
    base["plan_wall_ms_mean"] = float(np.mean([
        r["plan_wall_ms"] for r in rows if r.get("plan_wall_ms") is not None
    ])) if any(r.get("plan_wall_ms") is not None for r in rows) else None
    base["pred_error_at_plan_mean"] = float(np.mean([
        r["pred_error_at_plan"] for r in rows if r.get("pred_error_at_plan") is not None
    ])) if any(r.get("pred_error_at_plan") is not None for r in rows) else None
    base["intercept_timing_error_mean"] = float(np.mean([
        r["intercept_timing_error"] for r in rows if r.get("intercept_timing_error") is not None
    ])) if any(r.get("intercept_timing_error") is not None for r in rows) else None
    # Conditional stage rates
    n = len(rows)
    air = [r for r in rows if r.get("airborne_recatch")]
    stab = [r for r in rows if r.get("stable_recatch")]
    lift = [r for r in rows if r.get("lift_success")]
    base["conditional"] = {
        "P_stable_given_airborne": (float(np.mean([r.get("stable_recatch") for r in air])) if air else None),
        "P_lift_given_stable": (float(np.mean([r.get("lift_success") for r in stab])) if stab else None),
        "P_survival_given_lift": (float(np.mean([r.get("survival_12s") for r in lift])) if lift else None),
        "n_airborne": len(air),
        "n_stable": len(stab),
        "n_lift": len(lift),
    }
    return base


def summarize() -> dict[str, Any]:
    from experiments.precision.c1_causal_interception.timing import aggregate_timing
    from experiments.precision.c1_causal_interception.state_bank import save_bank, validate_restore

    runs = C1_TMP / "runs"
    timing_rows, pred_rows = [], []
    ctl: dict[str, list] = {"O": [], "F": [], "P": [], "C0": []}
    ctl_fresh: dict[str, list] = {"O": [], "F": [], "P": [], "C0": []}
    hz_rows: dict[str, list] = {"50": [], "100": [], "250": []}
    bank_by_split: dict[str, list] = {"train_donors": [], "eval_donors": []}

    for p in sorted(runs.glob("*.pkl")):
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            continue
        kind = r.get("kind")
        if kind == "timing" and r.get("panel") == "c0":
            timing_rows.append(r)
        elif kind == "pred" and r.get("panel") == "c0":
            pred_rows.append(r)
        elif kind == "ctl":
            bucket = ctl if r.get("panel") == "c0" else ctl_fresh
            if r.get("ctl") in bucket:
                bucket[r["ctl"]].append(r)
        elif kind == "hz":
            tag = {10: "50", 5: "100", 2: "250"}.get(int(r.get("n_sub", 0)))
            if tag:
                hz_rows[tag].append(r)
        elif kind == "bank":
            # recover split from filename order via stored field if present
            split = "train_donors" if hash(r["ic_id"]) % 2 == 0 else "eval_donors"
            # Prefer even/odd ic index from panel_meta if available
            for e in r.get("entries") or []:
                e.setdefault("meta", {})["ic_id"] = r["ic_id"]
                bank_by_split[split].append(e)

    # Fix bank split using panel index file
    panel_index = C1_TMP / "panel_index.json"
    if panel_index.is_file():
        ids = [x["ic_id"] for x in json.loads(panel_index.read_text())]
        bank_by_split = {"train_donors": [], "eval_donors": []}
        for p in sorted(runs.glob("bank_*.pkl")):
            r = pickle.loads(p.read_bytes())
            if r.get("error"):
                continue
            try:
                idx = ids.index(r["ic_id"])
            except ValueError:
                idx = hash(r["ic_id"]) % 2
            split = "train_donors" if idx % 2 == 0 else "eval_donors"
            for e in r.get("entries") or []:
                e.setdefault("meta", {})["ic_id"] = r["ic_id"]
                bank_by_split[split].append(e)

    # Merge prediction tables
    pred_table = _merge_pred(pred_rows)

    # Save banks + validate a few restores
    bank_meta = {}
    val_ok = []
    if "sim" not in _G:
        _init()
    sim = _G["sim"]
    for split, entries in bank_by_split.items():
        if not entries:
            continue
        save_bank(entries, split=split)
        for e in entries[:3]:
            val_ok.append(validate_restore(sim, e))
        bank_meta[split] = {
            "n": len(entries),
            "by_phase": {},
        }
        for e in entries:
            ph = e.get("meta", {}).get("phase", "?")
            bank_meta[split]["by_phase"][ph] = bank_meta[split]["by_phase"].get(ph, 0) + 1
    bank_meta["restore_validation"] = {
        "n_checked": len(val_ok),
        "all_ok": all(v.get("ok") for v in val_ok) if val_ok else False,
        "object_velocity_preserved_rate": float(np.mean([v.get("object_velocity_preserved") for v in val_ok])) if val_ok else None,
        "samples": val_ok,
    }

    return {
        "timing": aggregate_timing(timing_rows),
        "timing_per_ic_n": len(timing_rows),
        "prediction": pred_table,
        "ablation_c0_panel": {k: _agg_ctl(v) for k, v in ctl.items()},
        "ablation_fresh_panel": {k: _agg_ctl(v) for k, v in ctl_fresh.items()},
        "control_frequency": {k: _agg_ctl(v) for k, v in hz_rows.items()},
        "state_bank": bank_meta,
    }


def _merge_pred(rows: list[dict]) -> dict[str, Any]:
    """Average prediction error cells across ICs."""
    if not rows:
        return {"n_ics": 0}
    models = ("P0", "P1", "P2")
    buckets = ("free_flight", "contact_interacting")
    out: dict[str, Any] = {"n_ics": len(rows)}
    for b in buckets:
        out[b] = {}
        for m in models:
            out[b][m] = {}
            # collect keys from first non-empty
            keys = set()
            for r in rows:
                keys |= set((r.get(b) or {}).get(m, {}).keys())
            for k in sorted(keys):
                cells = []
                for r in rows:
                    cell = ((r.get(b) or {}).get(m) or {}).get(k)
                    if cell and cell.get("n", 0) > 0 and cell.get("pos_m_mean") is not None:
                        cells.append(cell)
                if not cells:
                    out[b][m][k] = {"n": 0}
                    continue
                out[b][m][k] = {
                    "n_ics": len(cells),
                    "pos_m_mean": float(np.mean([c["pos_m_mean"] for c in cells])),
                    "vel_mps_mean": float(np.mean([c["vel_mps_mean"] for c in cells])),
                    "ori_deg_mean": float(np.mean([c["ori_deg_mean"] for c in cells])),
                    "grasp_m_mean": float(np.mean([c["grasp_m_mean"] for c in cells])),
                }
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_panel = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    max_rollouts = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    n_fresh = int(sys.argv[4]) if len(sys.argv) > 4 else 12

    C1_TMP.mkdir(parents=True, exist_ok=True)
    (C1_TMP / "runs").mkdir(parents=True, exist_ok=True)

    c0_panel = load_roots(limit=n_panel)
    fresh = fresh_dev_panel(c0_panel, n=n_fresh)
    (C1_TMP / "panel_meta.json").write_text(json.dumps({
        "c0": panel_summary(c0_panel),
        "fresh": panel_summary(fresh),
    }, indent=1))
    light = [{k: v for k, v in r.items() if k not in ("snap", "ref")} for r in c0_panel]
    (C1_TMP / "panel_index.json").write_text(json.dumps(light, indent=1, default=str))
    (C1_TMP / "panel.pkl").write_bytes(pickle.dumps({"c0": c0_panel, "fresh": fresh}))

    ts = build_tasks(c0_panel, fresh, max_rollouts=max_rollouts)
    print(json.dumps({"n_tasks": len(ts), "c0": len(c0_panel), "fresh": len(fresh)}, indent=0), flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_run_task, ts), 1):
            print(i, len(ts), r, flush=True)
    summary = summarize()
    (C1_TMP / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    # compact print
    print(json.dumps({
        "timing": summary.get("timing"),
        "ablation_c0": {k: {kk: vv for kk, vv in v.items() if kk not in ("final_grasp_pose_distribution", "per_ic")}
                        for k, v in summary.get("ablation_c0_panel", {}).items()},
        "hz": {k: {kk: v[kk] for kk in (
            "n", "airborne_recatch_rate", "stable_recatch_rate", "lift_success_rate", "survival_12s_rate"
        ) if kk in v} for k, v in summary.get("control_frequency", {}).items()},
        "bank": summary.get("state_bank"),
    }, indent=1, default=str))
