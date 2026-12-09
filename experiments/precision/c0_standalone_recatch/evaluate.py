"""Matched-IC baseline evaluation for C0 (controllers A / B / C)."""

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

from experiments.precision.c0_standalone_recatch.paths import C0_TMP  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots, panel_summary  # noqa: E402
from experiments.precision.c0_standalone_recatch.metrics import aggregate  # noqa: E402

_G: dict[str, Any] = {}


def _init() -> None:
    from envs.simulation.ground_sim import make_ground_sim

    sim, _ = make_ground_sim()
    _G["sim"] = sim


def _run_one(task: dict) -> dict[str, Any]:
    from experiments.precision.c0_standalone_recatch import baselines as B

    out = C0_TMP / "runs" / f"{task['ctl']}_{task['ic_id']}.pkl"
    if out.exists() and not task.get("force"):
        return {"key": out.name, "cached": True}
    if "sim" not in _G:
        _init()
    sim = _G["sim"]
    snap, ref = task["snap"], task["ref"]
    t0 = time.time()
    try:
        if task["ctl"] == "A":
            rng = np.random.default_rng(int(task["seed"]))
            rec = B.run_oracle_A(sim, snap, ref, rng=rng, max_rollouts=int(task.get("max_rollouts", 24)))
        elif task["ctl"] == "B":
            rng = np.random.default_rng(int(task["seed"]))
            rec = B.run_oracle_B(sim, snap, ref, rng=rng, max_rollouts=int(task.get("max_rollouts", 24)))
        elif task["ctl"] == "C":
            rec = B.run_controller_C(sim, snap, ref)
        else:
            raise ValueError(task["ctl"])
        rec["error"] = None
    except Exception:  # noqa: BLE001
        rec = {"error": traceback.format_exc(), "ic_id": task["ic_id"], "ctl": task["ctl"]}
    rec["ic_id"] = task["ic_id"]
    rec["ctl"] = task["ctl"]
    rec["was_accepted_expert"] = bool(task.get("was_accepted_expert"))
    rec["wall_s"] = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(rec))
    return {"key": out.name, "err": (rec.get("error") or "")[-400:] or None, "wall": rec["wall_s"]}


def tasks(panel: list[dict], *, max_rollouts: int = 24, seed: int = 5478) -> list[dict]:
    ts = []
    for r in panel:
        for ctl in ("A", "B", "C"):
            ts.append({
                "ctl": ctl,
                "ic_id": r["ic_id"],
                "snap": r["snap"],
                "ref": r["ref"],
                "was_accepted_expert": r["was_accepted_expert"],
                "max_rollouts": max_rollouts,
                "seed": seed + hash(r["ic_id"]) % 10007,
            })
    return ts


def summarize() -> dict[str, Any]:
    by = {"A": [], "B": [], "C": []}
    for p in sorted((C0_TMP / "runs").glob("*.pkl")):
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            continue
        by[r["ctl"]].append(r)
    out = {ctl: aggregate(rows) for ctl, rows in by.items()}
    # split accepted vs non-accepted for honesty about selection bias
    for ctl, rows in by.items():
        acc = [r for r in rows if r.get("was_accepted_expert")]
        non = [r for r in rows if not r.get("was_accepted_expert")]
        out[ctl]["on_accepted_expert_roots"] = aggregate(acc)
        out[ctl]["on_non_accepted_roots"] = aggregate(non)
        out[ctl]["per_ic"] = {r["ic_id"]: {k: r[k] for k in (
            "airborne_recatch", "stable_recatch", "lift_success", "survival_12s",
            "drop_before_recatch", "drop_after_recatch", "tracking_timeout", "failure_stage",
            "t_first_recatch_s", "t_stable_recatch_s", "v_rel_at_closure", "v_rel_after_closure",
            "w_rel_after_closure", "n_retries", "mechanism_note",
        ) if k in r} for r in rows}
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_panel = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    max_rollouts = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    panel = load_roots(limit=n_panel)
    print(json.dumps(panel_summary(panel), indent=0), flush=True)
    # Persist panel without heavy snap blobs for reproducibility listing
    C0_TMP.mkdir(parents=True, exist_ok=True)
    (C0_TMP / "panel_meta.json").write_text(json.dumps(panel_summary(panel), indent=1))
    # Keep snaps only in task pickles via process memory; write lightweight IC index
    light = [{k: v for k, v in r.items() if k not in ("snap", "ref")} for r in panel]
    (C0_TMP / "panel_index.json").write_text(json.dumps(light, indent=1, default=str))
    # Store snaps for workers via a shared panel pickle
    (C0_TMP / "panel.pkl").write_bytes(pickle.dumps(panel))
    ts = tasks(panel, max_rollouts=max_rollouts)
    print(len(ts), "tasks", flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_run_one, ts), 1):
            print(i, len(ts), r, flush=True)
    summary = summarize()
    (C0_TMP / "baseline_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("per_ic",)} for k, v in summary.items()}, indent=1))
