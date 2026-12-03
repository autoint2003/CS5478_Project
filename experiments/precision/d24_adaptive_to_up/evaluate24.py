"""D24 workers: whole-skill production runs (D23 engine) with Oracle-assisted adaptive to_UP mixing."""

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
from experiments.precision.d24_adaptive_to_up.paths import D23_OUT, D24_TMP  # noqa: E402

TMP = D24_TMP / "runs"
_G: dict[str, Any] = {}
SEEDS = (20, 21, 22)
LAMBDAS = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)


def _init() -> None:
    from experiments.precision.d23_production_aligned.evaluate23 import _init as init23, _G as G23

    init23()
    _G.update(G23)


def task_key(t: dict) -> str:
    return f"{t['tag']}_s{t['seed']}_{t.get('eset', 'val')}{t['ep']}"


def run_task(t: dict) -> dict[str, Any]:
    from experiments.precision.d23_production_aligned.engine23 import arm_with_seed
    from experiments.precision.d23_production_aligned.evaluate23 import episodes, pack
    from experiments.precision.d24_adaptive_to_up.engine24 import Engine24, extras

    out = TMP / (task_key(t) + ".pkl")
    ent_out = TMP / "entries" / (task_key(t) + ".pkl")
    if out.exists() and not t.get("force"):
        return {"key": task_key(t), "cached": True}
    if "env" not in _G:
        _init()
    ep = episodes(t.get("eset", "val"))[t["ep"]]
    blob = pickle.loads(Path(_G["pm"][ep["traj_id"]]).read_bytes())
    arm = arm_with_seed(t["arm"], t["seed"], **t.get("over", {}))
    t0 = time.time()
    entries: list = []
    try:
        eng = Engine24(_G["env"], arm, t.get("d24"), audit=True, stop=True)
        eng.run(ep["traj_id"], blob, _G["defaults"])
        rec = pack(eng, t, time.time() - t0)
        rec.update(extras(eng))
        for g, ge in zip(rec["ghost"], rec["ghost_extra"]):
            g.update(ge)
        rec.pop("ghost_extra")
        rec["traj_id"], rec["donor"], rec["split"] = ep["traj_id"], ep["donor_id"], ep["split"]
        rec["error"] = None
        entries = eng.entries
    except Exception:  # noqa: BLE001
        rec = {"task": t, "error": traceback.format_exc(), "traj_id": ep["traj_id"], "donor": ep["donor_id"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(rec, f)
    if entries:
        ent_out.parent.mkdir(parents=True, exist_ok=True)
        with open(ent_out, "wb") as f:
            pickle.dump({"traj_id": ep["traj_id"], "entries": entries}, f)
    return {"key": task_key(t), "err": (rec.get("error") or "")[-300:] or None, "wall": time.time() - t0}


def run_all(tasks: list[dict], workers: int = 8) -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init, maxtasksperchild=6) as pool:
        for i, r in enumerate(pool.imap_unordered(run_task, tasks)):
            print(i + 1, len(tasks), r, flush=True)


# ------------------------------------------------------------------------------------------------ task lists
BASE = {"rot_down": False, "up_var": "adaptive", "cap_slip": True}


def n_val() -> int:
    from experiments.precision.d23_production_aligned.evaluate23 import episodes
    return len(episodes("val"))


def ext_tasks() -> list[dict]:
    from experiments.precision.d23_production_aligned.evaluate23 import episodes
    ts = []
    for es in ("val", "train"):
        for ep in range(len(episodes(es))):
            ts.append({"tag": "O", "arm": "O", "seed": 0, "eset": es, "ep": ep,
                       "over": {"log_x": True, "cap_slip": True, "cap_up": True}})
    return ts


def lam_tasks() -> list[dict]:
    ts = []
    for lam in LAMBDAS:
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": f"L{lam}", "arm": "A", "seed": sd, "ep": ep,
                           "over": {**BASE, "log_x": True, "cap_up": True}, "d24": {"mode": "lerp", "lam": lam}})
    return ts


def cl_tasks() -> list[dict]:
    """Part F: complete CORRECT_DZ_INWARD with only adaptive to_UP replaced by T1 / T2 (slip, return_DOWN analytic)."""
    ts = []
    for kind in ("t1", "t2"):
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": f"C{kind}", "arm": "A", "seed": sd, "ep": ep,
                           "over": {**BASE, "log_x": True, "cap_up": True}, "d24": {"up_model": kind}})
    return ts


LAMBDAS_EXTRA = [1e-4, 1e-3]    # supplementary scales below the specified grid (resolution of the fidelity threshold)


def lamx_tasks() -> list[dict]:
    ts = []
    for lam in LAMBDAS_EXTRA:
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": f"L{lam}", "arm": "A", "seed": sd, "ep": ep,
                           "over": {**BASE, "log_x": True, "cap_up": True}, "d24": {"mode": "lerp", "lam": lam}})
    return ts


def failed_pairs() -> list[tuple[int, int]]:
    """The nine D23 Arm A first-slip failures (seed, ic) from the retained D23 results file."""
    r = json.load(open(D23_OUT / "d23_results.json"))
    return sorted(tuple(x) for x in r["E"]["tags"]["A"]["fail_set_first_slip"])


PANEL = {
    # one live production branch at a time: Oracle rotation inside the branch, neural elsewhere
    "Oanti": {"mode": "stage_oracle", "stages": ["anti"]},
    "Ocross": {"mode": "stage_oracle", "stages": ["cross_far", "cross_near"]},
    "Ofar": {"mode": "stage_oracle", "stages": ["cross_far"]},
    "Onear": {"mode": "stage_oracle", "stages": ["cross_near"]},
    "Osettle": {"mode": "stage_oracle", "stages": ["settle"]},
    # sufficiency: neural rotation only inside one branch, Oracle elsewhere
    "Nanti": {"mode": "stage_neural", "stages": ["anti"]},
    "Ncross": {"mode": "stage_neural", "stages": ["cross_far", "cross_near"]},
    "Nfar": {"mode": "stage_neural", "stages": ["cross_far"]},
    "Nnear": {"mode": "stage_neural", "stages": ["cross_near"]},
    "Nsettle": {"mode": "stage_neural", "stages": ["settle"]},
    # exact direction / magnitude decomposition (rate_mem is the exact scalar magnitude)
    "dirN_magE": {"mode": "dirN_magE"},
    "dirE_magN": {"mode": "dirE_magN"},
    "alongE_offN": {"mode": "alongE_offN"},
    "alongN_offE": {"mode": "alongN_offE"},
}


def panel_tasks(names: list[str] | None = None, pairs: list[tuple[int, int]] | None = None) -> list[dict]:
    pairs = pairs or failed_pairs()
    ts = []
    for nm in names or list(PANEL):
        for sd, ep in pairs:
            ts.append({"tag": f"P_{nm}", "arm": "A", "seed": sd, "ep": ep,
                       "over": {**BASE, "log_x": True, "cap_up": True}, "d24": PANEL[nm]})
    return ts


def noise_tasks() -> list[dict]:
    """D23 correction: Gaussian rotation noise restricted to the adaptive to_UP variant (the only variant the network drives)."""
    ts = []
    for sg in (0.0016, 0.005):
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": f"Nad{sg}", "arm": "N", "seed": sd, "ep": ep,
                           "over": {"noise": sg, "noise_var": "adaptive", "cap_slip": True}})
    return ts


if __name__ == "__main__":
    which = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    tasks = {"ext": ext_tasks, "lam": lam_tasks, "panel": panel_tasks, "noise": noise_tasks, "lamx": lamx_tasks, "cl": cl_tasks}[which]()
    print(len(tasks), "tasks", flush=True)
    run_all(tasks, workers)
