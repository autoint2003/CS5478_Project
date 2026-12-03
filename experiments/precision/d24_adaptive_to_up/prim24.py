"""D24 Part F(1): closed-loop *primitive-level* adaptive to_UP execution from live production entries.

Each val episode's Raw-Oracle adaptive to_UP primitive-entry capture (committed, ``cap_up``) is re-invoked through the
unmodified production primitive with: Raw Oracle, frozen D21 (T0), T1 and T2 (seeds 20/21/22).  Controller memory is
production-initialised at primitive entry.  Metric: production primitive result (``ok`` = reached the tolerance, settled).
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d24_adaptive_to_up.paths import D24_TMP  # noqa: E402

RUNS = D24_TMP / "runs"
OUT = D24_TMP / "prim"
_G: dict = {}


def _init() -> None:
    from experiments.precision.d23_production_aligned import local23 as L

    L._init()
    _G["env"] = L._G["env"]


def entry_list() -> list[dict]:
    ents = []
    for p in sorted((RUNS / "entries").glob("O_s0_val*.pkl")):
        d = pickle.loads(p.read_bytes())
        for i, e in enumerate(d["entries"]):
            if e["kind"] == "tilt" and e["variant"] == "to_UP_adaptive":
                ents.append({"key": p.stem, "idx": i, "ep": int(p.stem.rsplit("val", 1)[1])})
    return ents


def run_one(t: dict) -> dict:
    from experiments.precision.d23_production_aligned import local23 as L
    from experiments.precision.d23_production_aligned.engine23 import Arm
    from experiments.precision.d24_adaptive_to_up.engine24 import Engine24

    out = OUT / f"{t['ctl']}_{t['seed']}_{t['key']}_{t['idx']}.pkl"
    if out.exists():
        return {"key": out.name, "cached": True}
    if "env" not in _G:
        _init()
    d = pickle.loads((RUNS / "entries" / f"{t['key']}.pkl").read_bytes())
    e = d["entries"][t["idx"]]
    L.set_dynamics(_G["env"], d["traj_id"])
    if t["ctl"] == "O":
        arm, d24 = Arm("O"), None
    else:
        arm = Arm(t["ctl"], rot=True, rot_down=False, up_var="adaptive", seed=int(t["seed"]), log_x=True)
        d24 = {"up_model": t["ctl"].lower()} if t["ctl"] in ("T1", "T2") else None
    eng = Engine24(_G["env"], arm, d24, audit=False, stop=False)
    snap = {"capture": e["blob"]["capture"], "blob": e["blob"], "kw": dict(e["kw"]), "kind": "tilt", "prev": e["prev"]}
    t0 = time.time()
    try:
        res = eng.continue_primitive(snap)
        rows = [r for r in eng.tape if r.probe is None]
        rec = {"task": t, "result": res, "final_err": {k: float(v) if np.isscalar(v) else None for k, v in (eng.final_err or {}).items()},
               "n_rows": len(rows), "n_neural": int(sum(1 for r in rows if r.tag == "D21:to_UP")),
               "a_exec": np.asarray([r.a_exec for r in rows], np.float32).reshape(-1, 7),
               "a_prod": np.asarray([r.a_prod for r in rows], np.float32).reshape(-1, 7),
               "pre": np.stack([r.pre for r in rows]).astype(np.float32) if rows else None,
               "x": np.stack([r.x for r in rows if r.x is not None]).astype(np.float32) if arm.rot else None,
               "traj_id": d["traj_id"], "error": None, "wall": time.time() - t0}
    except Exception:  # noqa: BLE001
        rec = {"task": t, "error": traceback.format_exc()}
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(rec))
    return {"key": out.name, "err": (rec.get("error") or "")[-300:] or None, "wall": time.time() - t0}


def tasks() -> list[dict]:
    ts = []
    for e in entry_list():
        ts.append({**e, "ctl": "O", "seed": 0})
        for ctl in ("T0", "T1", "T2"):
            for sd in (20, 21, 22):
                ts.append({**e, "ctl": ctl, "seed": sd})
    return ts


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ts = tasks()
    print(len(ts), "tasks", flush=True)
    with mp.get_context("spawn").Pool(n, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, ts), 1):
            print(i, len(ts), r, flush=True)
