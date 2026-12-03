"""D22 Part F: matched takeover diagnostics on representative failed rollouts.

For a failed rollout (arm, seed, episode) the live run is repeated deterministically up to the *entry of the failing
primitive* and its capture is saved; the production primitive is then re-invoked from that capture with identical
kwargs and identical (production-initialised, never reset) controller memory under different action providers.
This is a diagnostic takeover and is not part of the primary autonomous composition score.
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
TMP = ROOT / "results" / "experiments" / "d22_live_composition" / "_tmp"
DIAG = TMP / "diag"

CASES = [  # (arm, seed, ep, failure kind) -- primary (domain-gated) failed rollouts: all fail at slip_dualloop start
    ("B", 20, 6, "slip"), ("B", 22, 4, "slip"),
    ("A", 20, 2, "slip"), ("A", 20, 3, "slip"),
    ("C", 20, 2, "slip"), ("C", 20, 5, "slip"), ("C", 21, 0, "slip"),
    ("D", 20, 3, "slip"), ("D", 20, 5, "slip"),
]


CASES_UNGATED = [  # domain-gate-OFF probe (evaluate.py ungated): return_DOWN failures + a few slip failures
    ("A", 20, 1, "return"), ("C", 20, 1, "return"), ("C", 20, 7, "return"), ("D", 20, 1, "return"),
    ("A", 20, 2, "slip"), ("C", 20, 2, "slip"), ("C", 20, 5, "slip"), ("D", 20, 5, "slip"),
]
UNGATED = [False]


def case_key(arm, seed, ep, kind) -> str:
    return f"{arm}_s{seed}_e{ep}_{kind}"


def variants_for(arm: str, seed: int, kind: str):
    from experiments.precision.d22_live_composition.engine import arm_with_seed
    g = not UNGATED[0]
    v = [("neural_continuation", arm_with_seed(arm, seed, gate=g)), ("raw_oracle_continuation", arm_with_seed("O", 0))]
    if kind == "return":
        v.append(("neural+analytic_settle_damping", arm_with_seed(arm, seed, damp=1, gate=g)))
        v.append(("neural+analytic_settle_and_brake", arm_with_seed(arm, seed, damp=2, gate=g)))
    return v


def target_invocation(d: dict, kind: str) -> int | None:
    for iv in d["invs"]:
        ok = bool((iv["result"] or {}).get("ok"))
        if kind == "return" and iv["phase"].startswith("dzIn_return_DOWN") and iv["n_steps"] > 0 and not ok:
            return iv["id"]
        if kind == "slip" and iv["kind"] == "slip" and not ok:
            return iv["id"]
    return None


def _tape_arrays(eng) -> dict[str, Any]:
    t = eng.tape
    n = len(t)
    return {
        "n": n, "stage": [s.stage for s in t], "sub": [s.sub for s in t],
        "ang": np.asarray([s.ang for s in t], np.float64), "brk": np.asarray([s.brk for s in t], bool),
        "pre": np.stack([s.pre for s in t if s.pre is not None]) if n else np.zeros((0, 44), np.float32),
        "a_exec": np.asarray([s.a_exec for s in t], np.float32).reshape(-1, 7),
        "a_prod": np.asarray([s.a_prod for s in t], np.float32).reshape(-1, 7),
        "bil": np.asarray([s.bil for s in t], bool), "lat": np.asarray([s.lat for s in t], bool),
        "nmask": np.asarray([s.nmask for s in t], np.int32), "t": np.asarray([s.t for s in t], np.float64),
        "probe": [s.probe for s in t], "zmax": np.asarray([s.zmax for s in t], np.float64),
        "mem": np.asarray([s.mem if s.mem else (np.nan,) * 5 for s in t], np.float64).reshape(-1, 5),
    }


def run_case(case: tuple) -> dict[str, Any]:
    from experiments.precision.d22_live_composition import evaluate as ev
    from experiments.precision.d22_live_composition.engine import Engine, arm_with_seed

    arm, seed, ep, kind = case
    key = case_key(*case)
    ddir = TMP / "diag_ungated" if UNGATED[0] else DIAG
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / (key + ".pkl")
    try:
        if "env" not in ev._G:
            ev._init()
        src = TMP / "runs_ungated" if UNGATED[0] else ev.TMP
        with open(src / f"E_{arm}_s{seed}_e{ep}.pkl", "rb") as f:
            d = pickle.load(f)
        tid = target_invocation(d, kind)
        e = ev.episodes()[ep]
        blob = pickle.loads(Path(ev._G["pm"][e["traj_id"]]).read_bytes())
        eng = Engine(ev._G["env"], arm_with_seed(arm, seed, gate=not UNGATED[0]))
        eng.snap_target = tid
        eng.run(e["traj_id"], blob, ev._G["defaults"])
        snap = eng.snap
        if snap is None:
            raise RuntimeError("snapshot not captured (non-deterministic replay?)")
        res = {"case": case, "target_inv": tid, "kind_prim": snap["kind"], "phase": snap["phase"],
               "entry_tape_len": snap["tape_len"], "orig_result": d["invs"][tid]["result"],
               "entry_pre": d["invs"][tid]["entry_pre"], "variants": {}}
        for name, av in variants_for(arm, seed, kind):
            e2 = Engine(ev._G["env"], av)
            r = e2.continue_primitive(snap)
            tape = _tape_arrays(e2)
            tape["invs"] = [{"phase": iv.phase, "kind": iv.kind, "refs": iv.refs, "result": iv.result, "n_steps": iv.n_steps,
                             "fallback": iv.fallback_reason} for iv in e2.invs]
            res["variants"][name] = {"result": r, "final_err": e2.final_err, "tape": tape,
                                     "strict_survival": bool(tape["bil"].all()) if tape["n"] else True,
                                     "latched_any": bool(tape["lat"].any()) if tape["n"] else False,
                                     "n_steps": tape["n"]}
        res["error"] = None
    except Exception:  # noqa: BLE001
        res = {"case": case, "error": traceback.format_exc()}
    with open(out, "wb") as f:
        pickle.dump(res, f)
    return {"key": key, "err": res.get("error")}


def _init_worker(ungated: bool) -> None:
    from experiments.precision.d22_live_composition import evaluate as ev
    ev._init()
    UNGATED[0] = bool(ungated)


def main(workers: int = 8, ungated: bool = False) -> None:
    from experiments.precision.d22_live_composition import evaluate as ev
    ctx = mp.get_context("spawn")
    # the flag is applied inside every worker through the pool initializer
    with ctx.Pool(workers, initializer=_init_worker, initargs=(ungated,), maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(run_case, CASES_UNGATED if ungated else CASES):
            print(r, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8, ungated="--ungated" in sys.argv)
