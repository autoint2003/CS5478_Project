"""D22 workers: run one production CORRECT_DZ_INWARD execution per task and store a compact raw record in _tmp."""

from __future__ import annotations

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
TMP = ROOT / "results" / "experiments" / "d22_live_composition" / "_tmp" / "runs"

_G: dict[str, Any] = {}


def _init() -> None:
    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
    from experiments.precision.d21_structured_orientation.common import load_episode_list

    env = make_env()
    _G["env"] = env
    _G["defaults"] = snapshot_default_dynamics(env.sim)
    _G["pm"] = load_ic_path_map()
    _G["eps"] = [e for e in load_episode_list() if e["split"] == "val"]


def episodes() -> list[dict]:
    if "eps" not in _G:
        from experiments.precision.d21_structured_orientation.common import load_episode_list
        _G["eps"] = [e for e in load_episode_list() if e["split"] == "val"]
    return _G["eps"]


def task_key(t: dict) -> str:
    return f"{t['mode']}_{t['arm']}_s{t['seed']}_e{t['ep']}" + (("_asm1" if t.get("snap") else "_asm") if t.get("assembly") else "") + (f"_sig{t['sigma']}" if t.get("sigma") else "")


def _arrays(tape) -> dict[str, Any]:
    n = len(tape)
    return {
        "n": n, "sub": [s.sub for s in tape], "stage": [s.stage for s in tape],
        "pre": np.stack([s.pre for s in tape]).astype(np.float32) if n else np.zeros((0, 44), np.float32),
        "a_exec": np.asarray([s.a_exec for s in tape], np.float32).reshape(-1, 7),
        "a_prod": np.asarray([s.a_prod for s in tape], np.float32).reshape(-1, 7),
        "nmask": np.asarray([s.nmask for s in tape], np.int32), "bil": np.asarray([s.bil for s in tape], bool),
        "lat": np.asarray([s.lat for s in tape], bool), "zmax": np.asarray([s.zmax for s in tape], np.float64),
        "t": np.asarray([s.t for s in tape], np.float64), "inv_id": np.asarray([s.inv_id for s in tape], np.int32),
        "mem": np.asarray([s.mem if s.mem else (np.nan,) * 5 for s in tape], np.float64).reshape(-1, 5),
    }


def pack(eng, t: dict, wall: float) -> dict[str, Any]:
    tape = eng.tape
    n = len(tape)
    pre = np.stack([s.pre if s.pre is not None else np.full(44, np.nan, np.float32) for s in tape]) if n else np.zeros((0, 44), np.float32)
    inv_info = []
    ids_in_tape = {s.inv_id for s in tape}
    for iv in eng.invs:
        inv_info.append({
            "id": iv.id, "kind": iv.kind, "phase": iv.phase, "variant": iv.variant, "eligible": iv.eligible,
            "fallback": iv.fallback_reason, "n_steps": iv.n_steps, "n_desync": iv.n_desync, "result": iv.result,
            "refs": iv.refs, "t0": iv.t0, "entry_pre": iv.entry_pre, "exit_pre": iv.exit_pre, "start_tape": iv.start_tape, "in_tape": iv.id in ids_in_tape,
            "kw": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else None) for k, v in iv.kw.items()},
        })
    skill = None
    if eng.skill is not None:
        skill = dict(eng.skill)
        skill["rz_actions"] = np.asarray(skill["rz_actions"], np.float32)
    return {
        "task": t, "wall_s": wall, "n": n,
        "sub": [s.sub for s in tape], "probe": [s.probe for s in tape],
        "a_exec": np.asarray([s.a_exec for s in tape], np.float32).reshape(-1, 7),
        "a_prod": np.asarray([s.a_prod for s in tape], np.float32).reshape(-1, 7),
        "nmask": np.asarray([s.nmask for s in tape], np.int32), "tag": [s.tag for s in tape],
        "bil": np.asarray([s.bil for s in tape], bool), "lat": np.asarray([s.lat for s in tape], bool),
        "zmax": np.asarray([s.zmax for s in tape], np.float64), "t": np.asarray([s.t for s in tape], np.float64),
        "inv_id": np.asarray([s.inv_id for s in tape], np.int32),
        "audit": np.asarray([s.audit if s.audit else (np.nan,) * 3 for s in tape], np.float64).reshape(-1, 3),
        "mem": np.asarray([s.mem if s.mem else (np.nan,) * 5 for s in tape], np.float64).reshape(-1, 5),
        "pre": pre, "invs": inv_info, "dz_calls": eng.dz_calls, "rb": eng.rb_events,
        "skill": skill, "final_err": eng.final_err, "final_state": getattr(eng, "final_state", None),
        "fallbacks": eng.fallbacks, "asm_viol": eng.asm_viol, "desync": eng.desync,
        "unknown_restore": eng.unknown_restore, "total_calls": eng.total_calls,
        "stage": [s.stage for s in tape],
        "ghost": [dict(_arrays(g["recs"]), to=g["to"]) for g in eng.ghost],
    }


def run_task(t: dict) -> dict[str, Any]:
    from experiments.precision.d22_live_composition.engine import Engine, arm_with_seed

    out = (TMP.parent / t["outdir"] if t.get("outdir") else TMP) / (task_key(t) + ".pkl")
    if out.exists() and not t.get("force"):
        return {"key": task_key(t), "cached": True}
    if "env" not in _G:
        _init()
    ep = episodes()[t["ep"]]
    blob = pickle.loads(Path(_G["pm"][ep["traj_id"]]).read_bytes())
    arm = arm_with_seed(t["arm"], t["seed"], bool(t.get("assembly")), bool(t.get("snap")), float(t.get("sigma", 0.0)),
                         gate=not bool(t.get("ungated")))
    mode = t["mode"]
    t0 = time.time()
    try:
        eng = Engine(_G["env"], arm, audit=True, stop=(mode != "U0"), observer_only=(mode in ("U0", "U1")))
        res = eng.run(ep["traj_id"], blob, _G["defaults"])
        rec = pack(eng, t, time.time() - t0)
        rec["traj_id"] = ep["traj_id"]
        rec["donor"] = ep["donor_id"]
        r = res["res"]
        rec["run_precision"] = None if r is None else {
            "status": r.status, "phases": list(r.phases), "n_actions": len(r.actions), "failures": list(r.failures),
            "note": r.note, "precision_executed": bool(r.precision_executed)}
        rec["error"] = None
    except Exception:  # noqa: BLE001
        rec = {"task": t, "error": traceback.format_exc(), "traj_id": ep["traj_id"], "donor": ep["donor_id"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(rec, f)
    return {"key": task_key(t), "err": rec.get("error"), "wall": time.time() - t0}


def run_all(tasks: list[dict], workers: int = 14) -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    done = 0
    with ctx.Pool(workers, initializer=_init, maxtasksperchild=6) as pool:
        for r in pool.imap_unordered(run_task, tasks):
            done += 1
            print(done, len(tasks), r, flush=True)


def identity_tasks() -> list[dict]:
    n = len(episodes())
    ts = []
    for ep in range(n):
        ts.append({"mode": "U0", "arm": "O", "seed": 0, "ep": ep})
        ts.append({"mode": "U1", "arm": "O", "seed": 0, "ep": ep})
        ts.append({"mode": "E", "arm": "O", "seed": 0, "ep": ep})
        ts.append({"mode": "E", "arm": "C", "seed": 20, "ep": ep, "assembly": True})
        ts.append({"mode": "E", "arm": "D", "seed": 20, "ep": ep, "assembly": True})
    return ts


def snap_tasks() -> list[dict]:
    return [{"mode": "E", "arm": a, "seed": 20, "ep": ep, "assembly": True, "snap": True}
            for ep in range(len(episodes())) for a in ("C", "D")]


def z_tasks() -> list[dict]:
    n = len(episodes())
    return [{"mode": "E", "arm": "O", "seed": 0, "ep": ep} for ep in range(n)] + \
           [{"mode": "E", "arm": "Z", "seed": 20, "ep": ep} for ep in range(n)]


def noise_tasks() -> list[dict]:
    return [{"mode": "E", "arm": "N", "seed": sd, "ep": ep, "sigma": sg}
            for sg in (0.0016, 0.0005, 0.005) for sd in (20, 21, 22) for ep in range(len(episodes()))]


def mask_tasks() -> list[dict]:
    return [{"mode": "E", "arm": a, "seed": sd, "ep": ep} for a in ("Cm", "Dm", "Am") for sd in (20, 21, 22)
            for ep in range(len(episodes()))]


def zm_tasks() -> list[dict]:
    return [{"mode": "E", "arm": "Zm", "seed": 20, "ep": ep} for ep in range(len(episodes()))]


def ungated_tasks() -> list[dict]:
    """Diagnostic probe: D21 rotation networks applied without the validated-domain gate (results -> runs_ungated)."""
    return [{"mode": "E", "arm": a, "seed": sd, "ep": ep, "ungated": True, "outdir": "runs_ungated"}
            for a in ("A", "C", "D") for sd in (20, 21, 22) for ep in range(len(episodes()))]


def arm_tasks() -> list[dict]:
    n = len(episodes())
    ts = []
    for arm in ("C", "D", "A", "B"):
        for seed in (20, 21, 22):
            for ep in range(n):
                ts.append({"mode": "E", "arm": arm, "seed": seed, "ep": ep})
    return ts


if __name__ == "__main__":
    which = sys.argv[1]
    tasks = {"identity": identity_tasks, "snap": snap_tasks, "arms": arm_tasks, "z": z_tasks, "noise": noise_tasks, "mask": mask_tasks, "zm": zm_tasks, "ungated": ungated_tasks}[which]()
    run_all(tasks, int(sys.argv[2]) if len(sys.argv) > 2 else 14)
