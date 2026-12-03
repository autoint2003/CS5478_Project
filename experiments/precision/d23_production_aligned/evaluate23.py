"""D23 workers: one production CORRECT_DZ_INWARD execution per task (D22 engine + D23 additions)."""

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
from experiments.precision.d23_production_aligned.paths import D23_TMP  # noqa: E402

TMP = D23_TMP / "runs"
_G: dict[str, Any] = {}
PRE_D = 46


def _init() -> None:
    from experiments.precision.d21_structured_orientation.common import load_episode_list
    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics

    env = make_env()
    _G["env"] = env
    _G["defaults"] = snapshot_default_dynamics(env.sim)
    _G["pm"] = load_ic_path_map()
    allep = load_episode_list()
    _G["eps"] = {"val": [e for e in allep if e["split"] == "val"], "train": [e for e in allep if e["split"] == "train"]}


def episodes(eset: str = "val") -> list[dict]:
    if "eps" not in _G:
        from experiments.precision.d21_structured_orientation.common import load_episode_list
        allep = load_episode_list()
        _G["eps"] = {"val": [e for e in allep if e["split"] == "val"], "train": [e for e in allep if e["split"] == "train"]}
    return _G["eps"][eset]


def task_key(t: dict) -> str:
    return f"{t['tag']}_s{t['seed']}_{t.get('eset', 'val')}{t['ep']}"


def _arrays(tape) -> dict[str, Any]:
    n = len(tape)
    return {
        "n": n, "sub": [s.sub for s in tape], "stage": [s.stage for s in tape], "tag": [s.tag for s in tape],
        "pre": np.stack([s.pre for s in tape]).astype(np.float32) if n else np.zeros((0, PRE_D), np.float32),
        "a_exec": np.asarray([s.a_exec for s in tape], np.float32).reshape(-1, 7),
        "a_prod": np.asarray([s.a_prod for s in tape], np.float32).reshape(-1, 7),
        "nmask": np.asarray([s.nmask for s in tape], np.int32), "bil": np.asarray([s.bil for s in tape], bool),
        "lat": np.asarray([s.lat for s in tape], bool),
        "t": np.asarray([s.t for s in tape], np.float64), "inv_id": np.asarray([s.inv_id for s in tape], np.int32),
        "mem": np.asarray([s.mem if s.mem else (np.nan,) * 5 for s in tape], np.float64).reshape(-1, 5),
        "x": np.stack([s.x if s.x is not None else np.full(39, np.nan, np.float32) for s in tape]).astype(np.float32)
        if n else np.zeros((0, 39), np.float32),
        "npost": np.asarray([s.npost if s.npost else (-1, -1) for s in tape], np.int32).reshape(-1, 2),
        "amin": np.asarray([s.amin for s in tape], np.float64), "amax": np.asarray([s.amax for s in tape], np.float64),
        "brk": np.asarray([s.brk for s in tape], bool), "ang": np.asarray([s.ang for s in tape], np.float64),
    }


def pack(eng, t: dict, wall: float) -> dict[str, Any]:
    tape = eng.tape
    n = len(tape)
    inv_info = []
    ids_in_tape = {s.inv_id for s in tape}
    for iv in eng.invs:
        inv_info.append({
            "id": iv.id, "kind": iv.kind, "phase": iv.phase, "variant": iv.variant, "eligible": iv.eligible,
            "fallback": iv.fallback_reason, "n_steps": iv.n_steps, "n_desync": iv.n_desync, "result": iv.result,
            "refs": iv.refs, "t0": iv.t0, "entry_pre": iv.entry_pre, "exit_pre": iv.exit_pre,
            "start_tape": iv.start_tape, "in_tape": iv.id in ids_in_tape,
            "kw": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else None) for k, v in iv.kw.items()},
        })
    skill = None
    if eng.skill is not None:
        skill = dict(eng.skill)
        skill["rz_actions"] = np.asarray(skill["rz_actions"], np.float32)
    out = {"task": t, "wall_s": wall, "n": n, "probe": [s.probe for s in tape]}
    out.update(_arrays(tape))
    out.update({
        "probe": [s.probe for s in tape],
        "audit": np.asarray([s.audit if s.audit else (np.nan,) * 3 for s in tape], np.float64).reshape(-1, 3),
        "invs": inv_info, "dz_calls": eng.dz_calls, "rb": eng.rb_events,
        "skill": skill, "final_err": eng.final_err, "final_state": getattr(eng, "final_state", None),
        "fallbacks": eng.fallbacks, "asm_viol": eng.asm_viol, "desync": eng.desync,
        "unknown_restore": eng.unknown_restore, "total_calls": eng.total_calls,
        "ghost": [dict(_arrays(g["recs"]), to=g["to"]) for g in eng.ghost],
    })
    return out


def run_task(t: dict) -> dict[str, Any]:
    from experiments.precision.d23_production_aligned.engine23 import Engine, arm_with_seed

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
    entries = []
    try:
        eng = Engine(_G["env"], arm, audit=True, stop=True)
        res = eng.run(ep["traj_id"], blob, _G["defaults"])
        rec = pack(eng, t, time.time() - t0)
        rec["traj_id"], rec["donor"], rec["split"] = ep["traj_id"], ep["donor_id"], ep["split"]
        r = res["res"]
        rec["run_precision"] = None if r is None else {
            "status": r.status, "phases": list(r.phases), "n_actions": len(r.actions), "failures": list(r.failures),
            "note": r.note, "precision_executed": bool(r.precision_executed)}
        rec["error"] = None
        entries = eng.entries
        rec["entry_meta"] = [{k: v for k, v in e.items() if k in ("inv_id", "kind", "phase", "variant", "tape_len", "t0")}
                             for e in entries]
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
    done = 0
    with ctx.Pool(workers, initializer=_init, maxtasksperchild=6) as pool:
        for r in pool.imap_unordered(run_task, tasks):
            done += 1
            print(done, len(tasks), r, flush=True)


# ---------------------------------------------------------------------------------------------- task lists
SEEDS = (20, 21, 22)
CAP = {"cap_slip": True, "cap_ret": True}


def n_val() -> int:
    return len(episodes("val"))


def n_train() -> int:
    return len(episodes("train"))


def ext_tasks() -> list[dict]:
    """Raw production Oracle on every training + validation donor episode (data extraction + entry capture)."""
    ts = []
    for es in ("val", "train"):
        for ep in range(len(episodes(es))):
            ts.append({"tag": "O", "arm": "O", "seed": 0, "eset": es, "ep": ep,
                       "over": {"log_x": True, **CAP}})
    return ts


def arm_tasks() -> list[dict]:
    ts = []
    for arm in ("A", "C", "D", "B"):
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": arm, "arm": arm, "seed": sd, "ep": ep,
                           "over": {"log_x": False, **({"cap_slip": True} if arm != "B" else {"cap_slip": True})}})
    return ts


# noise grid around the measured neural RMS errors (to_UP rotation 1.6e-3 normalised, slip grip 2-5e-3)
ROT_SIG = (0.0005, 0.0016, 0.005)
GRIP_SIG = (0.001, 0.003, 0.01)
CORR_PHI = 0.95


def noise_tasks() -> list[dict]:
    ts = []
    for sg in ROT_SIG:
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": f"Nrot{sg}", "arm": "N", "seed": sd, "ep": ep, "over": {"noise": sg}})
    for sg in GRIP_SIG:
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": f"Ngrip{sg}", "arm": "N", "seed": sd, "ep": ep, "over": {"gnoise": sg}})
    for ep in range(n_val()):  # numerical round-trip control: every neural code path with a perfect network
        ts.append({"tag": "Asm", "arm": "C", "seed": 20, "ep": ep, "over": {"assembly": True}})
    for sd in SEEDS:  # temporally correlated controls at comparable (stationary) RMS
        for ep in range(n_val()):
            ts.append({"tag": f"Ncrot0.0016", "arm": "N", "seed": sd, "ep": ep,
                       "over": {"noise": 0.0016, "noise_corr": CORR_PHI}})
            ts.append({"tag": f"Ncgrip0.003", "arm": "N", "seed": sd, "ep": ep,
                       "over": {"gnoise": 0.003, "gnoise_corr": CORR_PHI}})
    return ts


def up_tasks() -> list[dict]:
    """Part D: causal upstream interventions (neural to_UP only; Oracle slip, Oracle return_DOWN)."""
    ts = []
    for sd in SEEDS:
        for ep in range(n_val()):
            ts.append({"tag": "U1", "arm": "A", "seed": sd, "ep": ep, "over": {"rot_down": False, "cap_slip": True}})
            ts.append({"tag": "U1f", "arm": "A", "seed": sd, "ep": ep,
                       "over": {"rot_down": False, "up_var": "fixed", "cap_slip": True}})
            ts.append({"tag": "U1a", "arm": "A", "seed": sd, "ep": ep,
                       "over": {"rot_down": False, "up_var": "adaptive", "cap_slip": True}})
    return ts


def comp_tasks() -> list[dict]:
    """Part H (conditional): D22-style composition rerun with the retrained return_DOWN model R2 (to_UP / slip nets unchanged)."""
    ts = []
    for arm in ("A", "C", "D"):
        for sd in SEEDS:
            for ep in range(n_val()):
                ts.append({"tag": f"{arm}_R2", "arm": arm, "seed": sd, "ep": ep, "over": {"rd_model": "r2", "cap_slip": True}})
    return ts


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "all":
        tasks = ext_tasks() + arm_tasks() + noise_tasks()
    else:
        tasks = {"ext": ext_tasks, "arms": arm_tasks, "noise": noise_tasks, "up": up_tasks, "comp": comp_tasks}[which]()
    run_all(tasks, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
