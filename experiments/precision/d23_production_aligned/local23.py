"""D23 matched slip-entry evaluator.

Two evaluators run from *exactly the same* committed live slip-entry state (production ``blob['capture']``, previous
action, production goal / kwargs):

* ``prod_slip``  : the unmodified production primitive ``run_goal_aware_axial_slip`` re-invoked through the D22/D23
                   engine (strict production semantics: first non-bilateral step aborts; production stop rules, brake,
                   regrip and hold all active; controller memory production-initialised at primitive entry);
* ``d20_slip``   : the D20 local protocol (``LocalSlipDualLoop`` memory, ``commit_executed`` semantics, no first-loss abort,
                   continues until support drop / goal-and-bilateral / MAX_SLIP_STEPS) with a rich per-step contact log.

Controllers: raw Oracle, D20 neural motion + absolute grip, D20 neural motion + incremental grip (frozen checkpoints).
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d23_production_aligned.paths import D23_TMP  # noqa: E402

LOC = D23_TMP / "local"
_G: dict[str, Any] = {}


def _init() -> None:
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics

    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map

    env = make_env()
    _G["env"] = env
    _G["defaults"] = snapshot_default_dynamics(env.sim)
    _G["pm"] = load_ic_path_map()
    _G["ent_cache"] = {}
    _G["blob0"] = {}


def get_entry(src: str, idx: int) -> dict:
    """src = 'runs/entries/<key>.pkl'"""
    c = _G["ent_cache"]
    if src not in c:
        c.clear()
        c[src] = pickle.loads((D23_TMP / src).read_bytes())
    e = c[src]["entries"][idx]
    e["traj_id"] = c[src]["traj_id"]
    return e


def set_dynamics(env, traj_id: str) -> None:
    """Re-install the episode's physical identity (dynamics override) exactly as the production run / D20 harness do
    (``restore_d18_ic``); entry captures themselves do not carry it, so it must be applied before every restore."""
    from experiments.precision.d18_slip_dagger import dualloop_local as dl18

    if traj_id not in _G["blob0"]:
        _G["blob0"][traj_id] = pickle.loads(Path(_G["pm"][traj_id]).read_bytes())
    cap0 = _G["blob0"][traj_id]["capture"]
    ov = dl18.resolve_episode_dynamics(cap0, traj_id, _G["defaults"])
    dl18.restore_default_dynamics(env.sim, _G["defaults"])
    if ov is not None:
        dl18.apply_dynamics_override(env.sim, ov)


# ------------------------------------------------------------------------------------------ contact geometry
def _geoms_of(sim, body: int) -> np.ndarray:
    return np.where(np.asarray(sim.model.geom_bodyid) == int(body))[0]


def contact_snapshot(sim) -> dict[str, Any]:
    """Exact object-finger contact state in the *production* sense (any MuJoCo contact between the object body and a
    finger body counts; no force threshold) plus continuous gap distances for separation analysis."""
    m, d, ids = sim.model, sim.data, sim.ids
    obj, lb, rb = int(ids.object_body), int(ids.left_body), int(ids.right_body)
    con = []
    force = np.zeros(6)
    for i in range(int(d.ncon)):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[int(c.geom1)]), int(m.geom_bodyid[int(c.geom2)])
        if obj not in (b1, b2):
            continue
        other = b2 if b1 == obj else b1
        if other not in (lb, rb):
            continue
        mujoco.mj_contactForce(m, d, i, force)
        g_f, g_o = (int(c.geom2), int(c.geom1)) if b1 == obj else (int(c.geom1), int(c.geom2))
        con.append((("L" if other == lb else "R"), g_f, g_o, abs(float(force[0])), float(c.dist), float(c.includemargin)))
    og = _geoms_of(sim, obj)
    gap = {}
    fromto = np.zeros(6)
    for nm, body in (("L", lb), ("R", rb)):
        best = 1e9
        for gf in _geoms_of(sim, body):
            for go in og:
                dist = mujoco.mj_geomDistance(m, d, int(gf), int(go), 0.05, fromto)
                best = min(best, float(dist))
        gap[nm] = best
    return {"con": con, "gapL": gap["L"], "gapR": gap["R"]}


# ------------------------------------------------------------------------------------------ evaluators
def _spec_arm(spec: dict):
    from experiments.precision.d23_production_aligned.engine23 import Arm

    if spec["kind"] == "oracle":
        return Arm("O")
    return Arm("x", slip=True, grip=spec["kind"], seed=int(spec["seed"]))


def prod_slip(env, entry: dict, spec: dict) -> dict[str, Any]:
    """Strict production semantics from the captured slip entry."""
    from experiments.precision.d23_production_aligned.engine23 import Engine

    set_dynamics(env, entry["traj_id"])
    eng = Engine(env, _spec_arm(spec), audit=False, stop=False)
    snap = {"capture": entry["blob"]["capture"], "blob": entry["blob"], "kw": dict(entry["kw"]), "kind": "slip",
            "prev": entry["prev"]}
    res = eng.continue_primitive(snap)
    rows = [r for r in eng.tape if r.sub == "dzIn_slip_dualloop" and r.probe is None]
    out = {"result": res, "n_slip": len(rows),
           "a_exec": np.asarray([r.a_exec for r in rows], np.float32).reshape(-1, 7),
           "a_prod": np.asarray([r.a_prod for r in rows], np.float32).reshape(-1, 7),
           "bil": np.asarray([r.bil for r in rows], bool), "lat": np.asarray([r.lat for r in rows], bool),
           "pre": np.stack([r.pre for r in rows]).astype(np.float32) if rows else np.zeros((0, 46), np.float32),
           "mem": np.asarray([r.mem if r.mem else (np.nan,) * 5 for r in rows], np.float64).reshape(-1, 5),
           "amin": np.asarray([r.amin for r in rows], np.float64),
           "subs": [r.sub for r in eng.tape],
           "ok": bool(res.get("ok")), "first_nonbil": next((i for i, r in enumerate(rows) if not r.bil), None)}
    return out


def d20_slip(env, entry: dict, spec: dict, detail: bool = True) -> dict[str, Any]:
    """D20 local protocol from the captured live slip entry (D20 loop semantics, D20 ``summarize``)."""
    from data_generation.oracles.precision.mechanics.dual_loop import sample_state
    from data_generation.oracles.precision.residuals import evaluate_slip_goal, measure_errors
    from envs.outcomes.horizon_outcome import recovery_failed
    from envs.outcomes.support_drop import latched
    from envs.simulation.capture import restore_capture
    from envs.step_legal import step_legal
    from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import _measure_step
    from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys
    from experiments.precision.d18_slip_dagger.dualloop_local import LocalSlipDualLoop, make_slip_goal
    from experiments.precision.d20_structured_feedback.common import (
        MAX_SLIP_STEPS, A_MAX, A_MIN, DA_MAX, grip_execute, grip_features, motion_features, world_up_in_hand,
        world_vz_from_action,
    )
    from experiments.precision.d20_structured_feedback.rollout import summarize
    from experiments.precision.d23_production_aligned.engine23 import models_for

    kind = spec["kind"]
    models = models_for(_spec_arm(spec)) if kind != "oracle" else None
    blob, kw = entry["blob"], entry["kw"]
    live_goal = kw["goal"]
    set_dynamics(env, entry["traj_id"])
    restore_capture(env, blob["capture"])
    env._prev = np.array(entry["prev"], np.float32).copy()
    s0 = sample_state(env.sim)
    shadow = LocalSlipDualLoop()
    shadow.reset_entry(s0["fn_tot"])
    z_ref = kw.get("z_ref")
    z_ref = float(env.sim.data.xpos[env.sim.ids.object_body][2]) if z_ref is None else float(z_ref)
    tol = float(live_goal.axis_tol_mm)
    goal = make_slip_goal(tol)
    dvec = np.asarray(live_goal.desired_direction, float)
    dvec = dvec / np.linalg.norm(dvec)
    p0 = np.asarray(s0["p_c_h"], float)
    prev = np.array(entry["prev"], np.float32).copy()

    states = [_measure_step(env.sim)]
    log = {"pre_con": [contact_snapshot(env.sim)] if detail else [], "disp": [0.0], "pf": [], "lat": [latched(env.sim)],
           "hand": [np.asarray(env.sim.data.xpos[env.sim.ids.hand_body], float).copy()],
           "objv": [np.asarray(env.sim.data.cvel[env.sim.ids.object_body][3:6], float).copy()],
           "st": [], "mem": [], "vrel": [], "wrel": [], "esg": []}
    acts, prevs, exps, valid, hand_z, cmd_vzw, pre_fa = [], [], [], [], [], [], []
    lost = 0
    first_prod_abort = None
    oal = False        # "oracle after loss": hand control to the raw Oracle from the first post-event step on
    for k in range(MAX_SLIP_STEPS):
        hit, _ = evaluate_slip_goal(measure_errors(env.sim), goal)
        if hit and states[-1]["bilateral"]:
            break
        rp_k = extract_raw_phys(env.sim)
        st_sim = sample_state(env.sim)
        pre_mem = shadow.pre_memory()
        s_prop, a_exp = shadow.propose_local_expert(env.sim, st_sim, z_ref)
        if spec.get("oal") and not states[-1]["bilateral"]:
            oal = True
        if kind == "oracle" or oal:
            act = np.asarray(a_exp, np.float32)
        else:
            xm = motion_features(rp_k, z_ref)[None]
            xg = grip_features(rp_k, pre_mem, float(prev[6]))[None]
            mot = np.clip(models["motion"].predict(xm)[0], -1.0, 1.0)
            y = float(models[kind].predict(xg)[0, 0])
            g = grip_execute(kind, y, float(pre_mem[2]))
            act = np.asarray(a_exp, np.float32).copy()
            act[0:3] = mot.astype(np.float32)
            act[3:6] = 0.0
            act[6] = np.float32(g)
        exps.append(np.asarray(a_exp, np.float32))
        valid.append(True)
        prevs.append(prev.copy())
        hand_z.append(float(rp_k[1]))
        pre_fa.append(float(pre_mem[2]))
        cmd_vzw.append(float(world_vz_from_action(act[:3], world_up_in_hand(rp_k))))
        log["st"].append((float(st_sim["fn_L"]), float(st_sim["fn_R"]), int(st_sim["nL"]), int(st_sim["nR"])))
        log["mem"].append(np.asarray(pre_mem, np.float64))
        log["vrel"].append(np.asarray(st_sim["v_rel_h"], float).copy())
        log["wrel"].append(np.asarray(st_sim["w_rel_h"], float).copy() if "w_rel_h" in st_sim else np.zeros(3))
        log["esg"].append(np.asarray(st_sim["e_signed_mm"], float).copy())
        step_legal(env.sim, act)
        env._prev = act.copy()
        prev = act.copy()
        acts.append(act)
        shadow.commit_executed(s_prop, act)
        states.append(_measure_step(env.sim))
        failed, lost = recovery_failed(env.sim, blob["ref"], lost)
        lt = bool(latched(env.sim))
        log["pf"].append(bool(failed))
        log["lat"].append(lt)
        if first_prod_abort is None and (failed or lt or not states[-1]["bilateral"]):
            first_prod_abort = k          # the step after which production would have aborted
        if detail:
            log["pre_con"].append(contact_snapshot(env.sim))
        log["disp"].append(float(np.dot(np.asarray(sample_state(env.sim)["p_c_h"], float) - p0, dvec)) * 1e3)
        log["hand"].append(np.asarray(env.sim.data.xpos[env.sim.ids.hand_body], float).copy())
        log["objv"].append(np.asarray(env.sim.data.cvel[env.sim.ids.object_body][3:6], float).copy())
        if states[-1]["support_drop"]:
            break
    summ = summarize(states, acts, prevs, exps, valid, z_ref, tol, hand_z, cmd_vzw, pre_fa)
    A = np.asarray(acts, np.float32).reshape(-1, 7)
    return {"summary": summ, "acts": A, "oal_step": None, "cmd_vzw": np.asarray(cmd_vzw, float),
            "hand_z": np.asarray(hand_z, float), "pre_mem_a": np.asarray(pre_fa, float), "exps": np.asarray(exps, np.float32).reshape(-1, 7),
            "bil": np.array([s["bilateral"] for s in states], bool),
            "dz_mm": np.array([s["dz_mm"] for s in states], float),
            "obj_z": np.array([s["obj_z"] for s in states], float),
            "fn_L": np.array([s["fn_L"] for s in states], float), "fn_R": np.array([s["fn_R"] for s in states], float),
            "sd": np.array([s["support_drop"] for s in states], bool), "first_prod_abort": first_prod_abort,
            "log": {k: (np.asarray(v) if k not in ("pre_con",) else v) for k, v in log.items()},
            "z_ref": z_ref, "tol": tol, "a_min_local": float(shadow.ctl.force.a_min),
            "goal_live": {"axis": live_goal.axis, "tol": float(live_goal.axis_tol_mm),
                          "max_safe_travel_mm": float(live_goal.max_safe_travel_mm),
                          "max_duration_s": float(live_goal.max_duration_s),
                          "dir": np.asarray(live_goal.desired_direction, float).tolist(),
                          "target_signed_mm": live_goal.target_signed_mm,
                          "use_euclidean_stop": bool(live_goal.use_euclidean_stop)}}


def _ret_arm(spec: dict):
    from experiments.precision.d23_production_aligned.engine23 import Arm

    k, sd = spec["kind"], int(spec.get("seed", 0))
    if k == "oracle":
        return Arm("O")
    if k == "r0":
        return Arm("x", rot=True, rot_up=False, seed=sd, rd_model="d21")
    if k == "r1":
        return Arm("x", rot=True, rot_up=False, seed=sd, rd_model="d21", mask=True)
    if k in ("r2", "r3"):
        return Arm("x", rot=True, rot_up=False, seed=sd, rd_model=k)
    raise ValueError(k)


def ret_prim(env, entry: dict, spec: dict) -> dict[str, Any]:
    """Full-submode closed loop of one production return_DOWN primitive from its actual production entry state."""
    from experiments.precision.d23_production_aligned.engine23 import Engine

    set_dynamics(env, entry["traj_id"])
    eng = Engine(env, _ret_arm(spec), audit=True, stop=False)
    snap = {"capture": entry["blob"]["capture"], "blob": entry["blob"], "kw": dict(entry["kw"]), "kind": entry["kind"],
            "prev": entry["prev"], "phase": entry["phase"]}
    res = eng.continue_primitive(snap)
    rows = [r for r in eng.tape if r.inv_id >= 0]
    allrows = [r for r in eng.tape if r.probe is None]
    return {"result": res, "n_rows": len(rows), "n_all": len(allrows),
            "tag": [r.tag for r in rows], "stage": [r.stage for r in rows],
            "ang": np.asarray([r.ang for r in rows], np.float64), "brk": np.asarray([r.brk for r in rows], bool),
            "a_exec": np.asarray([r.a_exec for r in rows], np.float32).reshape(-1, 7),
            "a_prod": np.asarray([r.a_prod for r in rows], np.float32).reshape(-1, 7),
            "obj_z": np.asarray([r.pre[0] if r.pre is not None else np.nan for r in allrows], np.float64),
            "bil": np.asarray([r.bil for r in allrows], bool),
            "nmask": np.asarray([r.nmask for r in rows], np.int32),
            "fallbacks": dict(eng.fallbacks), "invs": [{"phase": iv.phase, "variant": iv.variant, "eligible": iv.eligible,
                                                         "fallback": iv.fallback_reason, "n_steps": iv.n_steps,
                                                         "side": iv.refs["side"] if iv.refs else None} for iv in eng.invs],
            "ok": bool(res.get("ok"))}


# ------------------------------------------------------------------------------------------ task driver
def task_key(t: dict) -> str:
    return f"{t['sem']}{'x' if t.get('oal') else ''}_{t['src'].replace('/', '_').replace('.pkl', '')}_{t['idx']}_{t['kind']}{t.get('seed', 0)}"


def run_task(t: dict) -> dict:
    out = LOC / (task_key(t) + ".pkl")
    if out.exists() and not t.get("force"):
        return {"key": task_key(t), "cached": True}
    if "env" not in _G:
        _init()
    t0 = time.time()
    try:
        entry = get_entry(t["src"], t["idx"])
        spec = {"kind": t["kind"], "seed": t.get("seed", 0)}
        if t["sem"] == "ret":
            r = ret_prim(_G["env"], entry, spec)
        elif t["sem"] == "prod":
            r = prod_slip(_G["env"], entry, spec)
        else:
            r = d20_slip(_G["env"], entry, dict(spec, oal=bool(t.get("oal"))), detail=True)
        r["error"] = None
    except Exception:  # noqa: BLE001
        r = {"error": traceback.format_exc()}
    r["task"] = t
    LOC.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(r, f)
    return {"key": task_key(t), "err": (r["error"] or "")[-300:] or None, "wall": time.time() - t0}


def run_all(tasks: list[dict], workers: int = 8) -> None:
    LOC.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init, maxtasksperchild=40) as pool:
        for i, r in enumerate(pool.imap_unordered(run_task, tasks)):
            print(i + 1, len(tasks), r, flush=True)


CTRLS = [{"kind": "oracle", "seed": 0}] + [{"kind": k, "seed": s} for k in ("abs", "inc") for s in (20, 21, 22)]


def entry_index() -> list[dict]:
    """All captured primitive entries (slip / return_DOWN) of the arm and extraction runs with a committed flag."""
    rows = []
    d = D23_TMP / "runs" / "entries"
    for p in sorted(d.glob("*.pkl")):
        key = p.stem
        tag = key.split("_s")[0]
        run = pickle.loads((D23_TMP / "runs" / p.name).read_bytes())
        z = pickle.loads(p.read_bytes())
        sub = np.asarray(run["sub"])
        has_slip = bool((sub == "dzIn_slip_dualloop").any())
        first_slip = int(np.argmax(sub == "dzIn_slip_dualloop")) if has_slip else None
        ids = set(np.asarray(run["inv_id"]).tolist())
        for i, e in enumerate(z["entries"]):
            if e["kind"] == "slip":
                committed = bool(has_slip and e["tape_len"] == first_slip)
            else:
                committed = bool(e["inv_id"] in ids)
            rows.append({"src": f"runs/entries/{p.name}", "idx": i, "key": key, "tag": tag, "traj_id": z["traj_id"],
                         "inv_id": e["inv_id"], "tape_len": e["tape_len"], "kind": e["kind"], "variant": e["variant"],
                         "phase": e["phase"], "committed": committed,
                         "split": "val" if "_val" in key else "train"})
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    rows = entry_index()
    tasks = []
    if mode in ("panel", "panelO", "panel2"):
        tags = ("O",) if mode == "panelO" else ("O", "A", "C", "D")
        sel = [r for r in rows if r["tag"] in tags and r["split"] == "val" and r["kind"] == "slip"
               and r["committed"]]
    if mode == "panel2":
        # entry state of the FIRST goal-driven slip attempt of every run, committed or later rolled back
        first: dict[str, dict] = {}
        for r in rows:
            if r["tag"] in ("O", "A", "C", "D") and r["split"] == "val" and r["kind"] == "slip":
                if r["key"] not in first or r["idx"] < first[r["key"]]["idx"]:
                    first[r["key"]] = r
        sel = list(first.values())
    if mode in ("panel", "panelO", "panel2"):
        for r in sel:
            for c in CTRLS:
                for sem in ("prod", "d20"):
                    tasks.append({"sem": sem, "src": r["src"], "idx": r["idx"], "kind": c["kind"], "seed": c["seed"]})
    if mode == "oal":
        # diagnostic continuation: neural runs that had a first non-bilateral event, handed to the raw Oracle afterwards
        for q in sorted(LOC.glob("d20_*.pkl")):
            r0 = pickle.loads(q.read_bytes())
            t0 = r0.get("task", {})
            if r0.get("error") or t0.get("oal") or t0.get("kind") == "oracle":
                continue
            if r0["summary"]["any_bilateral_loss"]:
                tasks.append({"sem": "d20", "oal": True, "src": t0["src"], "idx": t0["idx"], "kind": t0["kind"],
                              "seed": t0.get("seed", 0)})
    if mode == "ret":
        sel = [r for r in rows if r["tag"] == "O" and r["split"] == "val" and r["kind"] in ("fixed", "tilt")]
        specs = [{"kind": "oracle", "seed": 0}] + [{"kind": k, "seed": s} for k in ("r0", "r1", "r2", "r3") for s in (20, 21, 22)]
        for r in sel:
            for c in specs:
                tasks.append({"sem": "ret", "src": r["src"], "idx": r["idx"], "kind": c["kind"], "seed": c["seed"]})
    print(len(tasks), "tasks", flush=True)
    run_all(tasks, workers)
