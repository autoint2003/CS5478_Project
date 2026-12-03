"""D21 episode replay: open-loop along the recorded (rollback-free) tape with the production shadow attached.

Used (i) to verify the audited laws against stored clean expert actions, (ii) to log the pre-action
controller state / latched references that the stored dataset lacks, and (iii) to cache exact physical
snapshots + committed controller state at matched restart points.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from envs.simulation.capture import take_snapshot
from envs.step_legal import step_legal
from experiments.precision.d17_goal_conditioned_feedback.paths import SUBMODE_NAMES
from experiments.precision.d18_slip_dagger.dualloop_local import restore_d18_ic
from experiments.precision.d18_slip_dagger.paths import D17_EPISODES_DIR
from experiments.precision.d2_d_only_imitation_setup.record_expert import traj_stem_hash
from experiments.precision.d21_structured_orientation.shadow import (
    SUBPHASE_TO_VARIANT,
    VARIANT_SUBMODE,
    TiltController,
)

R_ACTIVE_VALID, R_AXIS, R_SIGN = 7, slice(8, 11), 11
COND_ORDER = ("entry", "mid", "late", "near_exit")


def find_segments(subphases: list[str]) -> list[dict[str, Any]]:
    segs: list[dict[str, Any]] = []
    t = 0
    n = len(subphases)
    while t < n:
        s = subphases[t]
        e = t
        while e + 1 < n and subphases[e + 1] == s:
            e += 1
        if s in SUBPHASE_TO_VARIANT:
            v = SUBPHASE_TO_VARIANT[s]
            segs.append({"subphase": s, "variant": v, "submode": VARIANT_SUBMODE[v], "start": t, "end": e,
                         "len": e - t + 1})
        t = e + 1
    return segs


def restart_steps(seg: dict[str, Any]) -> dict[str, int]:
    s, e, L = seg["start"], seg["end"], seg["len"]
    return {
        "entry": s,
        "mid": s + L // 2,
        "late": max(s + 20, e - 200),
        "near_exit": max(s + 10, e - 50),
    }


def load_episode_arrays(traj_id: str) -> dict[str, np.ndarray]:
    z = np.load(D17_EPISODES_DIR / "npz" / f"{traj_id_stem(traj_id)}.npz", allow_pickle=True)
    return {k: z[k] for k in ("raw_actions", "raw_ref", "raw_phys", "subphases", "alpha_up_deg")}


def traj_id_stem(traj_id: str) -> str:
    return traj_stem_hash(traj_id)


def replay_episode(env, defaults, traj_id: str, path_map: dict[str, str], *, collect: bool = True,
                   snap: bool = False, seg_filter: set[str] | None = None) -> dict[str, Any]:
    blob = pickle.loads(Path(path_map[traj_id]).read_bytes())
    ref = blob["ref"]
    ov = restore_d18_ic(env, blob["capture"], traj_id, defaults)
    arr = load_episode_arrays(traj_id)
    acts = np.asarray(arr["raw_actions"], np.float64)
    rref = np.asarray(arr["raw_ref"], np.float64)
    subphases = [str(s) for s in arr["subphases"]]
    segs = [s for s in find_segments(subphases) if (seg_filter is None or s["submode"] in seg_filter)]
    t_last = max(s["end"] for s in segs)
    seg_by_start = {s["start"]: s for s in segs}
    ctrl: TiltController | None = None
    cur_seg: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    snaps: list[dict[str, Any]] = []
    seg_stats: list[dict[str, Any]] = []
    rs_by_step: dict[int, tuple[dict, str]] = {}
    for sg in segs:
        for cond, ts in restart_steps(sg).items():
            rs_by_step.setdefault(ts, (sg, cond))
    max_err_ep = 0.0
    for t in range(t_last + 1):
        if t in seg_by_start:
            cur_seg = seg_by_start[t]
            if cur_seg["variant"] in ("to_UP_adaptive", "return_adaptive"):
                kw = {}
            else:
                assert rref[t, R_ACTIVE_VALID] > 0.5, (traj_id, cur_seg["subphase"], "no active axis")
                kw = dict(axis_w=rref[t, R_AXIS], sign=float(rref[t, R_SIGN]))
            mujoco.mj_forward(env.sim.model, env.sim.data)  # production primitives begin with restore_capture()
            ctrl = TiltController(env.sim, cur_seg["variant"], ref, **kw)
            cur_seg["max_err"] = 0.0
            cur_seg["n_err_gt_1e4"] = 0
        in_seg = cur_seg is not None and cur_seg["start"] <= t <= cur_seg["end"]
        if in_seg and snap and t in rs_by_step and rs_by_step[t][0] is cur_seg:
            snaps.append({"t": t, "seg": dict(cur_seg), "cond": rs_by_step[t][1], "ctrl": ctrl.clone(),
                          "sim_snap": take_snapshot(env), "traj_id": traj_id, "ov": ov, "ref": ref})
        if in_seg:
            a = ctrl.next_action(env.sim, rot_fn=None, want_expert=True)
            if a is None:
                err = 1e9
            else:
                err = float(np.max(np.abs(np.asarray(a, np.float64) - acts[t])))
                errc = np.abs(np.asarray(a, np.float64) - acts[t])
            cur_seg["max_err"] = max(cur_seg["max_err"], err)
            cur_seg["n_err_gt_1e4"] += int(err > 1e-4)
            max_err_ep = max(max_err_ep, err)
            if collect and a is not None:
                f = ctrl.last["feats"]
                rows.append({
                    "t": t, "t_rel": t - cur_seg["start"], "seg_len": cur_seg["len"], "variant": cur_seg["variant"],
                    "submode": cur_seg["submode"], "phys": f["phys"], "state": f["state"], "refs": f["refs"],
                    "y": acts[t, 3:6].astype(np.float32), "a_all": acts[t].astype(np.float32),
                    "a_shadow": np.asarray(a, np.float32), "stage": ctrl.last["stage"],
                    "ang_err": ctrl.last["ang_err"], "alpha": float(arr["alpha_up_deg"][t]),
                })
        step_legal(env.sim, acts[t])
        if in_seg:
            ctrl.commit(acts[t])
        if in_seg and t == cur_seg["end"]:
            nxt = ctrl.next_action(env.sim, rot_fn=None, want_expert=True)
            cur_seg["ends_cleanly"] = bool(nxt is None and ctrl.fail is None)
            cur_seg["n_actions"] = ctrl.n_actions
            cur_seg["stop_reason"] = ctrl.stop_reason
            cur_seg["outcome"] = ctrl.outcome(env.sim)
            seg_stats.append({k: v for k, v in cur_seg.items()})
    return {"traj_id": traj_id, "rows": rows, "segs": seg_stats, "snaps": snaps, "max_err": max_err_ep, "ref": ref,
            "ov": ov}
