"""D24 Part D helpers: slip-entry contact physics and terminal adaptive-to_UP state of a run (diagnostics only)."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np

from experiments.precision.d23_production_aligned import desc as D
from experiments.precision.d23_production_aligned.engine23 import PIDX
from experiments.precision.d24_adaptive_to_up.analysis24 import RUNS

_ENV: dict[str, Any] = {}


def slip_entry_contacts(key: str) -> dict[str, Any] | None:
    """Exact object-finger contact state (forces, signed contact distances, gap) at the *first* slip primitive entry."""
    from experiments.precision.d23_production_aligned import local23 as L
    from envs.simulation.capture import restore_capture

    f = RUNS / "entries" / f"{key}.pkl"
    if not f.exists():
        return None
    if "env" not in L._G:
        L._init()
    d = pickle.loads(f.read_bytes())
    ents = [e for e in d["entries"] if e["kind"] == "slip"]
    if not ents:
        return None
    e = ents[0]
    env = L._G["env"]
    L.set_dynamics(env, d["traj_id"])
    restore_capture(env, e["blob"]["capture"])
    snap = L.contact_snapshot(env.sim)
    out = {}
    for sd in ("L", "R"):
        cs = [c for c in snap["con"] if c[0] == sd]
        out[sd] = {"n": len(cs), "fn": float(sum(c[3] for c in cs)),
                   "dist_min_mm": float(min((c[4] for c in cs), default=np.nan)) * 1e3,
                   "dist_max_mm": float(max((c[4] for c in cs), default=np.nan)) * 1e3, "gap_mm": float(snap["gap" + sd]) * 1e3}
    return out


def terminal_up_state(r: dict) -> dict[str, Any] | None:
    """State at the end of the last committed adaptive to_UP attempt and at the first slip entry (physical observations)."""
    invs = [iv for iv in r["invs"] if iv["variant"] == "to_UP_adaptive" and iv["in_tape"]]
    if not invs or r.get("x") is None:
        return None
    iv = invs[-1]
    ids = np.asarray(r["inv_id"])
    m = np.where(ids == iv["id"])[0]
    xs = np.asarray(r["x"])[m]
    ok = np.isfinite(xs[:, 0])
    if not ok.any():
        return None
    xl = xs[ok][-1]
    xr = xs[ok]
    # last row of the rotation stage (st_rot = 1): terminal angular velocity / angle error before the settle loop
    rot_rows = xr[xr[:, 23] > 0.5]
    xt = rot_rows[-1] if len(rot_rows) else xl
    pre = iv.get("exit_pre")
    out = {"n_rot_rows": int(len(rot_rows)), "ang_err_deg_at_rot_exit": float(xt[21]),
           "hand_ang_vel_norm_at_rot_exit": float(np.linalg.norm(xt[15:18])), "v_rel_at_rot_exit_mm_s": float(xt[18] * 1e3),
           "hand_ang_vel_norm_final_row": float(np.linalg.norm(xl[15:18])), "ang_err_deg_final_row": float(xl[21]),
           "rate_mem_final": float(xl[27])}
    if pre is not None:
        pre = np.asarray(pre)
        out.update({"obj_u_exit": [float(pre[PIDX[n]]) for n in ("uo_x", "uo_y", "uo_z")],
                    "w_rel_exit_norm": float(np.linalg.norm([pre[PIDX[n]] for n in ("w_rel_x", "w_rel_y", "w_rel_z")])),
                    "fn_L_exit": float(pre[PIDX["fn_L"]]), "fn_R_exit": float(pre[PIDX["fn_R"]])})
    return out


def slip_entry_state(r: dict) -> dict[str, float] | None:
    seg = D.first_slip_attempt(r)
    if "pre" not in seg or not len(seg["pre"]):
        return None
    v = seg["pre"][0]
    names = ["obj_z", "hand_z", "fn_L", "fn_R", "e_x_mm", "e_y_mm", "e_z_mm", "v_rel_x_mm_s", "v_rel_y_mm_s", "w_rel_x", "w_rel_y", "w_rel_z",
             "uo_x", "uo_y", "uo_z", "u_x", "u_y", "u_z"]
    return {n: float(v[PIDX[n]]) for n in names if n in PIDX}
