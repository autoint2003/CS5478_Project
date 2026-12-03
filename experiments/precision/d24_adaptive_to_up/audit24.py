"""D24 Part A: exact control-law audit of production adaptive to_UP (run_tilt_phase) and verification of the decomposition.

Production law (open_axis.run_tilt_phase, per 20 ms step, target t = UP = [0, 0, 1]):

    c = u . t,  ang = arccos(c)                                  u = hand open axis in the world frame
    ang < 1e-4                      -> omega_w = 0
    axis = u x t,  n = |axis|;  antiparallel = (c <= -0.92) or (n < 0.08)
    antiparallel: axis <- hand_x - (hand_x . u) u (normalised), sign flipped if (axis x u) . (t - (t.u)u) < 0
    regular     : axis <- axis / n
    omega_w = P_u( axis * W_MAX * rate )                         P_u removes the component along u (roll projection)
    a[3:6]  = clip( R_des^T omega_w / W_MAX , -1, 1)             R_des = latched commanded orientation (fsm.r_des)
    rate memory (updated AFTER the command of the step is formed):
              vrel > 0.008 : rate <- max(0.06, 0.9 rate);  vrel < 0.003 : rate <- min(0.14, 1.01 rate)
    exit      : after the step, ang(pre-action) <= 7 deg -> 8 settle steps with zero rotation command

so a[3:6] = R_des^T d(u, hand_x) * rate, an exactly analytic function of the 39-D shadow features
(u, hand_x, R_des, rate_mem, stage): a unit direction times a scalar magnitude (= rate_mem), no gain or damping term.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d24_adaptive_to_up.paths import D24_TMP

RUNS = D24_TMP / "runs"
UP = np.array([0.0, 0.0, 1.0])
I_U, I_HX, I_RD, I_VREL, I_ANG, I_ST, I_RATE = slice(0, 3), slice(3, 6), slice(6, 15), 18, 21, slice(22, 25), 27
RATE_CAP, RATE_FLOOR = 0.14, 0.06   # min(0.18, 0.14) for to_UP_adaptive, production floor


def analytic_rot(x: np.ndarray) -> tuple[np.ndarray, str]:
    """Reconstruct a[3:6] (normalised, body frame) and the production branch from one 39-D feature vector."""
    x = np.asarray(x, np.float64)
    if x[23] < 0.5:                                    # st_rot = 0 -> settle (adaptive has no pre-lift): zero command
        return np.zeros(3), "settle"
    u = x[I_U]
    hx = x[I_HX]
    Rd = x[I_RD].reshape(3, 3)
    rate = float(x[I_RATE])
    c = float(np.clip(np.dot(u, UP), -1.0, 1.0))
    ang = float(np.arccos(c))
    if ang < 1e-4:
        return np.zeros(3), "zero_angle"
    axis = np.cross(u, UP)
    n = float(np.linalg.norm(axis))
    if c <= -0.92 or n < 0.08:
        axis = hx - float(np.dot(hx, u)) * u
        n = float(np.linalg.norm(axis))
        if n < 1e-8:
            return np.zeros(3), "anti_degenerate"
        axis = axis / n
        tt = UP - float(np.dot(UP, u)) * u
        tn = float(np.linalg.norm(tt))
        if tn > 1e-8:
            tt = tt / tn
            if float(np.dot(np.cross(axis, u), tt)) < 0.0:
                axis = -axis
        branch = "anti"
    else:
        axis = axis / n
        branch = "cross"
    ow = axis * rate
    ow = ow - float(np.dot(ow, u / np.linalg.norm(u))) * (u / np.linalg.norm(u))
    return np.clip(Rd.T @ ow, -1.0, 1.0), branch


def rate_update(rate: float, vrel: float) -> float:
    if vrel > 0.008:
        return max(RATE_FLOOR, rate * 0.9)
    if vrel < 0.003:
        return min(RATE_CAP, rate * 1.01)
    return rate


def load_run(p: Path) -> dict | None:
    r = pickle.loads(p.read_bytes())
    return None if r.get("error") else r


def segments(r: dict) -> list[dict]:
    """Adaptive to_UP invocations of one run: committed tape rows and rolled-back (ghost) blocks, separately."""
    invs = {iv["id"]: iv for iv in r["invs"]}
    out = []
    blocks = [("committed", r)] + [("rolled_back", g) for g in r["ghost"]]
    for kind, b in blocks:
        ids = np.asarray(b["inv_id"])
        for i in sorted({int(v) for v in ids if v >= 0}):
            iv = invs.get(i)
            if iv is None or iv["variant"] != "to_UP_adaptive":
                continue
            m = ids == i
            if not m.any():
                continue
            xs = np.asarray(b["x"])[m]
            if np.isnan(xs).all():
                continue
            out.append({"run": r["task"]["tag"], "traj": r["traj_id"], "donor": r["donor"], "split": r["split"], "inv_id": i,
                        "kind": kind, "ok": bool((iv["result"] or {}).get("ok")), "x": xs.astype(np.float64),
                        "y": np.asarray(b["a_prod"])[m][:, 3:6].astype(np.float64), "a_exec": np.asarray(b["a_exec"])[m][:, 3:6].astype(np.float64),
                        "stage": [s for s, k in zip(b["stage"], m) if k], "ang": np.asarray(b["ang"])[m],
                        "tag": [s for s, k in zip(b["tag"], m) if k]})
    return out


def verify(segs: list[dict]) -> dict[str, Any]:
    """Decomposition vs raw production actions (and the rate-memory / stage-exit laws) per branch and attempt kind."""
    err: dict[str, list] = defaultdict(list)
    rate_err, ang_err, exit_ok, settle_len = [], [], [], []
    for s in segs:
        pred = np.zeros_like(s["y"])
        br = []
        for k in range(len(pred)):
            pred[k], b = analytic_rot(s["x"][k])
            br.append(b)
        e = pred - s["y"]
        key_kind = f'{s["kind"]}{"_ok" if s["ok"] else "_failed"}'
        for k in range(len(e)):
            err[f"branch={br[k]}"].append(e[k])
            err[f"attempt={key_kind}"].append(e[k])
            err["all"].append(e[k])
        # rate-memory law on consecutive rotation rows
        st = np.asarray(s["stage"])
        for k in range(len(st) - 1):
            if st[k] == "rot" and st[k + 1] == "rot":
                rate_err.append(abs(rate_update(float(s["x"][k, I_RATE]), float(s["x"][k, I_VREL])) - float(s["x"][k + 1, I_RATE])))
        # angle feature = arccos(u.t)
        ang_err.append(np.abs(np.degrees(np.arccos(np.clip(s["x"][:, 2], -1, 1))) - s["x"][:, I_ANG]).max())
        # stage-exit law
        rot = np.where(st == "rot")[0]
        if len(rot):
            last = rot[-1]
            exit_ok.append(bool(s["x"][last, I_ANG] <= 7.0 and (len(rot) == 1 or (s["x"][rot[:-1], I_ANG] > 7.0).all()))
                           if s["ok"] else None)
        settle_len.append(int((st == "settle").sum()))
    out = {}
    for k, v in sorted(err.items()):
        a = np.asarray(v)
        out[k] = {"n_rows": int(len(a)), "max_abs_err": float(np.abs(a).max()), "rms_err": float(np.sqrt(np.mean(a ** 2))),
                  "rms_zero_command_baseline": None}
    allp = np.concatenate([s["y"] for s in segs])
    out["all"]["rms_zero_command_baseline"] = float(np.sqrt(np.mean(allp ** 2)))
    out["all"]["rms_expert_action"] = float(np.sqrt(np.mean(allp ** 2)))
    out["rate_memory_law"] = {"n_transitions": len(rate_err), "max_abs_err": float(max(rate_err)) if rate_err else None}
    out["angle_feature_vs_arccos_uz_deg_max"] = float(max(ang_err))
    ex = [v for v in exit_ok if v is not None]
    out["stage_exit_law"] = {"n_ok_attempts_checked": len(ex), "exit_row_is_first_ang_le_7": int(sum(ex)),
                             "settle_rows_per_attempt_values": sorted(set(settle_len))}
    return out


def dependencies() -> dict[str, Any]:
    return {
        "law": "a[3:6] = clip(R_des^T P_u(d(u, hand_x)) * rate_mem); d = cross(u,UP)/|cross| (regular) or hand_x projected off u with a "
               "sign test (antiparallel branch: c<=-0.92 or |u x UP|<0.08); settle: a[3:6] = 0",
        "rotation_target": "constant UP = [0,0,1]; error representation = angle arccos(u.UP) and the cross-product axis (no error vector)",
        "signed_magnitude": "rate_mem >= 0 (no sign: the sign is inside the direction)",
        "adaptive_gain": "none; rate_mem is a hysteresis memory: x0.9 (floor 0.06) when v_rel > 8 mm/s, x1.01 (cap 0.14) when v_rel < 3 mm/s",
        "angular_velocity_feedback": "none in the command; hand angular velocity w is NOT used (only v_rel_norm enters, through rate_mem)",
        "damping_braking": "none for adaptive; settle stage commands zero rotation for 8 steps",
        "saturation_normalisation": "division by W_MAX and clip to [-1, 1]; the roll component along u is projected out",
        "stage_branches": ["rot: antiparallel branch / regular cross branch", "settle (8 steps, zero rotation)", "exit when ang <= 7 deg"],
        "latched_references": "none used by the law (axis0/sign/ang0 are zero for adaptive variants)",
        "persistent_state": ["R_des (fsm.r_des, latched commanded orientation)", "rate_mem", "stage and time in stage"],
        "category_1_physical_observation": ["u (hand open axis, world)", "hand_x (world)", "v_rel_norm", "hand angular velocity w (cvel, unused by law)", "Fn_z_L/R (unused by law)"],
        "category_2_causal_geometric": ["c = u.UP, ang = arccos(c), cross(u,UP), antiparallel test", "R_des^T mapping to the body-frame command"],
        "category_3_persistent_controller_state": ["R_des", "rate_mem", "stage", "t_stage"],
        "category_4_current_action_intermediates_excluded": ["axis, omega_w, rate update of the current step, the expert a[3:6] itself"],
        "learnable_content": "none beyond the exact analytic map: with R_des, rate_mem and u observed the command is deterministic; a network can only approximate it",
    }
