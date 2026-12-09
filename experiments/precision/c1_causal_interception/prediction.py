"""Part C — Causal short-horizon object predictors P0 / P1 / P2."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.future_trajectory import grasp_point, grasp_point_vel
from experiments.precision.c1_causal_interception.paths import G, PRED_HORIZONS_S


def _rotvec(w: np.ndarray, dt: float) -> np.ndarray:
    """Rodrigues rotation of identity by ω·dt; return R (3×3)."""
    ang = float(np.linalg.norm(w) * dt)
    if ang < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / max(float(np.linalg.norm(w)), 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def predict_state(p0, v0, w0, u0, dt: float, model: str) -> dict[str, np.ndarray]:
    """Causal prediction from current free-body kinematics only."""
    p0 = np.asarray(p0, float)
    v0 = np.asarray(v0, float)
    w0 = np.asarray(w0, float)
    u0 = np.asarray(u0, float)
    u0 = u0 / max(float(np.linalg.norm(u0)), 1e-12)
    g = np.array([0.0, 0.0, -G], float)
    if model == "P0":
        p = p0 + v0 * dt
        v = v0.copy()
        u = u0.copy()
        w = w0.copy()
    elif model == "P1":
        p = p0 + v0 * dt + 0.5 * g * dt * dt
        v = v0 + g * dt
        u = u0.copy()
        w = w0.copy()
    elif model == "P2":
        p = p0 + v0 * dt + 0.5 * g * dt * dt
        v = v0 + g * dt
        R = _rotvec(w0, dt)
        u = R @ u0
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        w = w0.copy()
    else:
        raise ValueError(model)
    return {"p_obj": p, "v_obj": v, "w_obj": w, "u_obj": u}


def predict_grasp(p0, v0, w0, u0, s: float, dt: float, model: str) -> dict[str, np.ndarray]:
    st = predict_state(p0, v0, w0, u0, dt, model)
    return {
        **st,
        "p_grasp": grasp_point(st["p_obj"], st["u_obj"], s),
        "v_grasp": grasp_point_vel(st["v_obj"], st["w_obj"], st["u_obj"], s),
    }


def _ang_err_deg(u_hat: np.ndarray, u_true: np.ndarray) -> float:
    a = np.asarray(u_hat, float)
    b = np.asarray(u_true, float)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    c = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))  # axis sign-invariant
    return float(np.degrees(np.arccos(c)))


def evaluate_on_future_rows(
    rows: list[dict],
    *,
    horizons: tuple[float, ...] = PRED_HORIZONS_S,
    s_axial: float = 0.0,
    free_flight_only: bool = True,
    contact_free_t: float | None = None,
) -> dict[str, Any]:
    """Score P0/P1/P2 against a diagnostic future tape (not an action target).

    Free-flight subset: t_rel ≥ contact_free_t and no finger contacts on target row.
    Contact-interacting: remaining rows (robot may still touch under hold).
    """
    if not rows:
        return {"n": 0}
    models = ("P0", "P1", "P2")
    buckets = {"free_flight": {}, "contact_interacting": {}}
    for b in buckets:
        for m in models:
            buckets[b][m] = {h: {"pos": [], "vel": [], "ori_deg": [], "grasp": []} for h in horizons}

    # index by nearest t_rel
    t_arr = np.array([float(r["t_rel"]) for r in rows], float)

    def nearest(t_query: float) -> dict | None:
        if len(rows) == 0:
            return None
        j = int(np.argmin(np.abs(t_arr - t_query)))
        if abs(t_arr[j] - t_query) > 0.003:
            return None
        return rows[j]

    for i, r0 in enumerate(rows):
        t0 = float(r0["t_rel"])
        finger0 = int(r0.get("nL", 0)) + int(r0.get("nR", 0)) > 0
        for h in horizons:
            rt = nearest(t0 + h)
            if rt is None:
                continue
            finger_t = int(rt.get("nL", 0)) + int(rt.get("nR", 0)) > 0
            is_ff = (contact_free_t is None or t0 + 1e-12 >= float(contact_free_t)) and (not finger0) and (not finger_t)
            bucket = "free_flight" if is_ff else "contact_interacting"
            if free_flight_only and bucket != "free_flight":
                # still fill contact_interacting for separate report
                pass
            for m in models:
                pred = predict_grasp(
                    r0["p_obj"], r0["v_obj"], r0["w_obj"], r0["u_obj"], s_axial, h, m
                )
                pos_e = float(np.linalg.norm(pred["p_obj"] - np.asarray(rt["p_obj"], float)))
                vel_e = float(np.linalg.norm(pred["v_obj"] - np.asarray(rt["v_obj"], float)))
                ori_e = _ang_err_deg(pred["u_obj"], rt["u_obj"])
                gp_true = grasp_point(rt["p_obj"], rt["u_obj"], s_axial)
                gp_e = float(np.linalg.norm(pred["p_grasp"] - gp_true))
                buckets[bucket][m][h]["pos"].append(pos_e)
                buckets[bucket][m][h]["vel"].append(vel_e)
                buckets[bucket][m][h]["ori_deg"].append(ori_e)
                buckets[bucket][m][h]["grasp"].append(gp_e)

    def pack(bucket: str) -> dict:
        out = {}
        for m in models:
            out[m] = {}
            for h in horizons:
                cell = buckets[bucket][m][h]
                out[m][f"{int(round(h * 1000))}ms"] = {
                    "n": len(cell["pos"]),
                    "pos_m_mean": float(np.mean(cell["pos"])) if cell["pos"] else None,
                    "vel_mps_mean": float(np.mean(cell["vel"])) if cell["vel"] else None,
                    "ori_deg_mean": float(np.mean(cell["ori_deg"])) if cell["ori_deg"] else None,
                    "grasp_m_mean": float(np.mean(cell["grasp"])) if cell["grasp"] else None,
                }
        return out

    return {
        "free_flight": pack("free_flight"),
        "contact_interacting": pack("contact_interacting"),
        "note": (
            "Future tape is diagnostic only. Contact-interacting rows are not "
            "action-independent targets for online interception."
        ),
    }
