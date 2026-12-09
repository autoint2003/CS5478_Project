"""Part D — Compact online interception planner (no hindsight multi-rollout search)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import CatchParams
from data_generation.oracles.plan_c.future_trajectory import (
    PINCH_Z,
    grasp_point,
    grasp_point_vel,
    sample_kin,
)
from experiments.precision.c1_causal_interception.paths import (
    AXIAL_SAMPLES,
    CANDIDATE_TIMES_S,
    CLOSURE_LATENCY_S,
    G,
    HAND_A_PROXY,
    HAND_V_MAX,
)
from experiments.precision.c1_causal_interception.prediction import predict_grasp

Source = Literal["privileged_tape", "causal_P2"]


def _pinch_world(k: dict) -> np.ndarray:
    return np.asarray(k["p_hand"], float) + np.asarray(k["R_hand"], float) @ np.array(
        [0.0, 0.0, PINCH_Z], float
    )


def _time_to_ground_ballistic(p_z: float, v_z: float, ground_z: float = 0.04) -> float | None:
    """Solve ½(−g)t² + v_z t + (p_z−ground) = 0 for smallest positive t."""
    a = -0.5 * G
    b = float(v_z)
    c = float(p_z) - float(ground_z)
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (-1.0, 1.0)]
    pos = [float(t) for t in roots if t > 1e-4]
    return min(pos) if pos else None


def _reachability(p_hand: np.ndarray, v_hand: np.ndarray, p_tgt: np.ndarray, t_c: float) -> dict[str, float]:
    err = np.asarray(p_tgt, float) - np.asarray(p_hand, float)
    dist = float(np.linalg.norm(err))
    # required average velocity; clip vs legal max
    v_req = dist / max(t_c, 1e-3)
    # displacement under constant max accel from current velocity toward target
    # diagnostic: max displacement ≈ |v|t + ½ a t² with a capped
    v0 = float(np.linalg.norm(v_hand))
    d_max = v0 * t_c + 0.5 * HAND_A_PROXY * t_c * t_c
    d_max = min(d_max, HAND_V_MAX * t_c + 0.5 * HAND_A_PROXY * t_c * t_c)
    return {
        "dist_m": dist,
        "v_req": v_req,
        "d_max": float(d_max),
        "reachable": float(dist <= d_max + 0.01 and v_req <= HAND_V_MAX * 1.05),
    }


def score_candidate(
    *,
    t_c: float,
    p_grasp: np.ndarray,
    v_grasp: np.ndarray,
    u: np.ndarray,
    k0: dict,
    t_ground: float | None,
    closure_latency_s: float = CLOSURE_LATENCY_S,
) -> dict[str, Any]:
    pinch = _pinch_world(k0)
    reach = _reachability(pinch, k0["v_hand"], p_grasp, t_c)
    v_hand_at = np.asarray(k0["v_hand"], float)  # conservative: no accel credit for match
    # Ideal hand velocity ≈ v_grasp; relative at contact if hand matches
    v_rel_if_matched = 0.0
    # If hand cannot match, residual ≈ |v_grasp - saturate(v_req_dir)|
    err = p_grasp - pinch
    if float(np.linalg.norm(err)) > 1e-8:
        dir_e = err / float(np.linalg.norm(err))
    else:
        dir_e = np.zeros(3)
    v_cmd = HAND_V_MAX * dir_e * min(1.0, reach["v_req"] / max(HAND_V_MAX, 1e-6)) + np.asarray(v_grasp, float)
    # Soft velocity match residual estimate
    v_rel_est = float(np.linalg.norm(np.asarray(v_grasp, float) - v_cmd * 0.0 - np.asarray(v_grasp, float) * 0.0))
    # Better: assume approach blends to match by t_c if reachable
    if reach["reachable"]:
        v_rel_est = 0.15 * float(np.linalg.norm(v_grasp))  # residual uncertainty
    else:
        v_rel_est = float(np.linalg.norm(v_grasp - v_hand_at)) + reach["dist_m"] / max(t_c, 1e-3)

    # Orientation feasibility: hand −z vs ±u
    z_h = np.asarray(k0["R_hand"], float)[:, 2]
    u_n = np.asarray(u, float)
    u_n = u_n / max(float(np.linalg.norm(u_n)), 1e-12)
    align = max(abs(float(np.dot(z_h, u_n))), abs(float(np.dot(z_h, -u_n))))
    ori_ok = align > 0.35 or t_c >= 0.10

    margin_ground = None if t_ground is None else float(t_ground) - float(t_c) - float(closure_latency_s)
    ground_ok = margin_ground is None or margin_ground > 0.04
    time_ok = t_c >= closure_latency_s + 0.02

    # Composite score (higher better): prefer mid times, reachable, low v_rel, good align, ground margin
    score = 0.0
    score += 2.0 * float(reach["reachable"])
    score += 1.0 * float(ground_ok) * float(time_ok)
    score += 0.5 * float(ori_ok)
    score += -0.8 * min(v_rel_est, 2.0)
    score += -1.5 * max(0.0, reach["dist_m"] - reach["d_max"])
    score += -0.5 * abs(t_c - 0.12)
    if margin_ground is not None:
        score += 0.3 * np.clip(margin_ground, -0.2, 0.3)

    return {
        "score": float(score),
        "reachable": bool(reach["reachable"]),
        "reach": reach,
        "v_rel_est": float(v_rel_est),
        "align": float(align),
        "ori_ok": bool(ori_ok),
        "margin_ground_s": margin_ground,
        "ground_ok": bool(ground_ok),
        "time_ok": bool(time_ok),
        "feasible": bool(reach["reachable"] and ground_ok and time_ok),
    }


def candidates_from_privileged_tape(
    future: dict,
    k0: dict,
    *,
    times: tuple[float, ...] = CANDIDATE_TIMES_S,
    axials: tuple[float, ...] = AXIAL_SAMPLES,
    closure_latency_s: float = CLOSURE_LATENCY_S,
) -> list[dict]:
    rows = future.get("rows") or []
    if not rows:
        return []
    t_arr = np.array([float(r["t_rel"]) for r in rows], float)
    t_ground = future.get("t_ground_drop")
    out = []
    for t_c in times:
        j = int(np.argmin(np.abs(t_arr - t_c)))
        if abs(t_arr[j] - t_c) > 0.015:
            continue
        r = rows[j]
        if float(r["obj_z"]) < 0.05:
            continue
        for s in axials:
            p = grasp_point(r["p_obj"], r["u_obj"], float(s))
            v = grasp_point_vel(r["v_obj"], r["w_obj"], r["u_obj"], float(s))
            sc = score_candidate(
                t_c=float(t_c),
                p_grasp=p,
                v_grasp=v,
                u=r["u_obj"],
                k0=k0,
                t_ground=None if t_ground is None else float(t_ground),
                closure_latency_s=closure_latency_s,
            )
            out.append({
                "t_c": float(t_c),
                "s": float(s),
                "p_grasp": p.copy(),
                "v_grasp": v.copy(),
                "u": np.asarray(r["u_obj"], float).copy(),
                "obj_z": float(r["obj_z"]),
                "source": "privileged_tape",
                **sc,
            })
    return out


def candidates_from_causal(
    k0: dict,
    *,
    times: tuple[float, ...] = CANDIDATE_TIMES_S,
    axials: tuple[float, ...] = AXIAL_SAMPLES,
    closure_latency_s: float = CLOSURE_LATENCY_S,
    model: str = "P2",
) -> list[dict]:
    t_ground = _time_to_ground_ballistic(float(k0["p_obj"][2]), float(k0["v_obj"][2]))
    out = []
    for t_c in times:
        for s in axials:
            pred = predict_grasp(k0["p_obj"], k0["v_obj"], k0["w_obj"], k0["u_obj"], float(s), float(t_c), model)
            if float(pred["p_obj"][2]) < 0.05:
                continue
            sc = score_candidate(
                t_c=float(t_c),
                p_grasp=pred["p_grasp"],
                v_grasp=pred["v_grasp"],
                u=pred["u_obj"],
                k0=k0,
                t_ground=t_ground,
                closure_latency_s=closure_latency_s,
            )
            out.append({
                "t_c": float(t_c),
                "s": float(s),
                "p_grasp": pred["p_grasp"].copy(),
                "v_grasp": pred["v_grasp"].copy(),
                "u": pred["u_obj"].copy(),
                "obj_z": float(pred["p_obj"][2]),
                "source": f"causal_{model}",
                **sc,
            })
    return out


def select_best(cands: list[dict]) -> dict | None:
    if not cands:
        return None
    feasible = [c for c in cands if c.get("feasible")]
    pool = feasible if feasible else cands
    return max(pool, key=lambda c: float(c["score"]))


def plan_interception(
    sim,
    *,
    source: Source,
    future: dict | None = None,
    closure_latency_s: float = CLOSURE_LATENCY_S,
) -> dict[str, Any]:
    """Deterministic single-shot plan. No counterfactual rollouts."""
    t_wall0 = time.perf_counter()
    k0 = sample_kin(sim)
    if source == "privileged_tape":
        assert future is not None
        cands = candidates_from_privileged_tape(future, k0, closure_latency_s=closure_latency_s)
    else:
        cands = candidates_from_causal(k0, closure_latency_s=closure_latency_s, model="P2")
    best = select_best(cands)
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    params = None
    if best is not None:
        # Fixed template (not hindsight-tuned). open_steps covers measured ~20–60 ms open.
        t_c = float(best["t_c"])
        params = CatchParams(
            open_steps=4,
            match=1.05,
            approach_gain=6.0,
            brake=0.55,
            close_vrel_max=0.80,
            close_lat_max=0.028,
            close_axial_max=0.050,
            force_close_after_s=max(0.14, t_c + 0.02),
            wrist_gain=7.0,
            t_c=t_c,
            s_axial=float(best["s"]),
        )
    return {
        "best": best,
        "n_candidates": len(cands),
        "n_feasible": int(sum(1 for c in cands if c.get("feasible"))),
        "params": params,
        "cand": best,
        "plan_wall_ms": float(wall_ms),
        "source": source,
    }
