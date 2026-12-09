"""Part B — Continuous CatchParams parameterization (supported Oracle knobs only)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc

from data_generation.oracles.plan_c.dynamic_catch import CatchParams
from experiments.precision.c1_causal_interception.planner import plan_interception, score_candidate
from experiments.precision.c1_causal_interception.prediction import predict_grasp
from data_generation.oracles.plan_c.future_trajectory import sample_kin

# Continuous free parameters actually used by dynamic_catch_sequence / CatchParams.
# Units documented; ranges cover Oracle catch_param_grid without inventing new knobs.
PARAM_SPEC: dict[str, dict[str, Any]] = {
    "t_c": {"lo": 0.06, "hi": 0.24, "unit": "s", "meaning": "planned intercept time from catch start"},
    "s_axial": {"lo": -0.028, "hi": 0.028, "unit": "m", "meaning": "grasp point offset along cylinder axis"},
    "match": {"lo": 0.70, "hi": 1.20, "unit": "1", "meaning": "grasp-point velocity match gain"},
    "approach_gain": {"lo": 2.5, "hi": 9.0, "unit": "1/s-ish via e/remain", "meaning": "position approach gain"},
    "force_close_after_s": {"lo": 0.14, "hi": 0.40, "unit": "s", "meaning": "fallback close time"},
    "wrist_gain": {"lo": 4.0, "hi": 10.0, "unit": "1/s", "meaning": "wrist alignment gain"},
    "open_steps": {"lo": 2.0, "hi": 10.0, "unit": "policy steps@50Hz", "meaning": "initial open duration (int)"},
    "close_vrel_max": {"lo": 0.35, "hi": 0.80, "unit": "m/s", "meaning": "close gate relative-speed limit"},
    "brake": {"lo": 0.30, "hi": 0.75, "unit": "1", "meaning": "post-bilateral brake blend"},
}

PARAM_KEYS = tuple(PARAM_SPEC.keys())
DIM = len(PARAM_KEYS)


def vector_from_params(p: CatchParams) -> np.ndarray:
    return np.array([float(getattr(p, k)) for k in PARAM_KEYS], dtype=np.float32)


def params_from_vector(x: np.ndarray) -> CatchParams:
    d = {}
    for i, k in enumerate(PARAM_KEYS):
        v = float(x[i])
        lo, hi = PARAM_SPEC[k]["lo"], PARAM_SPEC[k]["hi"]
        v = float(np.clip(v, lo, hi))
        if k == "open_steps":
            d[k] = int(round(v))
        else:
            d[k] = v
    return CatchParams(**d)


def normalize01(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    for i, k in enumerate(PARAM_KEYS):
        lo, hi = PARAM_SPEC[k]["lo"], PARAM_SPEC[k]["hi"]
        out[i] = (float(x[i]) - lo) / max(hi - lo, 1e-9)
    return out


def denormalize01(u: np.ndarray) -> np.ndarray:
    out = np.zeros(DIM, dtype=np.float64)
    for i, k in enumerate(PARAM_KEYS):
        lo, hi = PARAM_SPEC[k]["lo"], PARAM_SPEC[k]["hi"]
        out[i] = lo + float(u[i]) * (hi - lo)
    return out


def original_p_candidate(sim) -> tuple[CatchParams, dict, dict]:
    """Causal P planner candidate (always included). Returns params, plan_meta, features."""
    plan = plan_interception(sim, source="causal_P2", future=None)
    if plan.get("params") is None:
        # fallback mid defaults
        p = CatchParams(
            open_steps=4, match=1.05, approach_gain=6.0, brake=0.55,
            close_vrel_max=0.80, force_close_after_s=0.20, wrist_gain=7.0,
            t_c=0.12, s_axial=0.0,
        )
        return p, {"source": "fallback_defaults", "plan": None}, features_from_state(sim, p)
    return plan["params"], {"source": "causal_P2_plan", "plan": {
        "n_candidates": plan["n_candidates"],
        "n_feasible": plan["n_feasible"],
        "plan_wall_ms": plan["plan_wall_ms"],
        "best_score": None if plan["best"] is None else plan["best"].get("score"),
    }}, features_from_state(sim, plan["params"])


def features_from_state(sim, params: CatchParams) -> dict[str, Any]:
    """Causal observation + P2 intercept features + candidate vector (no future tape)."""
    k = sample_kin(sim)
    pred = predict_grasp(k["p_obj"], k["v_obj"], k["w_obj"], k["u_obj"], params.s_axial, params.t_c, "P2")
    from data_generation.oracles.plan_c.dynamic_catch import jaw_state
    from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, PINCH_Z

    js = jaw_state(sim)
    pb = pad_bilateral(sim)
    pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z])
    err = pred["p_grasp"] - pinch
    reach = score_candidate(
        t_c=float(params.t_c),
        p_grasp=pred["p_grasp"],
        v_grasp=pred["v_grasp"],
        u=pred["u_obj"],
        k0=k,
        t_ground=None,
    )
    vec = vector_from_params(params)
    obs = np.concatenate([
        np.asarray(k["p_obj"] - k["p_hand"], float),
        np.asarray(k["v_obj"] - k["v_hand"], float),
        np.asarray(k["w_obj"], float),
        np.asarray(k["u_obj"], float),
        np.asarray(pred["p_grasp"] - pinch, float),
        np.asarray(pred["v_grasp"], float),
        [float(params.t_c), float(params.s_axial), float(k["obj_z"]),
         float(js["opening_m"]), float(js["lateral_offset"]), float(js["axial_from_pinch"]),
         float(js["v_rel_norm"]), float(pb["bilateral"]), float(pb["nL"]), float(pb["nR"]),
         float(reach["reach"]["dist_m"]), float(reach["reach"]["v_req"]),
         float(reach["feasible"]), float(reach["score"])],
        vec.astype(float),
    ]).astype(np.float32)
    return {
        "obs": obs,
        "obs_dim": int(obs.shape[0]),
        "cand_vec": vec,
        "feasible_score": float(reach["score"]),
        "feasible": bool(reach["feasible"]),
        "pred_grasp": pred["p_grasp"].tolist(),
        "pred_vgrasp": pred["v_grasp"].tolist(),
    }


def sample_sobol(n: int, *, seed: int = 0) -> np.ndarray:
    """Sobol samples in parameter space (physical units)."""
    # scipy Sobol requires n power of 2 for balance; generate next power and trim
    m = int(np.ceil(np.log2(max(n, 2))))
    eng = qmc.Sobol(d=DIM, scramble=True, seed=seed)
    u = eng.random_base2(m)
    x = np.array([denormalize01(row) for row in u[:n]], float)
    # integerize open_steps in vector
    idx = PARAM_KEYS.index("open_steps")
    x[:, idx] = np.round(x[:, idx])
    return x


def build_candidate_set(sim, *, n: int = 32, seed: int = 0, include_p: bool = True) -> list[dict]:
    """Feasible causal candidates; always includes original P when possible."""
    p0, meta0, feat0 = original_p_candidate(sim)
    cands = []
    if include_p:
        cands.append({
            "params": p0,
            "vec": vector_from_params(p0),
            "features": feat0,
            "tag": "P",
            "meta": meta0,
        })
    xs = sample_sobol(n, seed=seed)
    for i, x in enumerate(xs):
        p = params_from_vector(x)
        # skip near-duplicate of P
        if include_p and np.linalg.norm(vector_from_params(p) - vector_from_params(p0)) < 1e-6:
            continue
        feat = features_from_state(sim, p)
        if not feat["feasible"] and i > 0:
            # keep a fraction of infeasible for model learning? Spec: reject infeasible.
            continue
        cands.append({
            "params": p,
            "vec": vector_from_params(p),
            "features": feat,
            "tag": f"S{i}",
            "meta": {"source": "sobol", "i": i},
        })
    # If too few feasible, top up with scored samples without hard reject
    if len(cands) < max(8, n // 2):
        for i, x in enumerate(sample_sobol(n * 2, seed=seed + 17)):
            if len(cands) >= n + int(include_p):
                break
            p = params_from_vector(x)
            feat = features_from_state(sim, p)
            cands.append({
                "params": p, "vec": vector_from_params(p), "features": feat,
                "tag": f"F{i}", "meta": {"source": "sobol_fill", "i": i},
            })
    return cands[: n + int(include_p)]


def param_docs() -> dict:
    return {
        "keys": list(PARAM_KEYS),
        "spec": PARAM_SPEC,
        "dependencies": (
            "t_c and s_axial define P2 grasp target; approach_gain/match drive v_cmd; "
            "force_close_after_s / close_vrel_max / open_steps gate gripper; "
            "wrist_gain aligns hand -z to ±u; brake blends after first bilateral."
        ),
        "execution": "CatchParams passed to dynamic_catch_sequence; commands recomputed live each 20ms step.",
    }
