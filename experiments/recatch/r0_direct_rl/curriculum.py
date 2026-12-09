"""Part D — Physical difficulty curriculum L0–L3 from genuine collision roots."""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np

from controllers.recovery.action_map import TAU_OPEN, normalize_action
from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import (
    PINCH_Z,
    pad_bilateral,
    record_no_intervention_future,
    sample_kin,
)
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.simulation.ground_sim import make_ground_sim
from experiments.precision.c0_standalone_recatch.panel import load_roots
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS
from experiments.precision.c1_causal_interception.planner import _time_to_ground_ballistic
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.recatch.r0_direct_rl.paths import R0_CURR
from training.recovery_execution import make_snap, restore_ballistic


def difficulty_features(sim) -> dict[str, float]:
    k = sample_kin(sim)
    js = jaw_state(sim)
    pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
    dist = float(np.linalg.norm(k["p_obj"] - pinch))
    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    w_rel = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))
    z_h = k["R_hand"][:, 2]
    u = k["u_obj"] / max(float(np.linalg.norm(k["u_obj"])), 1e-12)
    align = float(abs(np.dot(z_h, u)))
    t_g = _time_to_ground_ballistic(float(k["obj_z"]), float(k["v_obj"][2]))
    reach = dist / max(t_g or 0.25, 0.05)
    return {
        "dist_capture": dist,
        "lat": abs(float(js["lateral_offset"])),
        "ax": abs(float(js["axial_from_pinch"])),
        "v_rel": v_rel,
        "w_rel": w_rel,
        "align": align,
        "t_ground": float(t_g) if t_g is not None else 2.0,
        "reach_vreq": float(reach),
        "obj_z": float(k["obj_z"]),
        "opening": float(js["opening_m"]),
    }


def difficulty_score(feat: dict[str, float]) -> float:
    """Scalar physical difficulty (lower = easier). Not Oracle success."""
    return (
        float(feat["dist_capture"])
        + 0.10 * float(feat["v_rel"])
        + 0.015 * float(feat["w_rel"])
        + 0.5 * float(feat["lat"])
        + 0.3 * float(feat["ax"])
        - 0.20 * min(float(feat["t_ground"]), 1.0)
    )


def assign_level(feat: dict[str, float]) -> str:
    """Absolute bins (used as fallback). Prefer quantile assignment in build."""
    s = difficulty_score(feat)
    if s <= 0.05:
        return "L0"
    if s <= 0.15:
        return "L1"
    if s <= 0.28:
        return "L2"
    return "L3"


def _open_chase_action(sim, *, horizon_s: float = 0.12) -> np.ndarray:
    """Causal open+chase toward short-horizon P2 grasp (curriculum generation only)."""
    from experiments.precision.c1_causal_interception.prediction import predict_grasp

    k = sample_kin(sim)
    pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
    pr = predict_grasp(k["p_obj"], k["v_obj"], k["w_obj"], k["u_obj"], 0.0, horizon_s, "P2")
    err = pr["p_grasp"] - pinch
    v_world = 2.8 * err + 0.70 * pr["v_grasp"]
    v_hand = k["R_hand"].T @ v_world
    w_body = 0.20 * (k["R_hand"].T @ k["w_obj"])
    a = normalize_action(v_hand, w_body, TAU_OPEN, "recovery7d_airborne_v3")
    a[6] = -1.0
    return a.astype(np.float32)


def _collect_detach_candidates(sim, root: dict) -> list[dict]:
    cands: list[dict] = []
    fut = record_no_intervention_future(sim, root["snap"], max_s=0.70, grip=1.0)
    cfs = fut.get("contact_free_start_snap")
    if cfs is not None:
        restore_ballistic(sim, cfs)
        restore_drop(sim, None)
        arm(sim)
        if not pad_bilateral(sim)["any_pad"] and float(sample_kin(sim)["obj_z"]) > 0.07:
            feat = difficulty_features(sim)
            cands.append({"snap": make_snap(sim), "features": feat, "synthetic": False, "tag": "free_flight"})

    # Early intercept staging: chase P2 target while object still high
    for horizon in (0.18, 0.12, 0.08):
        restore_ballistic(sim, root["snap"])
        restore_drop(sim, None)
        arm(sim)
        best = None
        for i in range(40):
            if latched(sim):
                break
            step_legal_nsub(sim, _open_chase_action(sim, horizon_s=horizon), 5)
            if pad_bilateral(sim)["any_pad"] or float(sample_kin(sim)["obj_z"]) < 0.10:
                continue
            feat = difficulty_features(sim)
            # score: near + long airborne time
            score = feat["dist_capture"] - 0.25 * min(feat["t_ground"], 1.0)
            if best is None or score < best["score"]:
                best = {
                    "snap": make_snap(sim), "features": feat, "synthetic": True,
                    "tag": f"stage_h{horizon}", "score": score,
                }
            if i in (6, 14, 22) and feat["dist_capture"] < 0.15 and feat["t_ground"] >= 0.25:
                cands.append({
                    "snap": make_snap(sim), "features": feat, "synthetic": True,
                    "tag": f"stage_h{horizon}_{i}",
                })
        if best is not None:
            cands.append(best)
    return cands


def build_curriculum(
    *,
    n_roots: int = 120,
    seed: int = 5478,
    max_per_level: int = 80,
) -> dict[str, Any]:
    R0_CURR.mkdir(parents=True, exist_ok=True)
    sealed = set(SEALED_P64_C_TAGS)
    roots = [r for r in load_roots(limit=None, seed=seed) if r["ic_id"] not in sealed]
    rng = np.random.default_rng(seed)
    rng.shuffle(roots)
    roots = roots[:n_roots]

    sim, _ = make_ground_sim()
    donors: set[str] = set()
    n_fail = 0
    n_synth = 0
    all_entries: list[dict] = []
    for root in roots:
        cands = _collect_detach_candidates(sim, root)
        if not cands:
            n_fail += 1
            continue
        donors.add(root["ic_id"])
        # keep best (lowest difficulty) candidate per donor
        cands_sorted = sorted(cands, key=lambda c: difficulty_score(c["features"]))
        for c in cands_sorted[:2]:
            ic = root["ic_id"] if not c["synthetic"] else f"{root['ic_id']}__{c['tag']}"
            entry = {
                "ic_id": ic,
                "donor": root["ic_id"],
                "snap": c["snap"],
                "ref": root["ref"],
                "level": None,  # filled by quantile
                "features": c["features"],
                "diff_score": difficulty_score(c["features"]),
                "was_accepted_expert": bool(root.get("was_accepted_expert")),
                "synthetic": bool(c["synthetic"]),
                "force_detached": True,
                "source": c["tag"],
            }
            all_entries.append(entry)
            if c["synthetic"]:
                n_synth += 1

    # Quantile levels on physical difficulty (guarantees L0 population)
    all_entries.sort(key=lambda e: e["diff_score"])
    n_e = len(all_entries)
    by_level: dict[str, list] = {"L0": [], "L1": [], "L2": [], "L3": []}
    for i, e in enumerate(all_entries):
        q = i / max(n_e, 1)
        if q < 0.25:
            lv = "L0"
        elif q < 0.50:
            lv = "L1"
        elif q < 0.75:
            lv = "L2"
        else:
            lv = "L3"
        e["level"] = lv
        if len(by_level[lv]) < max_per_level:
            by_level[lv].append(e)

    collision_entries = []
    for root in roots[: min(40, len(roots))]:
        collision_entries.append({
            "ic_id": root["ic_id"],
            "donor": root["ic_id"],
            "snap": root["snap"],
            "ref": root["ref"],
            "level": "L3_collision",
            "features": None,
            "was_accepted_expert": bool(root.get("was_accepted_expert")),
            "synthetic": False,
            "force_detached": False,
            "source": "physical_collision_root",
        })

    splits = {}
    for level, entries in by_level.items():
        donor_ids = sorted({e["donor"] for e in entries})
        rng.shuffle(donor_ids)
        n = len(donor_ids)
        if n == 0:
            splits[level] = {"train": [], "dev": [], "hold": []}
            continue
        n_hold = max(1, int(round(0.15 * n))) if n >= 3 else (1 if n >= 2 else 0)
        n_dev = max(1, int(round(0.15 * n))) if n >= 3 else (1 if n >= 2 else 0)
        if n_hold + n_dev >= n:
            n_hold = min(1, n - 1)
            n_dev = min(1, max(0, n - 1 - n_hold))
        hold_d = set(donor_ids[:n_hold])
        dev_d = set(donor_ids[n_hold:n_hold + n_dev])
        train_d = set(donor_ids[n_hold + n_dev:]) or (set(donor_ids) - hold_d - dev_d)
        splits[level] = {
            "train": [e for e in entries if e["donor"] in train_d],
            "dev": [e for e in entries if e["donor"] in dev_d],
            "hold": [e for e in entries if e["donor"] in hold_d],
        }

    summary = {
        "n_roots_scanned": len(roots),
        "n_detach_fail": n_fail,
        "n_donors": len(donors),
        "counts": {lv: len(by_level[lv]) for lv in by_level},
        "n_collision_entries": len(collision_entries),
        "n_synthetic_states": n_synth,
        "split_counts": {lv: {k: len(v) for k, v in splits[lv].items()} for lv in splits},
        "note": "synthetic=open_chase physically simulated approaches; excluded from final physical eval",
    }
    (R0_CURR / "summary.json").write_text(json.dumps(summary, indent=1))
    for lv, parts in splits.items():
        for split_name, ents in parts.items():
            (R0_CURR / f"{lv}_{split_name}.pkl").write_bytes(pickle.dumps(ents))
    (R0_CURR / "L3_collision.pkl").write_bytes(pickle.dumps(collision_entries))
    return {"summary": summary, "splits": splits, "collision": collision_entries}


def load_split(level: str, split: str) -> list[dict]:
    path = R0_CURR / f"{level}_{split}.pkl"
    if not path.is_file():
        return []
    return pickle.loads(path.read_bytes())


def load_collision() -> list[dict]:
    path = R0_CURR / "L3_collision.pkl"
    if not path.is_file():
        return []
    return pickle.loads(path.read_bytes())


def mixture_sample(rng: np.random.Generator, *, phase: str, weights: dict[str, float] | None = None) -> dict:
    if weights is None:
        if phase == "L0":
            weights = {"L0": 1.0}
        elif phase == "L1":
            weights = {"L0": 0.4, "L1": 0.6}
        elif phase == "L2":
            weights = {"L0": 0.25, "L1": 0.35, "L2": 0.40}
        else:
            weights = {"L0": 0.2, "L1": 0.25, "L2": 0.25, "L3": 0.30}
    levels = [k for k, w in weights.items() if w > 0]
    w = np.array([weights[k] for k in levels], float)
    w = w / w.sum()
    for _ in range(20):
        lv = levels[int(rng.choice(len(levels), p=w))]
        pool = load_split(lv, "train")
        if pool:
            return pool[int(rng.integers(0, len(pool)))]
    for lv in ("L0", "L1", "L2", "L3"):
        pool = load_split(lv, "train")
        if pool:
            return pool[int(rng.integers(0, len(pool)))]
    raise RuntimeError("empty curriculum")
