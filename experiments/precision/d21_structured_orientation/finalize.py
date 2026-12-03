"""D21 aggregation: every reported number is computed here from stored rollouts / datasets / checkpoints."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from experiments.precision.d21_structured_orientation.common import (
    D16_ROOT,
    D20_OUT,
    D21_CKPT,
    D21_CODE,
    D21_OUT,
    D21_TMP,
    SEEDS,
    VARIANT_PARAMS,
    write_json,
)

LOSS_FAILS = ("contact_loss", "contact_loss_tol5", "world_height")
CONDS = ("entry", "mid", "late", "near_exit")
HS = (40, 80, 160)
REV_DEG = 2.0  # D16 definition: rebound from running best >= 2 deg


def _runs_max(b: np.ndarray) -> int:
    best = cur = 0
    for x in b:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def rebound(alpha: np.ndarray, submode: str) -> float:
    if len(alpha) < 2:
        return 0.0
    if submode == "return_DOWN":  # alpha should rise to 180: drop from running max
        return float(np.max(np.maximum.accumulate(alpha) - alpha))
    return float(np.max(alpha - np.minimum.accumulate(alpha)))  # to_UP: alpha should fall to 0


def _cos(a: np.ndarray, b: np.ndarray, thr: float = 0.02) -> float | None:
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    m = (na > thr) & (nb > thr)
    if not m.any():
        return None
    return float(np.mean(np.sum(a[m] * b[m], 1) / (na[m] * nb[m])))


def derive(r: dict, o: dict | None) -> dict[str, Any]:
    sub = r["submode"]
    alpha = np.concatenate([r["alpha"], [r["alpha_end"]]])
    ang = np.concatenate([r["ang"], [r["ang_end"]]])
    d: dict[str, Any] = {}
    # ------------------------------------------------------------ full-submode metrics
    fail = r["fail"]
    d["valid_goal"] = bool(r["valid_goal"])
    d["ang_end"] = float(r["ang_end"])
    mb = rebound(alpha, sub)
    d["max_rebound_deg"] = mb
    d["reversal"] = bool(mb >= REV_DEG)
    d["strict_survival"] = bool(r["nonbil_total"] == 0)
    d["tol5_survival"] = bool(fail not in LOSS_FAILS and r["max_consec"] <= 5)
    d["goal_with_contact_strict"] = bool(r["valid_goal"] and r["nonbil_total"] == 0)
    d["goal_with_contact_tol5"] = bool(r["valid_goal"] and r["max_consec"] <= 5 and fail not in LOSS_FAILS)
    d["irreversible_loss"] = bool(fail in LOSS_FAILS)
    d["timeout"] = bool(fail == "timeout")
    d["completed_not_valid"] = bool((not r["valid_goal"]) and fail is None)
    d["n_steps"] = int(r["n_steps"])
    d["any_flicker"] = bool(r["nonbil_total"] > 0)
    # ------------------------------------------------------------ local H diagnostics (prefixes)
    n = r["n_steps"]
    for H in HS:
        h = min(H, n)
        k = f"H{H}"
        d[f"{k}_ang_err"] = float(ang[min(H, len(ang) - 1)])
        d[f"{k}_progress"] = float(ang[0] - ang[min(H, len(ang) - 1)])
        a_h = alpha[: h + 1]
        d[f"{k}_reversal"] = bool(rebound(a_h, sub) >= REV_DEG)
        d[f"{k}_max_rebound"] = rebound(a_h, sub)
        nb = r["nb"][:h]
        d[f"{k}_strict_bilateral"] = bool(not nb.any())
        d[f"{k}_tol5_bilateral"] = bool(_runs_max(nb) <= 5)
        d[f"{k}_realized_speed"] = float(np.linalg.norm(r["w"][:h], axis=1).mean()) if h else 0.0
        d[f"{k}_realized_progress_alpha"] = float((alpha[h] - alpha[0]) * (1 if sub == "return_DOWN" else -1))
        d[f"{k}_cmd_mag"] = float(np.linalg.norm(r["a_rot"][:h], axis=1).mean()) if h else 0.0
        d[f"{k}_cmd_vs_oracle_cmd_mae"] = float(np.abs(r["a_rot"][:h] - r["a_exp"][:h]).mean()) if h else 0.0
        if o is not None:
            ho = min(H, o["n_steps"])
            oa = np.concatenate([o["alpha"], [o["alpha_end"]]])
            sg = 1 if sub == "return_DOWN" else -1
            op = float((oa[ho] - oa[0]) * sg)
            d[f"{k}_oracle_realized_progress_alpha"] = op
            d[f"{k}_realized_progress_ratio"] = (d[f"{k}_realized_progress_alpha"] / op) if abs(op) > 0.5 else None
    if o is not None:
        m = min(40, n, o["n_steps"])
        d["w_dir_cos_vs_oracle_first40"] = _cos(r["w"][:m], o["w"][:m]) if m else None
        d["duration_ratio_vs_oracle"] = r["n_steps"] / max(o["n_steps"], 1)
    return d


def _mean(vals: list) -> float | None:
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def summarize_group(ds: list[dict]) -> dict[str, Any]:
    if not ds:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(ds)}
    for k in ("valid_goal", "reversal", "strict_survival", "tol5_survival", "goal_with_contact_strict",
              "goal_with_contact_tol5", "irreversible_loss", "timeout", "completed_not_valid", "any_flicker"):
        out[k] = _mean([float(x[k]) for x in ds])
    for k in ("ang_end", "max_rebound_deg", "n_steps", "w_dir_cos_vs_oracle_first40", "duration_ratio_vs_oracle"):
        out[k] = _mean([x.get(k) for x in ds])
    for H in HS:
        k = f"H{H}"
        for f in ("ang_err", "progress", "reversal", "max_rebound", "strict_bilateral", "tol5_bilateral",
                  "realized_speed", "realized_progress_alpha", "cmd_mag", "cmd_vs_oracle_cmd_mae",
                  "oracle_realized_progress_alpha", "realized_progress_ratio"):
            vals = [x.get(f"{k}_{f}") for x in ds]
            out[f"{k}_{f}"] = _mean([float(v) if isinstance(v, (bool, np.bool_)) else v for v in vals])
    return out


def closed_loop() -> dict[str, Any]:
    recs: list[dict] = []
    for f in sorted(D21_TMP.glob("cl_w*.pt")):
        recs += torch.load(f, weights_only=False)
    orc = {(r["traj_id"], r["submode"], r["cond"]): r for r in recs if r["arm"] == "Oracle"}
    for r in recs:
        r["_d"] = derive(r, None if r["arm"] == "Oracle" else orc.get((r["traj_id"], r["submode"], r["cond"])))
        if r["arm"] == "Oracle":
            r["_d"] = derive(r, None)
    out: dict[str, Any] = {"n_rollouts": len(recs), "by_submode": {}}
    for sub in ("to_UP", "return_DOWN"):
        arms = sorted({r["arm"] for r in recs if r["submode"] == sub}, key=lambda a: (a != "Oracle", a))
        S: dict[str, Any] = {"arms": {}, "per_seed_entry": {}, "per_donor_entry": {}, "per_condition": {}}
        for arm in arms:
            rs = [r for r in recs if r["submode"] == sub and r["arm"] == arm]
            S["arms"][arm] = {"all_conditions": summarize_group([r["_d"] for r in rs])}
            S["per_condition"][arm] = {c: summarize_group([r["_d"] for r in rs if r["cond"] == c]) for c in CONDS}
            ent = [r for r in rs if r["cond"] == "entry"]
            if arm != "Oracle":
                S["per_seed_entry"][arm] = {str(s): summarize_group([r["_d"] for r in ent if r["seed"] == s])
                                            for s in SEEDS}
                S["per_seed_all_conditions"] = S.get("per_seed_all_conditions", {})
                S["per_seed_all_conditions"][arm] = {str(s): summarize_group([r["_d"] for r in rs if r["seed"] == s])
                                                     for s in SEEDS}
            donors = sorted({r["donor_id"] for r in rs})
            S["per_donor_entry"][arm] = {dn: summarize_group([r["_d"] for r in ent if r["donor_id"] == dn])
                                         for dn in donors}
            S["per_donor_all_conditions"] = S.get("per_donor_all_conditions", {})
            S["per_donor_all_conditions"][arm] = {dn: summarize_group([r["_d"] for r in rs if r["donor_id"] == dn])
                                                  for dn in donors}
        # compact per-run table for the entry (full-submode) condition
        S["entry_runs"] = [
            {"arm": r["arm"], "seed": r["seed"], "traj": r["traj_id"][-28:], "variant": r["variant"],
             "valid": r["_d"]["valid_goal"], "ang_end": round(r["_d"]["ang_end"], 2), "fail": r["fail"],
             "steps": r["_d"]["n_steps"], "rev": r["_d"]["reversal"], "flicker": r["_d"]["any_flicker"]}
            for r in recs if r["submode"] == sub and r["cond"] == "entry"]
        out["by_submode"][sub] = S
    out["donors_in_panel"] = sorted({r["donor_id"] for r in recs})
    return out


def d16_reference() -> dict[str, Any]:
    d = json.loads((D16_ROOT / "RETURN_DOWN_ANALYSIS.json").read_text(encoding="utf-8"))
    keys = ("n", "reversal_frac", "first_reversal_median_k", "rebound_from_peak_mean_deg",
            "failure_to_terminate_rotation_frac", "strict_bilateral_survival", "useful_local_control_rate",
            "angular_progress_toward_180_mean_deg", "init_w_direction_cosine")
    out = {"source": "D16 RETURN_DOWN_ANALYSIS.json (Transformer arms, H<=160 local restarts: entry/late/near_exit)",
           "overall_return_DOWN": {a: {k: v.get(k) for k in keys} for a, v in d["overall_return_DOWN"].items()}}
    out["by_condition"] = {c: {a: {k: v.get(k) for k in ("reversal_frac", "rebound_from_peak_mean_deg",
                                                        "failure_to_terminate_rotation_frac",
                                                        "strict_bilateral_survival", "useful_local_control_rate")}
                               for a, v in arms.items()} for c, arms in d["by_condition"].items()}
    return out


def _mean_over_seeds(models: dict, key: str, path: list[str]) -> Any:
    vals = []
    for sd in SEEDS:
        x = models[f"{key}/{sd}"]
        for p in path:
            x = None if x is None else x.get(p)
        vals.append(x)
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def offline_summary() -> dict[str, Any]:
    o = json.loads((D21_TMP / "offline.json").read_text())
    out: dict[str, Any] = {"oracle_law_verification_val_rows": o["oracle_reference"], "models": {}}
    for key in ("to_UP/ref", "return_DOWN/ref", "return_DOWN/noref"):
        rec: dict[str, Any] = {}
        for pn in ("entry", "middle", "late", "all"):
            rec[pn] = {
                "mae_ch_a3_a4_a5": [float(np.mean([o["models"][f"{key}/{s}"][pn]["mae_ch"][i] for s in SEEDS]))
                                    for i in range(3)],
                "mag_abs_err": _mean_over_seeds(o["models"], key, [pn, "mag_abs_err"]),
                "mag_rel_err_active": _mean_over_seeds(o["models"], key, [pn, "mag_rel_err_active"]),
                "dir_acc_active": _mean_over_seeds(o["models"], key, [pn, "dir_acc_active"]),
                "signed_bias_along_expert": _mean_over_seeds(o["models"], key, [pn, "signed_bias_along_expert"]),
                "near_guard_mae": _mean_over_seeds(o["models"], key, [pn, "near_guard", "mae"]),
                "near_guard_dir_acc": _mean_over_seeds(o["models"], key, [pn, "near_guard", "dir_acc"]),
                "n": o["models"][f"{key}/20"][pn]["n"], "n_active": o["models"][f"{key}/20"][pn]["n_active"],
            }
        rec["by_ang_err_mae"] = {
            b: _mean_over_seeds(o["models"], key, ["all", "by_ang_err", b, "mae"])
            for b in o["models"][f"{key}/20"]["all"]["by_ang_err"]}
        rec["gain_vs_oracle"] = {
            k: _mean_over_seeds(o["models"], key, ["gain", k])
            for k in ("approach_gain_ratio", "approach_slope_oracle", "approach_slope_model",
                      "damping_gain_oracle", "damping_gain_model")}
        rec["seed_spread_mae_all_a3"] = [float(o["models"][f"{key}/{s}"]["all"]["mae_ch"][0]) for s in SEEDS]
        out["models"][key] = rec
    return out


def reference_ablation() -> dict[str, Any]:
    r = json.loads((D21_TMP / "recoverability.json").read_text())
    iv = json.loads((D21_TMP / "interventions.json").read_text())
    out: dict[str, Any] = {"recoverability_probe": r,
                           "latched_axis_modes_in_data": {
                               ("n_train_rows_per_mode" if k == "n_train_episodes_per_mode" else k): v
                               for k, v in iv["distinct_axis_sign_modes_train_fixed_rows"].items()},
                           "interventions": {}}
    for arm in ("ref", "noref"):
        out["interventions"][arm] = {}
        for key in iv[f"{arm}/20"]:
            out["interventions"][arm][key] = {
                pn: {m: float(np.mean([iv[f"{arm}/{s}"][key][pn][m] for s in SEEDS]))
                     for m in ("dir_acc", "mae", "frac_dir_flipped_vs_unperturbed")}
                for pn in ("entry", "middle", "late", "all")}
    return out


def part_a() -> dict[str, Any]:
    D = torch.load(D21_TMP / "d21_dataset.pt", weights_only=False)
    segs = [dict(s, traj_id=e["traj_id"], split=e["split"]) for e in D["episodes"] for s in e["segs"]]
    ver = {"n_segments": len(segs), "n_clean_end_ok": int(sum(s["ends_cleanly"] and s["outcome"]["ok"] for s in segs)),
           "segment_length_equal_to_stored": int(sum(s["n_actions"] == s["len"] for s in segs)),
           "by_variant": {}}
    data = D["data"]
    from experiments.precision.d21_structured_orientation.common import VARIANTS
    for vi, vn in enumerate(VARIANTS):
        m = data["variant"] == vi
        if not m.any():
            continue
        e = np.abs(data["a_shadow"][m] - data["a_all"][m])
        ver["by_variant"][vn] = {
            "rows": int(m.sum()), "episodes": int(len(np.unique(data["ep_idx"][m]))),
            "mae_7ch": e.mean(0).tolist(), "p99_7ch": np.percentile(e, 99, axis=0).tolist(),
            "max_7ch": e.max(0).tolist(),
            "frac_rows_rot_err_lt_1e-2": float((e[:, 3:6].max(1) < 1e-2).mean()),
        }
    ver["split_rows"] = {sp: int(((data["split"] == i)).sum()) for i, sp in enumerate(("train", "val"))}
    ver["excluded_unsupported_variant"] = "dzIn_return_DOWN_restore (1 train episode, 693 steps: not a tilt law)"
    ver["params"] = {k: {kk: (v if not hasattr(v, "tolist") else v.tolist()) for kk, v in p.items()}
                     for k, p in VARIANT_PARAMS.items()}
    return ver


CONTROLLER_DEPENDENCIES = {
    "frames": "a[3:6] = clip(R_des^T w_world / W_MAX); a[0:3] hand-frame translation (x,y /1.0 m/s; z /3.8 up, /1.0 down); "
              "a[6] grip. Orientation target = hand open axis u = R_h*(+hand_z) toward UP=[0,0,1] (to_UP) or DOWN=[0,0,-1].",
    "error_representation": "angle(u, target) = arccos(u.t); fixed-axis laws rotate about a latched world axis (no cross-product "
                            "error vector); adaptive laws rotate about cross(u,t) (hand_x projected when antiparallel).",
    "laws": {
        "to_UP_fixed (dzIn_to_UP)": "w = sign*axis0*W_MAX*rate, roll projected out; rate=scheduled_rate(t_s, ang, ang0)*contact guard; "
                                   "velocity brake latch, stop-short latch (ang<=6.6), settle damping -0.45*(w.axis0)*axis0; tol 12.",
        "to_UP_adaptive": "w = cross(u,UP)*W_MAX*rate_mem; rate_mem*=0.9 (vrel>8mm/s, floor .06) or *=1.01 (vrel<3mm/s, cap .14); stop at ang<=7.",
        "return_DOWN_neg_up_axis": "fixed-axis law about latched up_axis_w with sign=-up_sign, 12-step zero-rotation pre-lift, rates x0.85, "
                                   "fn_hold 16, tol 8; stops at in_tolerance/overshoot latch.",
        "return_DOWN_support_fixed / adaptive": "same fixed-axis law (kp 9, fn_hold 13) / adaptive law (rate .105, tol 7).",
    },
    "category_1_current_physical_observation": [
        "u_open_w (3), hand_x_w (3), measured hand angular velocity cvel (3), v_rel_norm, Fn_z_L, Fn_z_R, angle(u,target) (derived "
        "from u and the submode target), object height / fn_tot (consumed by the analytic translation / grip channels)"],
    "category_2_persistent_pre_action_state": [
        "R_des (commanded orientation, 9), stage (pre-lift/rotation/settle) and time in stage, brake latch (previous iteration), "
        "adaptive rate memory rate_mem, controller-mode id (fixed/support/adaptive), support side (L/R/none), HoldModeGrip memory "
        "(fn target, filtered force, integrator = last executed grip action; analytic, not a network input)"],
    "category_3_latched_references": [
        "axis0 (world rotation axis, latched at primitive start; for return_DOWN = to_UP axis), sign (return: -up_sign), ang0 (initial "
        "angle error; sets the deceleration span), z0 (+boost; consumed by the analytic height hold)"],
    "category_4_current_action_intermediates_excluded": [
        "scheduled rate and contact-guard output, coast distance, omega_closing / omega_fd, the brake latch decision of the current "
        "iteration, soft-zero decision, crossed-vertical/overshoot decisions, expert wb, z target, force-controller target and "
        "increment. Also excluded: min_ang_seen, crossed_vertical latch, path length (diagnostic/termination only)"],
    "completion_guards": {
        "fixed": "non-UP: ang<=tol (8) -> exit; UP: ang<=max(5, .55*12)=6.6 latch, brake_settled (omega_closing<.05 & ang<=tol+1), "
                 "overshoot (min_ang<=tol+3 and ang>min+1.5), crossed_vertical; ok=ang1<=tol+2 & bilateral (& not crossed for UP); "
                 "caller additionally requires alpha<=12 (UP) / near-down alpha>=160 (return).",
        "adaptive": "exit after the step when ang<=7; ok=no failure & bilateral; caller guard as above.",
        "failure": "latched / non-bilateral / recovery_failed / z<Z_ABORT(0.44) -> contact_loss|world_height; 18 s rotation budget "
                   "(900 steps) -> timeout; production then runs a 12/18/8-step settle.",
    },
    "budgets": {"rotation_max_steps": 900, "pre_lift_steps_return": 12, "settle_steps": {"to_UP_fixed": 18, "return_fixed": 12,
                                                                                     "adaptive": 8}},
}

NETWORK_IO = {
    "architecture": "Linear(in,64)-SiLU-Linear(64,64)-SiLU-Linear(64,3); training-only input mean/std (sd floor 1e-3, clip +-10); "
                    "one shared target scale; 6915 params (refs) / 6595 (no refs).",
    "outputs": "a[3:6] (raw expert rotation action, R_des frame). Translation a[0:3], grip a[6]: analytic production height hold + "
               "HoldModeGrip (D20 slip grip is NOT reused). No inactive channel is predicted.",
    "inputs_common (22 physical + 12 state)": ["u(3)", "hand_x(3)", "R_des(9)", "hand_omega_world(3)", "v_rel_norm", "Fn_z_L", "Fn_z_R",
                                               "angle_err_deg", "stage one-hot(3)", "brake_latched_prev", "t_in_stage_s", "rate_mem",
                                               "mode one-hot(3)", "support side one-hot(3)"],
    "inputs_reference_arm_only (5)": ["axis0(3)", "sign", "ang0_deg"],
}


def build_all() -> None:
    cl = closed_loop()
    res = {
        "part_a_verification": part_a(),
        "controller_dependencies": CONTROLLER_DEPENDENCIES,
        "network_io": NETWORK_IO,
        "offline": offline_summary(),
        "reference_ablation": reference_ablation(),
        "closed_loop": cl,
        "d16_reference": d16_reference(),
    }
    p = D21_TMP / "d20_check.json"
    res["d20_robustness"] = json.loads(p.read_text()) if p.exists() else None
    tl = json.loads((D21_TMP / "train_log.json").read_text())
    res["training"] = {k: {"params": v["params"], "d_in": v["d_in"], "val_mse_report_only": v["val_mse_report_only"],
                           "final_batch_mse_norm": v["train_log"][-1]["train_batch_mse_norm"]} for k, v in tl.items()}
    write_json(D21_OUT / "d21_results.json", res)
    cfg = {
        "seeds": list(SEEDS), "optimizer": "Adam", "lr": 1e-3, "batch": 256, "updates": 6000, "deviations_from_D20_schedule": [
            "none in schedule; target normalisation uses one shared scale (largest channel std) instead of per-channel scales"],
        "data": "d18_clean_ctx160 episodes (37 train / 8 val donors-disjoint), rollback-free D15 tape replayed from IC pickle; "
                "restore variant excluded",
        "restart_conditions": "entry, mid (50%), late (end-200), near_exit (end-50) of each validated submode segment",
        "closed_loop": {"max_steps": 1100, "contact_failure_mode": "terminate on latched/z<Z_ABORT/>5 consecutive non-bilateral "
                        "steps; strict metrics computed post-hoc from first non-bilateral step", "dtype": "fp32"},
        "reversal_definition": "alpha_up rebound >= 2 deg from the running best (D16 definition)",
        "code": str(D21_CODE), "checkpoints": sorted(p.name for p in D21_CKPT.glob("*.pt")),
    }
    write_json(D21_OUT / "d21_repro_config.json", cfg)
    print("written", (D21_OUT / "d21_results.json"))


def cleanup() -> None:
    if D21_TMP.exists():
        shutil.rmtree(D21_TMP)
    for p in D21_CODE.rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--cleanup", action="store_true")
    a = ap.parse_args()
    if a.build:
        build_all()
    if a.cleanup:
        cleanup()
