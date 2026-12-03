"""D20 Part A: numerical audit of the production slip_dualloop feedback laws (no model training)."""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import torch

from experiments.precision.d18_slip_dagger.dualloop_local import LocalSlipDualLoop
from experiments.precision.d20_structured_feedback.common import (
    A0_SLIP, A_MAX, A_MIN, D19_BANK, D20_OUT, DA_MAX, FN_INIT, KP, KP_Z, VZ_MAX_W, D19_RESULTS,
    load_clean, oracle_motion_from_feats, stack_split, world_up_in_hand, write_json, slip_mask,
)


DT_S = 0.02


def replay_memory(fn_tot, v_along_mm_s, bil, exec_grip, fn_tot0=None):
    """Analytic committed pre-action memory sequence for a given executed-grip sequence.

    Returns pre_mem[k] = memory BEFORE the action at step k (5-D) and the production proposal a6[k].
    """
    dl = LocalSlipDualLoop()
    dl.reset_entry(float(fn_tot[0] if fn_tot0 is None else fn_tot0))
    pre, a6, da = [], [], []
    for k in range(len(fn_tot)):
        pre.append(dl.pre_memory().astype(np.float64))
        st = {"fn_tot": float(fn_tot[k]), "v_rel_h": [0.0, 0.0, float(v_along_mm_s[k]) * 1e-3],
              "v_x": 0.0, "v_y": 0.0, "v_z": float(v_along_mm_s[k]) * 1e-3, "bilateral": bool(bil[k])}
        prop = dl.tx.propose(st)
        a6.append(float(prop.meta["a"]))
        da.append(float(prop.meta["force"]["da"]))
        ex = np.zeros(7, np.float32)
        ex[6] = exec_grip[k]
        dl.commit_executed(prop, ex)
    return np.array(pre), np.array(a6), np.array(da)


def run() -> dict[str, Any]:
    clean = load_clean()
    out: dict[str, Any] = {}
    # ---------------- A1: motion law ----------------
    err_all, ez_all, sat_all, az_sign, ent_ez, abs_ez_mean_ep, rows = [], [], [], [], [], [], []
    rot_max, rot_n = 0.0, 0
    for split in ("train", "val"):
        for ep in clean["episodes"][split]:
            m = slip_mask(ep)
            rp = np.asarray(ep["raw_phys"], np.float64)[m]
            zr = np.asarray(ep["raw_ref"], np.float64)[m, 1]
            ra = np.asarray(ep["raw_actions"], np.float64)[m]
            row = world_up_in_hand(rp)
            pred = oracle_motion_from_feats(rp[:, 0], zr, row)
            err_all.append(np.abs(pred - ra[:, :3]))
            ez = (zr - rp[:, 0]) * 1e3
            ez_all.append(ez)
            sat_all.append(np.abs(KP_Z * (zr - rp[:, 0])) >= VZ_MAX_W)
            az_sign.append(ra[:, 2] >= 0)
            ent_ez.append(ez[0])
            abs_ez_mean_ep.append(float(np.mean(np.abs(ez))))
            rot_max = max(rot_max, float(np.abs(np.asarray(ep["raw_actions"])[m][:, 3:6]).max()))
            rot_n += int(m.sum())
            rows.append((split, ep["traj_id"], ep["donor_id"], int(m.sum()), float(np.mean(np.abs(ez))),
                         float(np.mean(ez)), float(ez[0]), float(np.mean(np.abs(rp[:, 1] - rp[0, 1])) * 1e3)))
    E = np.concatenate(err_all)
    ez_cat = np.concatenate(ez_all)
    out["A1_motion_law_reproduction"] = {
        "n_slip_steps": int(len(E)),
        "max_abs_err_per_channel": E.max(0).tolist(),
        "mean_abs_err_per_channel": E.mean(0).tolist(),
        "frac_vmax_saturated": float(np.concatenate(sat_all).mean()),
        "frac_az_nonneg": float(np.concatenate(az_sign).mean()),
        "e_z_mm_mean": float(ez_cat.mean()), "e_z_mm_abs_mean": float(np.abs(ez_cat).mean()),
        "e_z_mm_abs_p50_p90_max": [float(np.quantile(np.abs(ez_cat), q)) for q in (0.5, 0.9, 1.0)],
        "e_z_entry_mm_mean_abs": float(np.mean(np.abs(ent_ez))),
        "per_episode_mean_abs_ez_mm_median": float(np.median(abs_ez_mean_ep)),
    }
    out["A2_rotation_channels"] = {"n_slip_steps": rot_n, "max_abs_a3_5_clean_expert": rot_max}

    # ---------------- A3: grip law and increment semantics ----------------
    max_a6_err, max_da_err, n_lim, n_amin, n_amax, n_init_bad = 0.0, 0.0, 0, 0, 0, 0
    mem_err, mem_indep_err, n_steps, delta_all = 0.0, 0.0, 0, []
    for split in ("train", "val"):
        for ep in clean["episodes"][split]:
            m = np.flatnonzero(slip_mask(ep))
            if len(m) == 0:
                continue
            fn = np.asarray(ep["fn_tot"], np.float64)[m]
            va = np.asarray(ep["raw_phys"], np.float64)[m, 12]
            bil = np.asarray(ep["bilateral"])[m]
            ra6 = np.asarray(ep["raw_actions"], np.float64)[m, 6]
            pm = np.asarray(ep["legal_pre_mem"], np.float64)[m]
            # production proposal from the stored committed memory at every step
            for k in range(len(m)):
                dl = LocalSlipDualLoop()
                dl.reset_state(fn_target=pm[k, 0], fn_filt=pm[k, 1], force_a=pm[k, 2],
                               stick_count=int(round(pm[k, 3])), slip_count=int(round(pm[k, 4])))
                st = {"fn_tot": float(fn[k]), "v_rel_h": [0.0, 0.0, va[k] * 1e-3], "v_x": 0.0, "v_y": 0.0,
                      "v_z": va[k] * 1e-3, "bilateral": bool(bil[k])}
                prop = dl.tx.propose(st)
                a6 = float(prop.meta["a"])
                da = float(prop.meta["force"]["da"])
                max_a6_err = max(max_a6_err, abs(a6 - ra6[k]))
                delta = ra6[k] - pm[k, 2]
                max_da_err = max(max_da_err, abs(delta - da) if (A_MIN < a6 < A_MAX) else 0.0)
                delta_all.append(delta)
                n_lim += int(abs(da) >= DA_MAX - 1e-9)
                n_amin += int(a6 <= A_MIN + 1e-9)
                n_amax += int(a6 >= A_MAX - 1e-9)
            # first slip step initialisation
            n_init_bad += int(abs(pm[0, 2] - A0_SLIP) > 1e-6 or abs(pm[0, 0] - FN_INIT) > 1e-6 or abs(pm[0, 1] - fn[0]) > 1e-4)
            # whole-trace analytic memory replay with the expert's own executed grip
            pre, _, _ = replay_memory(fn, va, bil, ra6)
            mem_err = max(mem_err, float(np.abs(pre - pm).max()))
            # independence of (fn_target, fn_filt, stick, slip) from the executed grip
            pre2, _, _ = replay_memory(fn, va, bil, np.clip(ra6 + 0.3, -1, 1))
            mem_indep_err = max(mem_indep_err, float(np.abs(pre2[:, [0, 1, 3, 4]] - pre[:, [0, 1, 3, 4]]).max()))
            n_steps += len(m)
    d = np.array(delta_all)
    out["A3_grip_law"] = {
        "n_slip_steps": n_steps,
        "max_abs_err_production_a6_from_pre_mem": max_a6_err,
        "max_abs_err_delta_target_vs_da_unsaturated": max_da_err,
        "delta_target_min_max": [float(d.min()), float(d.max())],
        "delta_target_mean_std": [float(d.mean()), float(d.std())],
        "frac_increment_limit_hit": n_lim / n_steps,
        "frac_a_min_sat": n_amin / n_steps, "frac_a_max_sat": n_amax / n_steps,
        "episodes_with_bad_init": n_init_bad,
        "max_abs_err_memory_replay_vs_legal_pre_mem": mem_err,
        "max_memory_dependence_on_executed_grip_except_force_a": mem_indep_err,
        "constants": {"kp": KP, "da_max": DA_MAX, "a_min": A_MIN, "a_max": A_MAX, "a0_slip": A0_SLIP,
                      "fn_init": FN_INIT},
    }
    # ---------------- A5: does the commanded vertical velocity materialise? (clean expert slip steps) ----------------
    from experiments.precision.d20_structured_feedback.common import world_vz_from_action
    cm, hv, ovh, ez_start, ez_mean, ez_end, cmd_int, hand_disp, obj_rel_travel = [], [], [], [], [], [], [], [], []
    for split in ("train", "val"):
        for ep in clean["episodes"][split]:
            m = np.flatnonzero(slip_mask(ep))
            rp = np.asarray(ep["raw_phys"], np.float64)[m]
            zr = np.asarray(ep["raw_ref"], np.float64)[m, 1]
            ra = np.asarray(ep["raw_actions"], np.float64)[m]
            if len(m) < 50:
                continue
            c = world_vz_from_action(ra[:, :3], world_up_in_hand(rp))
            h = np.diff(rp[:, 1]) / DT_S
            cm.append(c[30:-1]); hv.append(h[30:])
            ez = (zr - rp[:, 0]) * 1e3
            ez_start.append(ez[0]); ez_mean.append(np.abs(ez).mean()); ez_end.append(ez[-1])
            cmd_int.append(float(np.sum(c) * DT_S * 1e3)); hand_disp.append(float((rp[-1, 1] - rp[0, 1]) * 1e3))
            obj_rel_travel.append(float(((rp[-1, 0] - rp[-1, 1]) - (rp[0, 0] - rp[0, 1])) * 1e3))
    C, Hh = np.concatenate(cm), np.concatenate(hv)
    out["A5_command_realisation"] = {
        "n_episodes": len(ez_start), "steps_used": int(len(C)),
        "late_cmd_vz_world_mm_s_mean_abs": float(np.abs(C).mean() * 1e3),
        "late_hand_vz_mm_s_mean_abs": float(np.abs(Hh).mean() * 1e3),
        "late_slope_hand_vs_cmd": float(np.sum(C * Hh) / np.sum(C * C)),
        "late_corr_hand_vs_cmd": float(np.corrcoef(C, Hh)[0, 1]),
        "integrated_cmd_displacement_mm_mean_abs": float(np.mean(np.abs(cmd_int))),
        "realised_hand_displacement_mm_mean_abs": float(np.mean(np.abs(hand_disp))),
        "obj_minus_hand_height_change_mm_mean_abs": float(np.mean(np.abs(obj_rel_travel))),
        "ez_entry_mm_mean_abs": float(np.mean(np.abs(ez_start))), "ez_window_mean_abs_mm": float(np.mean(ez_mean)),
        "ez_end_mm_mean_abs": float(np.mean(np.abs(ez_end))),
        "frac_episodes_|ez_end|>|ez_entry|": float(np.mean(np.abs(ez_end) > np.abs(ez_start))),
    }
    # per-episode table for height-hold audit (clean expert trajectories)
    out["A4_clean_rows_cols"] = ["split", "traj", "donor", "n", "mean_abs_ez_mm", "mean_ez_mm", "ez_entry_mm",
                                 "mean_abs_hand_z_disp_mm"]
    out["A4_clean_rows"] = rows
    return out


if __name__ == "__main__":
    res = run()
    write_json(D20_OUT / "_tmp" / "part_a_static.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "A4_clean_rows"}, indent=1))
