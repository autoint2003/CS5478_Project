"""D17 Category 1 (Physical Observations), Category 2 (Latched References),
and Category 3 (Dynamic Controller Memory for Part F diagnostic only).

Category 1 (D_phys = 31, unclipped, train-standardized):
  [0]     obj_z                  (m, privileged sim: unclipped object world height)
  [1]     hand_z                 (m, realistic FK: replaces clipped obs[24]>=0.65m)
  [2:4]   fn_L, fn_R             (N, realistic tactile: replaces clipped obs[10:12]>=20N)
  [4:6]   ft_L, ft_R             (N, contact tangential friction magnitude per finger)
  [6:10]  Fn_z_L, Fn_z_R, Ft_z_L, Ft_z_R (N, privileged sim world-Z support & friction)
  [10:13] v_rel_h_mm_s           (mm/s, privileged sim hi-res relative slip; [12]==v_along)
  [13:16] e_signed_mm            (mm, privileged sim zero-centered [dx, dy, dz])
  [16:19] w_rel_h                (rad/s, privileged sim hi-res relative angular vel)
  [19:22] hand_x_w               (unit, realistic FK Rh[:, 0], restores world yaw)
  [22:25] u_open_w               (unit, realistic FK Rh @ U_OPEN_HAND)
  [25:28] u_obj_w                (unit, privileged sim Ro @ U_TGT)
  [28:31] rdes_diff              (rad, realistic FSM proprio rotvec(Rh.T @ sim.fsm.r_des))

Category 2 (D_ref = 19, causally latched production references, zero-masked when invalid):
  [0]     z_ref_valid            ({0, 1})
  [1]     z_ref_norm             (train-standardized z_ref when valid else 0)
  [2]     up_ref_valid           ({0, 1}: 1 from pre_slip_hold through return_DOWN, 0 elsewhere)
  [3:6]   up_axis_w              (unit world axis latched at to_UP completion, 0 if invalid)
  [6]     up_sign                ({-1, +1} latched at to_UP completion, 0 if invalid)
  [7]     active_rot_valid       ({0, 1}: 1 during fixed-axis tilt blocks to_UP / return_DOWN)
  [8:11]  active_axis_w          (unit world axis of active fixed-axis tilt block, 0 if invalid)
  [11]    active_sign            ({-1, +1} sign of active fixed-axis tilt block, 0 if invalid)
  [12]    target_dir_valid       ({0, 1}: 1 during tilt toward UP/DOWN)
  [13:16] target_dir_w           (UP=[0,0,1] or DOWN=[0,0,-1], 0 if invalid)
  [16]    slip_ref_valid         ({0, 1}: 1 during slip_dualloop / slip_nudge)
  [17]    slip_axis_tol_norm     (train-standardized causal slip axis_tol_mm when valid else 0)
  [18]    slip_v_target_mm_s     (-1.0 in slip_dualloop, -0.7 in slip_nudge, 0 if invalid)

Category 3 (D_mem = 9, dynamic controller memory — EXCLUDED from Arms A-D, Part F only):
  [0] fb_ctrl_type (0=open/tilt, 1=HoldModeGrip, 2=DualLoop, 3=ForceP)
  [1] fn_target (N)
  [2] fn_filt (N)
  [3] force_a ([-1, 1])
  [4] stick_count
  [5] slip_count
  [6] braking_latched ({0, 1})
  [7] omega_closing (rad/s)
  [8] ang_err_deg (deg)
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from data_generation.oracles.precision.mechanics.dual_loop import (
    DualLoopController,
    ForcePController,
    contact_forces,
    sample_state,
)
from data_generation.oracles.precision.mechanics.finger_surface import (
    support_force_decomposition,
)
from data_generation.oracles.precision.mechanics.finger_vertical import U_OPEN_HAND
from data_generation.oracles.precision.mechanics.reverse_rotation import HoldModeGrip
from envs.outcomes.physical_recovery import physical_pack
from evaluation.grasp_geometry import hand_R
from evaluation.success_criteria import P_TGT, U_TGT

D_OBS_BASE = 39
D_PREV = 7
D_PHYS = 31
D_REF = 19
D_MEM = 9

PHYS_NAMES = (
    "obj_z",
    "hand_z",
    "fn_L",
    "fn_R",
    "ft_L",
    "ft_R",
    "Fn_z_L",
    "Fn_z_R",
    "Ft_z_L",
    "Ft_z_R",
    "v_rel_hx_mm_s",
    "v_rel_hy_mm_s",
    "v_rel_hz_mm_s",
    "dx_mm",
    "dy_mm",
    "dz_mm",
    "w_rel_hx",
    "w_rel_hy",
    "w_rel_hz",
    "hand_x_wx",
    "hand_x_wy",
    "hand_x_wz",
    "u_open_wx",
    "u_open_wy",
    "u_open_wz",
    "u_obj_wx",
    "u_obj_wy",
    "u_obj_wz",
    "rdes_diff_x",
    "rdes_diff_y",
    "rdes_diff_z",
)
assert len(PHYS_NAMES) == D_PHYS

PHYS_PROVENANCE = {
    "obj_z": "privileged_sim",
    "hand_z": "realistic_fk",
    "fn_L": "realistic_tactile",
    "fn_R": "realistic_tactile",
    "ft_L": "contact_tangential",
    "ft_R": "contact_tangential",
    "Fn_z_L": "privileged_sim_contact_decomp",
    "Fn_z_R": "privileged_sim_contact_decomp",
    "Ft_z_L": "privileged_sim_contact_decomp",
    "Ft_z_R": "privileged_sim_contact_decomp",
    "v_rel_h_mm_s": "privileged_sim_hi_res",
    "e_signed_mm": "privileged_sim_hi_res",
    "w_rel_h": "privileged_sim_hi_res",
    "hand_x_w": "realistic_fk",
    "u_open_w": "realistic_fk",
    "u_obj_w": "privileged_sim",
    "rdes_diff": "realistic_fsm_command_proprio",
}

REF_NAMES = (
    "z_ref_valid",
    "z_ref_norm",
    "up_ref_valid",
    "up_axis_wx",
    "up_axis_wy",
    "up_axis_wz",
    "up_sign",
    "active_rot_valid",
    "active_axis_wx",
    "active_axis_wy",
    "active_axis_wz",
    "active_sign",
    "target_dir_valid",
    "target_dir_wx",
    "target_dir_wy",
    "target_dir_wz",
    "slip_ref_valid",
    "slip_axis_tol_norm",
    "slip_v_target_mm_s",
)
assert len(REF_NAMES) == D_REF

MEM_NAMES = (
    "fb_ctrl_type",
    "fn_target",
    "fn_filt",
    "force_a",
    "stick_count",
    "slip_count",
    "braking_latched",
    "omega_closing",
    "ang_err_deg",
)
assert len(MEM_NAMES) == D_MEM


def _unit3(v: Any) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return a / n


def extract_raw_phys(sim) -> np.ndarray:
    """Compute unclipped 31-D Category 1 physical observation vector at current sim state."""
    pack = physical_pack(sim)
    cf = contact_forces(sim)
    sup = support_force_decomposition(sim)
    st = sample_state(sim)

    ph = np.asarray(sim.data.xpos[sim.ids.hand_body], dtype=np.float64).copy()
    po = np.asarray(sim.data.xpos[sim.ids.object_body], dtype=np.float64).copy()
    Rh = np.asarray(hand_R(sim), dtype=np.float64).copy().reshape(3, 3)
    Ro = np.asarray(sim.data.xmat[sim.ids.object_body], dtype=np.float64).copy().reshape(3, 3)
    Rd = np.asarray(sim.fsm.r_des, dtype=np.float64).copy().reshape(3, 3)

    # Orthonormalize slightly to avoid SVD noise in Rotation.from_matrix
    dR = Rh.T @ Rd
    u, _, vt = np.linalg.svd(dR)
    dR = u @ vt
    if np.linalg.det(dR) < 0:
        u[:, -1] *= -1.0
        dR = u @ vt
    rdes_diff = Rotation.from_matrix(dR).as_rotvec()

    u_open_w = _unit3(Rh @ np.asarray(U_OPEN_HAND, dtype=np.float64))
    hand_x_w = _unit3(Rh[:, 0])
    u_obj_w = _unit3(Ro @ np.asarray(U_TGT, dtype=np.float64))

    v_rel_mm_s = np.asarray(st["v_rel_h"], dtype=np.float64) * 1000.0
    e_signed_mm = np.asarray(st["e_signed_mm"], dtype=np.float64)
    w_rel = np.asarray(pack["w_rel_h"], dtype=np.float64)

    out = np.empty(D_PHYS, dtype=np.float32)
    out[0] = float(po[2])
    out[1] = float(ph[2])
    out[2] = float(cf["fn_L"])
    out[3] = float(cf["fn_R"])
    out[4] = float(cf["ft_L"])
    out[5] = float(cf["ft_R"])
    out[6] = float(sup["sides"]["L"]["Fn_z_normal"])
    out[7] = float(sup["sides"]["R"]["Fn_z_normal"])
    out[8] = float(sup["sides"]["L"]["Ft_z_friction"])
    out[9] = float(sup["sides"]["R"]["Ft_z_friction"])
    out[10:13] = v_rel_mm_s.astype(np.float32)
    out[13:16] = e_signed_mm.astype(np.float32)
    out[16:19] = w_rel.astype(np.float32)
    out[19:22] = hand_x_w.astype(np.float32)
    out[22:25] = u_open_w.astype(np.float32)
    out[25:28] = u_obj_w.astype(np.float32)
    out[28:31] = rdes_diff.astype(np.float32)
    return out


def extract_causal_refs_and_mem_from_stack(subphase: str) -> tuple[dict[str, Any], np.ndarray]:
    """Inspect live call stack inside step_legal to extract causal Category 2 references
    and Category 3 dynamic controller memory. Never reads future frames.
    """
    frames: dict[str, Any] = {}
    f = sys._getframe(2)
    for _ in range(55):
        if f is None:
            break
        fn = f.f_code.co_name
        if fn not in frames:
            frames[fn] = f.f_locals
        if fn == "run_precision":
            break
        f = f.f_back

    dz_loc = frames.get("correct_dz_inward")
    if dz_loc is None:
        # Outside CORRECT_DZ_INWARD: return empty placeholders
        ref_raw = {
            "z_ref_valid": 0.0,
            "z_ref": 0.0,
            "up_ref_valid": 0.0,
            "up_axis_w": [0.0, 0.0, 0.0],
            "up_sign": 0.0,
            "active_rot_valid": 0.0,
            "active_axis_w": [0.0, 0.0, 0.0],
            "active_sign": 0.0,
            "target_dir_valid": 0.0,
            "target_dir_w": [0.0, 0.0, 0.0],
            "slip_ref_valid": 0.0,
            "slip_axis_tol_mm": 0.0,
            "slip_v_target_mm_s": 0.0,
        }
        return ref_raw, np.zeros(D_MEM, dtype=np.float32)

    # 1) z_ref (active height target used by _height_hold_v_hand)
    z_ref_valid = 1.0
    z_ref_val = 0.0
    if "run_fixed_axis_tilt" in frames:
        loc = frames["run_fixed_axis_tilt"]
        z_ref_val = float(loc.get("z_tgt") if "z_tgt" in loc else loc.get("z_cmd", 0.0))
    elif "run_tilt_phase" in frames:
        z_ref_val = float(frames["run_tilt_phase"].get("z_ref", 0.0))
    elif "run_roll_phase" in frames:
        z_ref_val = float(frames["run_roll_phase"].get("z_ref", 0.0))
    elif "_prep_support_for_flip" in frames:
        loc = frames["_prep_support_for_flip"]
        z_ref_val = float(loc.get("z0", 0.0)) + 0.06
    elif "restore_fingertips_down" in frames:
        loc = frames["restore_fingertips_down"]
        if "run_tilt_phase" in frames:
            z_ref_val = float(frames["run_tilt_phase"].get("z_ref", 0.0))
        else:
            z_ref_val = float(loc.get("z_lift", 0.0))
    elif "run_goal_aware_axial_slip" in frames:
        z_ref_val = float(frames["run_goal_aware_axial_slip"].get("z_ref", 0.0))
    elif "settle_hold" in frames:
        z_ref_val = float(frames["settle_hold"].get("z_ref", 0.0))
    elif dz_loc.get("z_ref") is not None:
        z_ref_val = float(dz_loc["z_ref"])
    else:
        z_ref_valid = 0.0

    # 2) up_axis_w & up_sign latched at to_UP completion; invalidated at exit_settle
    up_ax_raw = dz_loc.get("up_axis_w")
    up_sg_raw = dz_loc.get("up_sign")
    if up_ax_raw is not None and up_sg_raw is not None and subphase != "dzIn_exit_settle":
        up_ref_valid = 1.0
        up_axis_w = _unit3(up_ax_raw).tolist()
        up_sign = float(np.sign(float(up_sg_raw))) if abs(float(up_sg_raw)) > 0 else 0.0
    else:
        up_ref_valid = 0.0
        up_axis_w = [0.0, 0.0, 0.0]
        up_sign = 0.0

    # 3) active fixed-axis tilt reference & target_dir_w
    active_rot_valid = 0.0
    active_axis_w = [0.0, 0.0, 0.0]
    active_sign = 0.0
    target_dir_valid = 0.0
    target_dir_w = [0.0, 0.0, 0.0]

    if "run_fixed_axis_tilt" in frames:
        loc = frames["run_fixed_axis_tilt"]
        if loc.get("axis0") is not None and loc.get("sign") is not None:
            active_rot_valid = 1.0
            active_axis_w = _unit3(loc["axis0"]).tolist()
            active_sign = float(np.sign(float(loc["sign"])))
        if loc.get("t") is not None:
            target_dir_valid = 1.0
            target_dir_w = _unit3(loc["t"]).tolist()
        elif loc.get("target_dir_w") is not None:
            target_dir_valid = 1.0
            target_dir_w = _unit3(loc["target_dir_w"]).tolist()
    elif "run_tilt_phase" in frames:
        loc = frames["run_tilt_phase"]
        if loc.get("target_dir_w") is not None:
            target_dir_valid = 1.0
            target_dir_w = _unit3(loc["target_dir_w"]).tolist()
    elif subphase == "dzIn_shallow_s1_tip":
        target_dir_valid = 1.0
        target_dir_w = [0.0, 0.0, 1.0]
    elif subphase == "dzIn_return_DOWN_restore":
        target_dir_valid = 1.0
        target_dir_w = [0.0, 0.0, -1.0]

    # 4) slip goal references (causal from slip_dualloop entry err0 & goal)
    slip_ref_valid = 0.0
    slip_axis_tol_mm = 0.0
    slip_v_target_mm_s = 0.0
    if "run_goal_aware_axial_slip" in frames and subphase in ("dzIn_slip_dualloop", "dzIn_slip_nudge"):
        loc = frames["run_goal_aware_axial_slip"]
        goal = loc.get("goal")
        slip_ref_valid = 1.0
        if goal is not None and getattr(goal, "axis_tol_mm", None) is not None:
            slip_axis_tol_mm = float(goal.axis_tol_mm)
        else:
            err0 = loc.get("err0") or {}
            e0 = np.asarray(err0.get("e_signed_mm") or [0.0, 0.0, 0.0], dtype=np.float64)
            bsq = 12.0 * 12.0 - float(e0[0]) ** 2 - float(e0[1]) ** 2
            slip_axis_tol_mm = float(np.clip(np.sqrt(max(bsq, 0.0)) if bsq > 0 else 3.0, 3.0, 8.0))
        vx_t = float(loc.get("vx_target", -0.001))
        if subphase == "dzIn_slip_nudge":
            vx_t *= 0.7
        slip_v_target_mm_s = vx_t * 1000.0

    ref_raw = {
        "z_ref_valid": float(z_ref_valid),
        "z_ref": float(z_ref_val),
        "up_ref_valid": float(up_ref_valid),
        "up_axis_w": [float(x) for x in up_axis_w],
        "up_sign": float(up_sign),
        "active_rot_valid": float(active_rot_valid),
        "active_axis_w": [float(x) for x in active_axis_w],
        "active_sign": float(active_sign),
        "target_dir_valid": float(target_dir_valid),
        "target_dir_w": [float(x) for x in target_dir_w],
        "slip_ref_valid": float(slip_ref_valid),
        "slip_axis_tol_mm": float(slip_axis_tol_mm),
        "slip_v_target_mm_s": float(slip_v_target_mm_s),
    }

    # Category 3 dynamic memory (Part F diagnostic only!)
    mem = np.zeros(D_MEM, dtype=np.float32)
    # Check inner-loop controller priority matching on_policy_recorder.py
    if "run_goal_aware_axial_slip" in frames:
        loc = frames["run_goal_aware_axial_slip"]
        if "ctl2" in loc and isinstance(loc.get("ctl2"), DualLoopController) and loc.get("nudged"):
            c = loc["ctl2"]
            mem[0] = 2.0
            mem[1] = float(c.slip.fn_target)
            mem[2] = float(c.force.fn_filt)
            mem[3] = float(c.force.a)
            mem[4] = float(c.slip.stick_count)
            mem[5] = float(c.slip.slip_count)
        elif "hold" in loc and isinstance(loc.get("hold"), HoldModeGrip):
            c = loc["hold"]
            mem[0] = 1.0
            mem[1] = float(c._fn_tgt)
            mem[2] = float(c.ctl.fn_filt)
            mem[3] = float(c.ctl.a)
        elif "ctl_b" in loc and isinstance(loc.get("ctl_b"), ForcePController):
            c = loc["ctl_b"]
            mem[0] = 3.0
            mem[1] = 14.0
            mem[2] = float(c.fn_filt)
            mem[3] = float(c.a)
        elif "ctl" in loc and isinstance(loc.get("ctl"), DualLoopController):
            c = loc["ctl"]
            mem[0] = 2.0
            mem[1] = float(c.slip.fn_target)
            mem[2] = float(c.force.fn_filt)
            mem[3] = float(c.force.a)
            mem[4] = float(c.slip.stick_count)
            mem[5] = float(c.slip.slip_count)
    else:
        for fn_name in ("run_fixed_axis_tilt", "run_tilt_phase", "run_roll_phase", "settle_hold", "_prep_support_for_flip", "correct_dz_inward"):
            loc = frames.get(fn_name)
            if loc and "hold" in loc and isinstance(loc.get("hold"), HoldModeGrip):
                c = loc["hold"]
                mem[0] = 1.0
                mem[1] = float(c._fn_tgt)
                mem[2] = float(c.ctl.fn_filt)
                mem[3] = float(c.ctl.a)
                break

    if "run_fixed_axis_tilt" in frames:
        loc = frames["run_fixed_axis_tilt"]
        mem[6] = 1.0 if bool(loc.get("braking_latched", False)) else 0.0
        mem[7] = float(loc.get("omega_closing", 0.0) or 0.0)
        mem[8] = float(loc.get("ang", 0.0) or 0.0)
    elif "run_tilt_phase" in frames:
        loc = frames["run_tilt_phase"]
        mem[8] = float(loc.get("ang_err", 0.0) or 0.0)

    return ref_raw, mem


def pack_raw_ref_dict_to_array(ref_raw: dict[str, Any]) -> np.ndarray:
    """Pack raw scalar/vector reference dict into unnormalized 19-D array."""
    out = np.zeros(D_REF, dtype=np.float32)
    out[0] = float(ref_raw["z_ref_valid"])
    out[1] = float(ref_raw["z_ref"]) if out[0] > 0.5 else 0.0
    out[2] = float(ref_raw["up_ref_valid"])
    if out[2] > 0.5:
        out[3:6] = np.asarray(ref_raw["up_axis_w"], dtype=np.float32)
        out[6] = float(ref_raw["up_sign"])
    out[7] = float(ref_raw["active_rot_valid"])
    if out[7] > 0.5:
        out[8:11] = np.asarray(ref_raw["active_axis_w"], dtype=np.float32)
        out[11] = float(ref_raw["active_sign"])
    out[12] = float(ref_raw["target_dir_valid"])
    if out[12] > 0.5:
        out[13:16] = np.asarray(ref_raw["target_dir_w"], dtype=np.float32)
    out[16] = float(ref_raw["slip_ref_valid"])
    if out[16] > 0.5:
        out[17] = float(ref_raw["slip_axis_tol_mm"])
        out[18] = float(ref_raw["slip_v_target_mm_s"])
    return out


def compute_train_norm_stats(
    phys_list: list[np.ndarray],
    ref_raw_list: list[np.ndarray],
) -> dict[str, Any]:
    """Compute fixed normalization stats EXCLUSIVELY from training episodes."""
    phys_all = np.concatenate(phys_list, axis=0).astype(np.float64)
    phys_mean = phys_all.mean(axis=0)
    phys_std = np.maximum(phys_all.std(axis=0), 1e-6)

    ref_all = np.concatenate(ref_raw_list, axis=0).astype(np.float64)
    zv = ref_all[:, 0] > 0.5
    zref_vals = ref_all[zv, 1]
    zref_mean = float(zref_vals.mean())
    zref_std = float(max(zref_vals.std(), 1e-6))

    sv = ref_all[:, 16] > 0.5
    tol_vals = ref_all[sv, 17]
    tol_mean = float(tol_vals.mean())
    tol_std = float(max(tol_vals.std(), 1e-6))

    return {
        "phys_mean": phys_mean.astype(np.float32).tolist(),
        "phys_std": phys_std.astype(np.float32).tolist(),
        "z_ref_mean": zref_mean,
        "z_ref_std": zref_std,
        "slip_tol_mean": tol_mean,
        "slip_tol_std": tol_std,
        "n_train_steps": int(len(phys_all)),
        "n_zref_valid_train": int(zv.sum()),
        "n_slip_valid_train": int(sv.sum()),
    }


def normalize_phys(raw_phys: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    mu = np.asarray(stats["phys_mean"], dtype=np.float32)
    sd = np.asarray(stats["phys_std"], dtype=np.float32)
    return ((np.asarray(raw_phys, dtype=np.float32) - mu) / sd).astype(np.float32)


def normalize_ref(raw_ref: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(raw_ref, dtype=np.float32).copy()
    z_m = arr[..., 0] > 0.5
    arr[..., 1] = np.where(
        z_m,
        (arr[..., 1] - float(stats["z_ref_mean"])) / float(stats["z_ref_std"]),
        0.0,
    )
    s_m = arr[..., 16] > 0.5
    arr[..., 17] = np.where(
        s_m,
        (arr[..., 17] - float(stats["slip_tol_mean"])) / float(stats["slip_tol_std"]),
        0.0,
    )
    return arr.astype(np.float32)
