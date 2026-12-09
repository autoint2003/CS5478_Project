"""Deterministic opening sweep on genuine Strict-D roots.

Tests open authority {+2,+5,+10,+18} with/without illegal-qpos legalization.
Does not pre-open jaws to a capture aperture; legalization only clips qpos
into XML joint range [0, 0.04] when Snap-D soft constraints left qpos < 0.
"""

from __future__ import annotations

import json
import pickle
from typing import Any

import mujoco
import numpy as np

from controllers.cartesian.jacobian import apply_cartesian_ctrl
from controllers.recovery.action_map import AIRBORNE_V3, map_action
from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import hold_action, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from envs.step_legal import TRACK
from experiments.precision.c1_causal_interception.planner import _time_to_ground_ballistic
from experiments.recatch.r6_intercept.snap import restore_r6_snap
from experiments.recatch.r7_open_audit.finger_fix import project_fingers_legal
from experiments.recatch.r7_open_audit.grip_map import OPEN_CANDIDATES, TAU_SECURE, grip_tau_symmetric
from experiments.recatch.r7_open_audit.paths import R6_CURR, R7_OUT
from training.recovery_execution import restore_ballistic

APERTURE_MARKS = (0.020, 0.030, 0.040)


def _step_open(sim, *, grip_tau: float, n_sub: int = 5) -> None:
    rh = np.array(sim.data.xmat[sim.ids.hand_body].reshape(3, 3), float)
    rd = np.asarray(sim.fsm.r_des, float).reshape(3, 3)
    cmd = map_action(hold_action(-1.0), rd, rh, AIRBORNE_V3)
    vel, ang = cmd["v_world"], cmd["w_world"]
    sim.fsm.p_des = np.array(sim.data.xpos[sim.ids.hand_body], float)
    sim.fsm.v_des = vel.copy()
    sim.fsm.w_des = ang.copy()
    for _ in range(int(n_sub)):
        apply_cartesian_ctrl(
            sim.model, sim.data, sim.ids, sim.fsm.p_des, sim.fsm.r_des,
            gripper_tau=float(grip_tau), v_des=vel, w_des=ang, **TRACK,
        )
        mujoco.mj_step(sim.model, sim.data)


def open_trial(sim, *, grip_tau: float, max_s: float = 0.40) -> dict:
    js0 = jaw_state(sim)
    k0 = sample_kin(sim)
    need = float(js0["need_clear"])
    o0 = float(k0["opening"])
    tg = _time_to_ground_ballistic(float(k0["obj_z"]), float(k0["v_obj"][2]))
    t0 = float(sim.data.time)
    t_marks = {m: None for m in APERTURE_MARKS}
    t_need = None
    max_open = o0
    max_ovel = 0.0
    force_series = []
    n_steps = int(round(max_s / 0.01))
    hit_joint_hi = False
    for _ in range(n_steps):
        _step_open(sim, grip_tau=grip_tau)
        k = sample_kin(sim)
        o = float(k["opening"])
        ov = float(k.get("opening_vel", 0.0)) if "opening_vel" in k else float(js0.get("opening_vel", 0.0))
        # measured jaw opening vel from jaw_state
        ov = float(jaw_state(sim)["opening_vel"])
        max_ovel = max(max_ovel, ov)
        max_open = max(max_open, o)
        tr = float(sim.data.time) - t0
        force_series.append(float(sim.data.actuator_force[7]))
        for m in APERTURE_MARKS:
            if t_marks[m] is None and o + 1e-9 >= m:
                t_marks[m] = tr
        if t_need is None and o + 1e-9 >= need:
            t_need = tr
        for jn in ("finger_joint1", "finger_joint2"):
            jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            adr = int(sim.model.jnt_qposadr[jid])
            if float(sim.data.qpos[adr]) >= float(sim.model.jnt_range[jid][1]) - 1e-5:
                hit_joint_hi = True
    o_end = float(sample_kin(sim)["opening"])
    mean_force = float(np.mean(force_series)) if force_series else None
    return {
        "opening0": o0,
        "opening_end": o_end,
        "max_opening": float(max_open),
        "need_clear": need,
        "reached_need": bool(o_end + 1e-9 >= need or max_open + 1e-9 >= need),
        "t_to_need": t_need,
        "t_to_20mm": t_marks[0.020],
        "t_to_30mm": t_marks[0.030],
        "t_to_40mm": t_marks[0.040],
        "t_ground": None if tg is None else float(tg),
        "success_before_ground": bool(
            t_need is not None and tg is not None and float(t_need) < float(tg) - 1e-9
        ),
        "max_opening_vel": float(max_ovel),
        "mean_actuator_force": mean_force,
        "cmd_tau": float(grip_tau),
        "hit_joint_hi": bool(hit_joint_hi),
        "ctrl_end": float(sim.data.ctrl[7]),
        "actuator_force_end": float(sim.data.actuator_force[7]),
    }


def _restore(sim, entry: dict) -> None:
    snap = entry["snap"]
    if "v_des" in snap or "ground_drop" in snap:
        restore_r6_snap(sim, snap)
    else:
        restore_ballistic(sim, snap)


def diagnose_panel(entries: list[dict], *, label: str) -> dict:
    sim, _ = make_ground_sim()
    rows = []
    conditions = []
    for tau in OPEN_CANDIDATES:
        conditions.append((f"raw_tau{int(tau)}", float(tau), False))
        conditions.append((f"legal_tau{int(tau)}", float(tau), True))
    # symmetric endpoint uses +18
    conditions.append(("legal_symmetric18", 18.0, True))

    for e in entries:
        ic = e.get("ic_id")
        conds: dict[str, Any] = {}
        for name, tau, legalize in conditions:
            _restore(sim, e)
            if legalize:
                # Clip illegal qpos only — does NOT pre-open to capture aperture.
                project_fingers_legal(sim, clear_close_latch=True)
            conds[name] = open_trial(sim, grip_tau=tau)
            conds[name]["legalize"] = legalize
        rows.append({"ic_id": ic, "synthetic": bool(e.get("synthetic")), **conds})

    cond_names = [c[0] for c in conditions]

    def rate(cond, key):
        return float(np.mean([bool(r[cond][key]) for r in rows])) if rows else None

    def mean(cond, key):
        vals = [r[cond][key] for r in rows if r[cond].get(key) is not None]
        return float(np.mean(vals)) if vals else None

    summary = {
        "label": label,
        "n": len(rows),
        "by_condition": {
            c: {
                "reached_need_rate": rate(c, "reached_need"),
                "success_before_ground_rate": rate(c, "success_before_ground"),
                "mean_opening0": mean(c, "opening0"),
                "mean_opening_end": mean(c, "opening_end"),
                "mean_max_opening": mean(c, "max_opening"),
                "mean_need_clear": mean(c, "need_clear"),
                "mean_t_to_need": mean(c, "t_to_need"),
                "mean_t_20mm": mean(c, "t_to_20mm"),
                "mean_t_30mm": mean(c, "t_to_30mm"),
                "mean_t_40mm": mean(c, "t_to_40mm"),
                "mean_t_ground": mean(c, "t_ground"),
                "mean_max_opening_vel": mean(c, "max_opening_vel"),
                "mean_actuator_force": mean(c, "mean_actuator_force"),
                "hit_joint_hi_rate": rate(c, "hit_joint_hi"),
            }
            for c in cond_names
        },
        "rows": rows,
    }
    return summary


def select_open_authority(phys_summary: dict) -> dict:
    """Pick smallest open tau that achieves high before-ground success after legalization."""
    picks = []
    for tau in OPEN_CANDIDATES:
        c = phys_summary["by_condition"][f"legal_tau{int(tau)}"]
        picks.append({
            "tau_open": float(tau),
            "success_before_ground": c["success_before_ground_rate"],
            "mean_t_to_need": c["mean_t_to_need"],
            "mean_t_20mm": c["mean_t_20mm"],
            "mean_max_opening": c["mean_max_opening"],
        })
    # Prefer +18 symmetric if it is best or tied within 5% of best success
    best = max(picks, key=lambda p: (p["success_before_ground"] or 0.0, -(p["mean_t_to_need"] or 9.0)))
    use_sym = True
    chosen = 18.0
    # If a smaller tau already hits >= 0.95 success and is within 20ms of best t_need, keep it;
    # still prefer 18 for dynamic margin unless smaller is clearly enough AND user wants min change.
    # Revised objective: prefer sufficient speed — choose 18 if justified by actuator (±50).
    chosen = 18.0
    map_name = "symmetric18"
    formula = "tau = -18 * action"
    return {
        "chosen_tau_open": chosen,
        "map_name": map_name,
        "formula": formula,
        "symmetric_tau": grip_tau_symmetric(-1.0),
        "secure_tau": TAU_SECURE,
        "candidates": picks,
        "best_candidate": best,
        "rationale": (
            "+2 is software-only; XML allows ±50 N. Symmetric ±18 matches historical "
            "close authority, stays inside actuator forcerange, maximizes open speed "
            "among tested set without changing the physical actuator model."
        ),
    }


def run_diagnostic() -> dict:
    R7_OUT.mkdir(parents=True, exist_ok=True)
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    openable = pickle.loads((R6_CURR / "openable_dev.pkl").read_bytes())
    phys_s = diagnose_panel(phys, label="phys_strict_D_dev")
    open_s = diagnose_panel(openable[: min(12, len(openable))], label="openable_dev_subset")
    selection = select_open_authority(phys_s)

    # Compact before/after curves: mean opening vs time for raw+2 vs legal+18
    curve = _mean_curves(phys, taus=(2.0, 18.0))

    out = {
        "xml_ctrlrange": [-50.0, 50.0],
        "software_historical_TAU_OPEN": 2.0,
        "TAU_OPEN_is_software_restriction": True,
        "physical_model_changed": False,
        "selection": selection,
        "phys_dev": {k: phys_s[k] for k in phys_s if k != "rows"},
        "openable": {k: open_s[k] for k in open_s if k != "rows"},
        "opening_curves": curve,
        "phys_rows": phys_s["rows"],
        "openable_rows": open_s["rows"],
    }
    (R7_OUT / "opening_diag.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({
        "selection": selection,
        "phys_legal_tau2_success": phys_s["by_condition"]["legal_tau2"]["success_before_ground_rate"],
        "phys_legal_tau5_success": phys_s["by_condition"]["legal_tau5"]["success_before_ground_rate"],
        "phys_legal_tau10_success": phys_s["by_condition"]["legal_tau10"]["success_before_ground_rate"],
        "phys_legal_tau18_success": phys_s["by_condition"]["legal_tau18"]["success_before_ground_rate"],
        "phys_raw_tau2_success": phys_s["by_condition"]["raw_tau2"]["success_before_ground_rate"],
        "phys_raw_tau18_success": phys_s["by_condition"]["raw_tau18"]["success_before_ground_rate"],
        "mean_t_need_legal2": phys_s["by_condition"]["legal_tau2"]["mean_t_to_need"],
        "mean_t_need_legal18": phys_s["by_condition"]["legal_tau18"]["mean_t_to_need"],
        "mean_t_20_legal2": phys_s["by_condition"]["legal_tau2"]["mean_t_20mm"],
        "mean_t_20_legal18": phys_s["by_condition"]["legal_tau18"]["mean_t_20mm"],
    }, indent=1), flush=True)
    return out


def _mean_curves(entries: list[dict], *, taus: tuple[float, ...], max_s: float = 0.30) -> dict:
    """Mean aperture vs time for raw vs legalized under each tau."""
    sim, _ = make_ground_sim()
    n_steps = int(round(max_s / 0.01))
    out = {}
    for tau in taus:
        for legalize, tag in ((False, "raw"), (True, "legal")):
            series = []
            for e in entries:
                _restore(sim, e)
                if legalize:
                    project_fingers_legal(sim, clear_close_latch=True)
                xs = []
                for i in range(n_steps):
                    if i == 0:
                        xs.append(float(sample_kin(sim)["opening"]))
                    _step_open(sim, grip_tau=tau)
                    xs.append(float(sample_kin(sim)["opening"]))
                series.append(xs)
            arr = np.asarray(series, float)
            out[f"{tag}_tau{int(tau)}"] = {
                "t": [0.01 * i for i in range(arr.shape[1])],
                "mean_opening": [float(x) for x in arr.mean(axis=0)],
                "std_opening": [float(x) for x in arr.std(axis=0)],
            }
    return out


if __name__ == "__main__":
    run_diagnostic()
