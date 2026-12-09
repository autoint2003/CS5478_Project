"""Matched opening ablation on 23 Strict-D roots: restore vs latch vs open authority."""

from __future__ import annotations

import json
import pickle
from typing import Any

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
from experiments.recatch.r8_extend.paths import R6_CURR, R8_OUT
import mujoco


def _step_open(sim, grip_tau: float, n_sub: int = 5) -> None:
    rh = np.array(sim.data.xmat[sim.ids.hand_body].reshape(3, 3), float)
    rd = np.asarray(sim.fsm.r_des, float).reshape(3, 3)
    cmd = map_action(hold_action(-1.0), rd, rh, AIRBORNE_V3)
    vel, ang = cmd["v_world"], cmd["w_world"]
    sim.fsm.p_des = np.array(sim.data.xpos[sim.ids.hand_body], float)
    for _ in range(int(n_sub)):
        apply_cartesian_ctrl(
            sim.model, sim.data, sim.ids, sim.fsm.p_des, sim.fsm.r_des,
            gripper_tau=float(grip_tau), v_des=vel, w_des=ang, **TRACK,
        )
        mujoco.mj_step(sim.model, sim.data)


def _trial(sim, *, grip_tau: float, max_s: float = 0.30) -> dict:
    k0 = sample_kin(sim)
    js0 = jaw_state(sim)
    need = float(js0["need_clear"])
    o0 = float(k0["opening"])
    tg = _time_to_ground_ballistic(float(k0["obj_z"]), float(k0["v_obj"][2]))
    t0 = float(sim.data.time)
    t20 = t_need = None
    max_o = o0
    max_vel = 0.0
    forces = []
    for _ in range(int(round(max_s / 0.01))):
        _step_open(sim, grip_tau)
        o = float(sample_kin(sim)["opening"])
        ov = float(jaw_state(sim)["opening_vel"])
        max_o = max(max_o, o)
        max_vel = max(max_vel, ov)
        forces.append(float(sim.data.actuator_force[7]))
        tr = float(sim.data.time) - t0
        if t20 is None and o >= 0.02:
            t20 = tr
        if t_need is None and o + 1e-9 >= need:
            t_need = tr
    return {
        "opening0": o0,
        "opening_end": float(sample_kin(sim)["opening"]),
        "max_opening": float(max_o),
        "need_clear": need,
        "t_to_20mm": t20,
        "t_to_need": t_need,
        "t_ground": None if tg is None else float(tg),
        "success_before_ground": bool(t_need is not None and tg is not None and t_need < tg),
        "max_opening_vel": float(max_vel),
        "mean_actuator_force": float(np.mean(forces)) if forces else None,
        "cmd_tau": float(grip_tau),
    }


def run_ablation() -> dict:
    R8_OUT.mkdir(parents=True, exist_ok=True)
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    sim, _ = make_ground_sim()

    # Conditions: (name, tau, clip_qpos, clear_latch)
    conds = [
        ("orig_tau2", 2.0, False, False),
        ("orig_tau18", 18.0, False, False),
        ("orig_latchclear_tau18", 18.0, False, True),
        ("clip_tau2", 2.0, True, False),
        ("clip_tau18", 18.0, True, False),
        ("clip_latch_tau18", 18.0, True, True),
    ]
    rows = []
    for e in phys:
        block: dict[str, Any] = {"ic_id": e.get("ic_id")}
        for name, tau, clip, latch in conds:
            restore_r6_snap(sim, e["snap"])
            if clip or latch:
                project_fingers_legal(sim, clear_close_latch=latch)
                if clip is False and latch:
                    # latch-only: restore again then only clear ctrl
                    restore_r6_snap(sim, e["snap"])
                    if sim.data.ctrl.size > 7 and float(sim.data.ctrl[7]) < 0:
                        sim.data.ctrl[7] = 0.0
            block[name] = _trial(sim, grip_tau=tau)
            block[name]["clip"] = clip
            block[name]["latch_clear"] = latch
        rows.append(block)

    def rate(name, key):
        return float(np.mean([bool(r[name][key]) for r in rows]))

    def mean(name, key):
        vals = [r[name][key] for r in rows if r[name].get(key) is not None]
        return float(np.mean(vals)) if vals else None

    summary = {
        c[0]: {
            "success_before_ground": rate(c[0], "success_before_ground"),
            "mean_opening0": mean(c[0], "opening0"),
            "mean_max_opening": mean(c[0], "max_opening"),
            "mean_t_20mm": mean(c[0], "t_to_20mm"),
            "mean_t_need": mean(c[0], "t_to_need"),
            "mean_t_ground": mean(c[0], "t_ground"),
            "mean_force": mean(c[0], "mean_actuator_force"),
        }
        for c in conds
    }
    # Factor isolation
    isolation = {
        "A_qpos_clip_effect": {
            "delta_success_tau18": summary["clip_tau18"]["success_before_ground"]
            - summary["orig_tau18"]["success_before_ground"],
            "delta_success_tau2": summary["clip_tau2"]["success_before_ground"]
            - summary["orig_tau2"]["success_before_ground"],
        },
        "B_latch_clear_effect": {
            "delta_success_vs_orig18": summary["orig_latchclear_tau18"]["success_before_ground"]
            - summary["orig_tau18"]["success_before_ground"],
        },
        "C_open_authority_effect_given_clip": {
            "delta_success_18_minus_2": summary["clip_tau18"]["success_before_ground"]
            - summary["clip_tau2"]["success_before_ground"],
            "t20_speedup_s": (
                None
                if summary["clip_tau2"]["mean_t_20mm"] is None
                or summary["clip_tau18"]["mean_t_20mm"] is None
                else summary["clip_tau2"]["mean_t_20mm"] - summary["clip_tau18"]["mean_t_20mm"]
            ),
        },
        "interpretation": (
            "R6→R7 gain is NOT a pure +2→+18 ablation. On original Soft-penetrated "
            "Strict-D states, +18 alone fails (~same as +2). Qpos clip (A) unlocks "
            "opening; latch clear (B) does not; +18 vs +2 given clip (C) mainly "
            "speeds aperture, not success rate."
        ),
    }
    out = {"n": len(rows), "summary": summary, "isolation": isolation, "rows": rows}
    (R8_OUT / "opening_ablation.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"summary": summary, "isolation": isolation}, indent=1), flush=True)
    return out


if __name__ == "__main__":
    run_ablation()
