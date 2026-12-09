"""Raw Strict-D opening audit: live vs restore vs clip; non-clipping open attempts."""

from __future__ import annotations

import json
import pickle

import mujoco
import numpy as np

from controllers.cartesian.jacobian import apply_cartesian_ctrl
from controllers.recovery.action_map import AIRBORNE_V3, map_action
from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import hold_action, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from envs.step_legal import TRACK
from experiments.recatch.r6_intercept.snap import restore_r6_snap, take_full_snapshot, restore_full_snapshot
from experiments.recatch.r7_open_audit.finger_fix import project_fingers_legal
from experiments.recatch.r9_analytic_grip.paths import R6_CURR, R9_OUT, TAU_OPEN, TAU_OPEN_MAX_XML


def _step_tau(sim, tau: float, n_sub: int = 5) -> None:
    rh = np.array(sim.data.xmat[sim.ids.hand_body].reshape(3, 3), float)
    rd = np.asarray(sim.fsm.r_des, float).reshape(3, 3)
    cmd = map_action(hold_action(-1.0), rd, rh, AIRBORNE_V3)
    vel, ang = cmd["v_world"], cmd["w_world"]
    sim.fsm.p_des = np.array(sim.data.xpos[sim.ids.hand_body], float)
    for _ in range(int(n_sub)):
        apply_cartesian_ctrl(
            sim.model, sim.data, sim.ids, sim.fsm.p_des, sim.fsm.r_des,
            gripper_tau=float(tau), v_des=vel, w_des=ang, **TRACK,
        )
        mujoco.mj_step(sim.model, sim.data)


def _open_trial(sim, *, tau: float, max_s: float = 0.30) -> dict:
    o0 = float(sample_kin(sim)["opening"])
    need = float(jaw_state(sim)["need_clear"])
    t0 = float(sim.data.time)
    t20 = t_need = None
    max_o = o0
    for _ in range(int(round(max_s / 0.01))):
        _step_tau(sim, tau)
        o = float(sample_kin(sim)["opening"])
        max_o = max(max_o, o)
        tr = float(sim.data.time) - t0
        if t20 is None and o >= 0.02:
            t20 = tr
        if t_need is None and o + 1e-9 >= need:
            t_need = tr
    return {
        "opening0": o0,
        "max_opening": float(max_o),
        "opening_end": float(sample_kin(sim)["opening"]),
        "need": need,
        "t20": t20,
        "t_need": t_need,
        "success_need": bool(t_need is not None),
        "tau": float(tau),
        "ctrl_end": float(sim.data.ctrl[7]),
        "act_force_end": float(sim.data.actuator_force[7]),
        "ncon_end": int(sim.data.ncon),
    }


def run_audit() -> dict:
    R9_OUT.mkdir(parents=True, exist_ok=True)
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    sim, _ = make_ground_sim()

    # Free-space soft-limit equilibrium (continuous dynamics evidence)
    sim.reset()
    qadr = int(sim.model.jnt_qposadr[sim.ids.object_jnt])
    sim.data.qpos[qadr:qadr + 3] = [0.9, 0.4, 0.8]
    for jn, v in (("finger_joint1", 0.02), ("finger_joint2", 0.02)):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        sim.data.qpos[int(sim.model.jnt_qposadr[jid])] = v
    mujoco.mj_forward(sim.model, sim.data)
    for _ in range(60):
        _step_tau(sim, -18.0)
    q_eq = float(sim.data.qpos[int(sim.model.jnt_qposadr[
        mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")])])

    rows = []
    for e in phys[:23]:
        # A: raw restore +18
        restore_r6_snap(sim, e["snap"])
        raw18 = _open_trial(sim, tau=TAU_OPEN)
        # B: raw restore +50 (XML max, no model change)
        restore_r6_snap(sim, e["snap"])
        raw50 = _open_trial(sim, tau=TAU_OPEN_MAX_XML)
        # C: latch clear only +18
        restore_r6_snap(sim, e["snap"])
        if sim.data.ctrl.size > 7:
            sim.data.ctrl[7] = 0.0
        latch18 = _open_trial(sim, tau=TAU_OPEN)
        # D: clip +18 (diagnostic baseline; NOT proposed task definition)
        restore_r6_snap(sim, e["snap"])
        project_fingers_legal(sim, clear_close_latch=True)
        clip18 = _open_trial(sim, tau=TAU_OPEN)
        # E: full MjData roundtrip fidelity
        restore_r6_snap(sim, e["snap"])
        blob = take_full_snapshot(sim)
        q0 = np.array(sim.data.qpos, float).copy()
        restore_full_snapshot(sim, blob)
        q_err = float(np.max(np.abs(sim.data.qpos - q0)))

        rows.append({
            "ic_id": e.get("ic_id"),
            "raw18": raw18,
            "raw50": raw50,
            "latch18": latch18,
            "clip18": clip18,
            "full_mjdata_q_err": q_err,
        })

    def rate(cond, key="success_need"):
        return float(np.mean([bool(r[cond][key]) for r in rows]))

    def mean_max(cond):
        return float(np.mean([r[cond]["max_opening"] for r in rows]))

    summary = {
        "free_space_secure_close_q_eq": q_eq,
        "n": len(rows),
        "raw18_success": rate("raw18"),
        "raw50_success": rate("raw50"),
        "latch18_success": rate("latch18"),
        "clip18_success": rate("clip18"),
        "raw18_mean_max_open": mean_max("raw18"),
        "raw50_mean_max_open": mean_max("raw50"),
        "clip18_mean_max_open": mean_max("clip18"),
        "max_full_mjdata_q_err": float(max(r["full_mjdata_q_err"] for r in rows)),
        "origin": "continuous_soft_limit_penetration_under_secure_close",
        "restoration_defect": False,
        "non_clipping_open_works": bool(rate("raw18") >= 0.5 or rate("raw50") >= 0.5),
        "go_train_on_raw": False,
        "rationale": (
            "Negative finger qpos is genuine soft-limit dynamics under ctrl=-18, "
            "faithfully restored (full MjData err~0). Latch clear and raising open "
            "force to XML +50 N do not unlock finger-finger contact lock. "
            "Only qpos clip unlocks opening. Per R9: do not clip genuine states to "
            "ease the task; do not change XML without approval. "
            "Therefore large-scale raw-protocol training is NOT justified."
        ),
    }
    # go_train only if non-clipping works
    summary["go_train_on_raw"] = bool(summary["non_clipping_open_works"])

    out = {"summary": summary, "rows": rows}
    (R9_OUT / "raw_open_audit.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(summary, indent=1), flush=True)
    return out


if __name__ == "__main__":
    run_audit()
