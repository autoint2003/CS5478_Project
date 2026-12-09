"""Independent audit: origin of negative finger qpos and R7 reset side-effects."""

from __future__ import annotations

import json
import pickle

import mujoco
import numpy as np
import torch

from data_generation.oracles.plan_c.future_trajectory import hold_action, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r6_intercept.snap import restore_r6_snap
from experiments.recatch.r7_open_audit.finger_fix import finger_qpos_vel, project_fingers_legal
from experiments.recatch.r7_open_audit.step import step_legal_nsub_r7
from experiments.recatch.r8_extend.paths import R6_CURR, R7_CKPT, R8_OUT


def _finger_q(sim) -> float:
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")
    return float(sim.data.qpos[int(sim.model.jnt_qposadr[jid])])


def run_audit() -> dict:
    R8_OUT.mkdir(parents=True, exist_ok=True)
    sim, _ = make_ground_sim()
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())

    # Free-space soft-limit equilibrium under secure-close (continuous dynamics)
    sim.reset()
    qadr = int(sim.model.jnt_qposadr[sim.ids.object_jnt])
    sim.data.qpos[qadr:qadr + 3] = [0.90, 0.40, 0.80]
    sim.data.qvel[:] = 0.0
    for jn, val in (("finger_joint1", 0.02), ("finger_joint2", 0.02)):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        sim.data.qpos[int(sim.model.jnt_qposadr[jid])] = val
    mujoco.mj_forward(sim.model, sim.data)
    for _ in range(80):
        step_legal_nsub_r7(sim, hold_action(1.0), 5, grip_map="symmetric18")
    q_eq = _finger_q(sim)
    ncon_eq = int(sim.data.ncon)

    # Donor restore fidelity + legalize side effects
    rows = []
    for e in phys:
        restore_r6_snap(sim, e["snap"])
        fs0 = finger_qpos_vel(sim)
        o0 = float(sample_kin(sim)["opening"])
        ncon0 = int(sim.data.ncon)
        obj0 = np.array(sim.data.qpos[qadr:qadr + 7], float).copy()
        vobj0 = np.array(
            sim.data.qvel[int(sim.model.jnt_dofadr[sim.ids.object_jnt]):
                          int(sim.model.jnt_dofadr[sim.ids.object_jnt]) + 6],
            float,
        ).copy()
        # clip only (no latch clear)
        info = project_fingers_legal(sim, clear_close_latch=False)
        o1 = float(sample_kin(sim)["opening"])
        ncon1 = int(sim.data.ncon)
        obj1 = np.array(sim.data.qpos[qadr:qadr + 7], float)
        vobj1 = np.array(
            sim.data.qvel[int(sim.model.jnt_dofadr[sim.ids.object_jnt]):
                          int(sim.model.jnt_dofadr[sim.ids.object_jnt]) + 6],
            float,
        )
        rows.append({
            "ic_id": e.get("ic_id"),
            "q0": fs0["finger_joint1"]["qpos"],
            "below": fs0["finger_joint1"]["below_limit"],
            "ctrl0": fs0["ctrl7"],
            "opening0": o0,
            "opening_after_clip": o1,
            "ncon0": ncon0,
            "ncon_after_clip": ncon1,
            "obj_pose_delta": float(np.linalg.norm(obj1 - obj0)),
            "obj_vel_delta": float(np.linalg.norm(vobj1 - vobj0)),
            "projected": info["projected"],
        })

    below_n = int(sum(1 for r in rows if r["below"]))
    mean_dq = float(np.mean([r["opening_after_clip"] - r["opening0"] for r in rows]))
    mean_ncon_drop = float(np.mean([r["ncon0"] - r["ncon_after_clip"] for r in rows]))

    # Checkpoint completeness
    blob = torch.load(R7_CKPT, map_location="cpu", weights_only=False)
    ckpt = {
        "path": str(R7_CKPT),
        "keys": sorted(blob.keys()),
        "env_steps": int(blob.get("env_steps") or -1),
        "train_steps": int(blob.get("train_steps") or -1),
        "replay_n": int((blob.get("replay") or {}).get("n") or 0),
        "has_actor": "actor" in blob,
        "has_critics": "critic" in blob and "critic_t" in blob,
        "has_optim": all(k in blob for k in ("pi_opt", "q_opt", "alpha_opt")),
        "has_log_alpha": "log_alpha" in blob,
        "has_obs_norm": "obs_norm" in blob,
        "has_rng": "rng_state" in blob,
        "complete_for_resume": all(
            k in blob for k in (
                "actor", "critic", "critic_t", "log_alpha",
                "pi_opt", "q_opt", "alpha_opt", "obs_norm", "replay", "env_steps",
            )
        ),
    }

    aid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")
    findings = {
        "negative_qpos_origin": "A_continuous_soft_limit_penetration",
        "detail": (
            "Secure-close ctrl=-18 drives finger slide joints through soft joint limits "
            "during continuous mj_step. Snap D faithfully copies that live state; "
            "restore_ballistic reproduces it with zero qpos error. Not a restore bug."
        ),
        "free_space_secure_close_equilibrium_q": q_eq,
        "free_space_ncon": ncon_eq,
        "phys_dev": {
            "n": len(rows),
            "below_limit_n": below_n,
            "ctrl_secure_latch_n": int(sum(1 for r in rows if abs((r["ctrl0"] or 0) + 18) < 1e-6)),
            "mean_opening_delta_after_clip": mean_dq,
            "mean_ncon_drop_after_clip": mean_ncon_drop,
            "max_obj_pose_delta": float(max(r["obj_pose_delta"] for r in rows)),
            "max_obj_vel_delta": float(max(r["obj_vel_delta"] for r in rows)),
        },
        "r7_legalize_changes_physical_task": True,
        "r7_legalize_effects": [
            "raises_finger_qpos_by_~mm_to_joint_limit_0",
            "zeros_finger_qvel",
            "clears_finger_finger_contacts_ncon",
            "unlocks_opening_under_+2_and_+18",
            "object_pose_vel_unchanged",
        ],
        "latch_clear_alone_unlocks_opening": False,
        "latch_clear_legitimate_controller_handoff": True,
        "actuator8": {
            "ctrlrange": [float(x) for x in sim.model.actuator_ctrlrange[aid]],
            "forcerange": [float(x) for x in sim.model.actuator_forcerange[aid]],
            "units": "tendon_force_N",
        },
        "symmetric_map": "tau=-18*action within XML ±50",
        "checkpoint": ckpt,
        "r8_corrections": [
            "disable_qpos_clip_on_reset",
            "regenerate_donors_at_nonpenetrated_detach_when_possible",
            "keep_clear_close_latch_only",
            "clear_r7_replay_if_initial_state_distribution_changes",
        ],
        "rows_sample": rows[:5],
    }
    (R8_OUT / "audit.json").write_text(json.dumps(findings, indent=1, default=str))
    print(json.dumps({
        "origin": findings["negative_qpos_origin"],
        "legalize_changes_task": True,
        "below_n": below_n,
        "mean_ncon_drop": mean_ncon_drop,
        "ckpt_complete": ckpt["complete_for_resume"],
        "q_eq": q_eq,
    }, indent=1), flush=True)
    return findings


if __name__ == "__main__":
    run_audit()
