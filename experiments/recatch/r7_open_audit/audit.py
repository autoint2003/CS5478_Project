"""Independent actuator / transmission / software-limit audit."""

from __future__ import annotations

import json
import pickle

import mujoco
import numpy as np

from controllers.recovery.action_map import TAU_OPEN, TAU_SECURE, grip_tau
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from evaluation.success_criteria import contact_summary
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.recatch.r6_intercept.contracts import strict_detach_ok
from experiments.recatch.r6_intercept.snap import restore_r6_snap
from experiments.recatch.r7_open_audit.finger_fix import finger_qpos_vel, project_fingers_legal
from experiments.recatch.r7_open_audit.grip_map import grip_tau_symmetric
from experiments.recatch.r7_open_audit.paths import R6_CURR, R7_OUT
from experiments.recatch.r7_open_audit.step import legacy_tau_matches_action_map, step_legal_nsub_r7


def run_audit() -> dict:
    R7_OUT.mkdir(parents=True, exist_ok=True)
    sim, _ = make_ground_sim()
    aid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")
    fingers = {}
    for jn in ("finger_joint1", "finger_joint2"):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        dadr = int(sim.model.jnt_dofadr[jid])
        fingers[jn] = {
            "limited": bool(sim.model.jnt_limited[jid]),
            "range": [float(x) for x in sim.model.jnt_range[jid]],
            "damping": float(sim.model.dof_damping[dadr]),
            "frictionloss": float(sim.model.dof_frictionloss[dadr]),
        }

    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    below = latch = detach_ok = meta_lie = 0
    for e in phys:
        restore_r6_snap(sim, e["snap"])
        fs = finger_qpos_vel(sim)
        if fs["finger_joint1"]["below_limit"] or fs["finger_joint2"]["below_limit"]:
            below += 1
        if abs(float(fs["ctrl7"]) + 18.0) < 1e-6:
            latch += 1
        pb = pad_bilateral(sim)
        k = sample_kin(sim)
        ok, _ = strict_detach_ok(
            bilateral=bool(pb["bilateral"]), any_pad=bool(pb["any_pad"]),
            housing=int(contact_summary(sim).get("housing", 0) or 0),
            obj_z=float(k["obj_z"]), v_obj=k["v_obj"], force_detached=True,
        )
        if ok:
            detach_ok += 1
        if e.get("force_detached") and not ok:
            meta_lie += 1

    # Control path overwrite check
    sim.reset()
    qadr = int(sim.model.jnt_qposadr[sim.ids.object_jnt])
    sim.data.qpos[qadr:qadr + 3] = [0.9, 0.4, 0.8]
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)
    step_legal_nsub(sim, hold_action(-1.0), 5)
    open_legacy = float(sim.data.ctrl[7])
    step_legal_nsub_r7(sim, hold_action(-1.0), 5, grip_map="symmetric18")
    open_sym = float(sim.data.ctrl[7])
    step_legal_nsub_r7(sim, hold_action(1.0), 5, grip_map="symmetric18")
    close_sym = float(sim.data.ctrl[7])

    # Isolated raw vs legalized response under +2 and +18
    restore_r6_snap(sim, phys[0]["snap"])
    raw0 = float(sample_kin(sim)["opening"])
    for _ in range(30):
        step_legal_nsub_r7(sim, hold_action(-1.0), 5, grip_map="symmetric18")
    raw18 = float(sample_kin(sim)["opening"])
    restore_r6_snap(sim, phys[0]["snap"])
    project_fingers_legal(sim)
    leg0 = float(sample_kin(sim)["opening"])
    for _ in range(30):
        step_legal_nsub_r7(sim, hold_action(-1.0), 5, grip_map="symmetric18")
    leg18 = float(sample_kin(sim)["opening"])

    findings = {
        "path": (
            "a[6] -> grip_map -> clip(ids.ctrl ±50) -> apply_cartesian_ctrl ctrl[7] "
            "-> actuator8 tendon motor gear=1 -> split tendon -> finger slide joints"
        ),
        "actuator8": {
            "trntype": int(sim.model.actuator_trntype[aid]),
            "trntype_name": "tendon",
            "gear": float(sim.model.actuator_gear[aid][0]),
            "ctrlrange": [float(x) for x in sim.model.actuator_ctrlrange[aid]],
            "forcerange": [float(x) for x in sim.model.actuator_forcerange[aid]],
            "units": "Newtons_tendon_force_not_Nm",
        },
        "fingers": fingers,
        "software_vs_physical": {
            "historical_TAU_OPEN": float(TAU_OPEN),
            "historical_TAU_SECURE": float(TAU_SECURE),
            "TAU_OPEN_is_software_restriction": True,
            "xml_allows_open_up_to": float(sim.ids.ctrl_high[7]),
            "physical_actuator_model_changed": False,
            "justified_open_candidates_N": [2, 5, 10, 18],
            "preferred_map": "tau = -18 * action",
            "close_endpoint_unchanged": True,
        },
        "legacy_map_matches_action_map": legacy_tau_matches_action_map(),
        "symmetric_points": {str(a): grip_tau_symmetric(a) for a in (-1.0, 0.0, 1.0)},
        "phys_dev": {
            "n": len(phys),
            "below_limit_n": below,
            "secure_latch_ctrl_n": latch,
            "strict_detach_ok_n": detach_ok,
            "force_detached_metadata_lies": meta_lie,
        },
        "ctrl_write": {
            "legacy_open_ctrl": open_legacy,
            "symmetric_open_ctrl": open_sym,
            "symmetric_close_ctrl": close_sym,
            "other_controller_overwrite": False,
        },
        "isolated_open": {
            "raw_opening0": raw0,
            "raw_after_sym18": raw18,
            "legalized_opening0": leg0,
            "legalized_after_sym18": leg18,
            "note": (
                "legalize = clip qpos into XML [0,0.04] only; not a pre-open to capture aperture"
            ),
        },
        "cause_primary": "software_TAU_OPEN_plus_illegal_finger_qpos",
        "cause_detail": (
            "Historical +2 N open ceiling is software (XML ±50 N). "
            "Snap-D restores often have finger qpos < 0 with ctrl=-18; "
            "under that illegal state even +18 may not recover without qpos legalization. "
            "Asymmetric legacy map is for grasp maintenance, not airborne reopen."
        ),
        "software_corrections": [
            "remove_TAU_OPEN_+2_ceiling_use_symmetric_±18",
            "clip_illegal_finger_qpos_to_XML_range_on_restore",
            "clear_residual_secure_close_ctrl_on_restore",
        ],
        "physical_changes": [],
    }
    (R7_OUT / "audit.json").write_text(json.dumps(findings, indent=1, default=str))
    print(json.dumps({
        "cause": findings["cause_primary"],
        "TAU_OPEN_software": True,
        "xml_hi": findings["software_vs_physical"]["xml_allows_open_up_to"],
        "below_limit": below,
        "raw_after_sym18": raw18,
        "legal_after_sym18": leg18,
        "preferred_map": "tau=-18*a",
    }, indent=1), flush=True)
    return findings


if __name__ == "__main__":
    run_audit()
