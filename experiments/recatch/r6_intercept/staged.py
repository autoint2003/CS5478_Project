"""Explicitly labeled synthetic easy/hard detached starts for L0/L1."""

from __future__ import annotations

import mujoco
import numpy as np

from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, pad_bilateral, sample_kin
from experiments.recatch.r6_intercept.contracts import strict_detach_ok
from experiments.recatch.r6_intercept.snap import make_r6_snap
from evaluation.success_criteria import contact_summary


def _set_fingers(sim, opening: float) -> None:
    for jn in ("finger_joint1", "finger_joint2"):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        sim.data.qpos[int(sim.model.jnt_qposadr[jid])] = float(opening)
    if sim.data.ctrl.size > 7:
        sim.data.ctrl[7] = 2.0  # open torque bias at init
    mujoco.mj_forward(sim.model, sim.data)


def make_staged_detach(
    sim,
    *,
    level: str,
    rng: np.random.Generator,
    donor: str,
    ic_id: str,
) -> dict | None:
    """Build a contact-free airborne start with controlled difficulty."""
    sim.reset()
    from data_generation.oracles.plan_c.future_trajectory import hold_action
    from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
    # Open fingers at the reset pose (do not wander the hand away from the object slot).
    _set_fingers(sim, 0.022)
    for _ in range(15):
        step_legal_nsub(sim, hold_action(-1.0), 5)

    k = sample_kin(sim)
    Rh, ph = k["R_hand"], k["p_hand"]
    pinch = ph + Rh @ np.array([0.0, 0.0, PINCH_Z], float)

    if level == "L0":
        # Favorable: near pinch in world frame, mild fall, longer flight
        offset = np.array([
            float(rng.uniform(-0.015, 0.015)),
            float(rng.uniform(-0.015, 0.015)),
            float(rng.uniform(-0.04, -0.015)),  # slightly below pinch
        ])
        v_extra = rng.normal(0, 0.04, size=3)
        opening = 0.024
        vz = float(rng.uniform(-0.35, -0.15))
    else:
        offset = np.array([
            float(rng.uniform(-0.04, 0.04)),
            float(rng.uniform(-0.04, 0.04)),
            float(rng.uniform(-0.08, -0.02)),
        ])
        v_extra = rng.normal(0, 0.20, size=3)
        opening = 0.020
        vz = float(rng.uniform(-0.8, -0.25))

    p_obj = pinch + offset
    # Ensure airborne with usable flight time
    p_obj[2] = max(float(p_obj[2]), 0.35)
    v_obj = np.asarray(k["v_hand"], float) + v_extra
    v_obj[2] = vz

    qadr = int(sim.model.jnt_qposadr[sim.ids.object_jnt])
    dadr = int(sim.model.jnt_dofadr[sim.ids.object_jnt])
    # Align object axis roughly with hand -z
    u = -Rh[:, 2]
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    # simple quaternion from u as local z
    z = u
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    if float(np.linalg.norm(x)) < 1e-6:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    qw = 0.5 * np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2]))
    qx = (R[2, 1] - R[1, 2]) / max(4.0 * qw, 1e-12)
    qy = (R[0, 2] - R[2, 0]) / max(4.0 * qw, 1e-12)
    qz = (R[1, 0] - R[0, 1]) / max(4.0 * qw, 1e-12)
    quat = np.array([qw, qx, qy, qz], float)
    quat = quat / max(float(np.linalg.norm(quat)), 1e-12)

    sim.data.qpos[qadr:qadr + 3] = p_obj
    sim.data.qpos[qadr + 3:qadr + 7] = quat
    sim.data.qvel[dadr:dadr + 3] = v_obj
    sim.data.qvel[dadr + 3:dadr + 6] = 0.0
    _set_fingers(sim, opening)
    mujoco.mj_forward(sim.model, sim.data)

    pb = pad_bilateral(sim)
    k = sample_kin(sim)
    ok, reason = strict_detach_ok(
        bilateral=bool(pb["bilateral"]),
        any_pad=bool(pb["any_pad"]),
        housing=int(contact_summary(sim).get("housing", 0) or 0),
        obj_z=float(k["obj_z"]),
        v_obj=k["v_obj"],
        force_detached=True,
    )
    if not ok:
        return None
    snap = make_r6_snap(sim)
    return {
        "ic_id": ic_id,
        "donor": donor,
        "snap": snap,
        "force_detached": True,
        "synthetic": True,
        "synthetic_kind": f"staged_{level}",
        "source": "r6_staged_detach",
        "level": level,
        "openable": True,
        "opening0": float(k["opening"]),
        "eligibility": "strict_contact_free_detach",
    }
