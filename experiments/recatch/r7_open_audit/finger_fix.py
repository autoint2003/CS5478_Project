"""Legalize finger MjData after restore of over-closed Snap-D states.

XML joint range is [0, 0.04]. Physical Snap-D donors often restore with
qpos < 0 and ctrl[7] = -18 (secure-close latch). That illegal state makes
TAU_OPEN=+2 ineffective (opening moves further negative). Projecting onto
the joint range and clearing the close latch restores legal kinematics
without raising actuator authority.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


def finger_qpos_vel(sim) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for jn in ("finger_joint1", "finger_joint2"):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        adr = int(sim.model.jnt_qposadr[jid])
        dadr = int(sim.model.jnt_dofadr[jid])
        lo, hi = float(sim.model.jnt_range[jid][0]), float(sim.model.jnt_range[jid][1])
        q = float(sim.data.qpos[adr])
        out[jn] = {
            "qpos": q,
            "qvel": float(sim.data.qvel[dadr]),
            "lo": lo,
            "hi": hi,
            "below_limit": bool(q < lo - 1e-12),
            "above_limit": bool(q > hi + 1e-12),
        }
    out["ctrl7"] = float(sim.data.ctrl[7]) if sim.data.ctrl.size > 7 else None
    return out


def project_fingers_legal(sim, *, clear_close_latch: bool = True) -> dict[str, Any]:
    """Clip finger qpos to XML range; zero finger vel only if projected; optional latch clear.

    Does not touch arm/object qpos or velocities.
    """
    before = finger_qpos_vel(sim)
    projected = False
    for jn in ("finger_joint1", "finger_joint2"):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        adr = int(sim.model.jnt_qposadr[jid])
        dadr = int(sim.model.jnt_dofadr[jid])
        lo, hi = float(sim.model.jnt_range[jid][0]), float(sim.model.jnt_range[jid][1])
        q = float(sim.data.qpos[adr])
        qc = float(np.clip(q, lo, hi))
        if abs(qc - q) > 1e-12:
            projected = True
            sim.data.qpos[adr] = qc
            sim.data.qvel[dadr] = 0.0
    latch_cleared = False
    if clear_close_latch and sim.data.ctrl.size > 7 and float(sim.data.ctrl[7]) < -1e-9:
        sim.data.ctrl[7] = 0.0
        latch_cleared = True
    if projected or latch_cleared:
        mujoco.mj_forward(sim.model, sim.data)
    after = finger_qpos_vel(sim)
    return {
        "projected": projected,
        "latch_cleared": latch_cleared,
        "before": before,
        "after": after,
    }
