"""Standalone C-only Gymnasium-style environment definition and audit (no training).

Observation: continuous privileged + proprioceptive state sufficient for TRACK/CATCH/STABILIZE/LIFT.
Action: continuous AIRBORNE_V3 7D (vx,vy,vz, wx,wy,wz, grip) at 50 Hz.
Reward / termination: maximize stable airborne recatch and subsequent grasp survival; no pose restoration.

If the installed ``gymnasium`` package is broken (typing conflict), the env still exposes
NumPy box specs and a step/reset API compatible with Gymnasium.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from controllers.recovery.action_map import AIRBORNE_V3, W_MAX
from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, sample_kin
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c0_standalone_recatch.metrics import first_contact_flags, relative_motion
from experiments.precision.c0_standalone_recatch.paths import DT, LOST_FLICKER_STEPS, STABLE_HOLD_STEPS, SURVIVAL_S
from training.recovery_execution import restore_ballistic

OBS_NAMES = [
    # object / hand kinematics (world)
    "obj_x", "obj_y", "obj_z",
    "obj_vx", "obj_vy", "obj_vz",
    "obj_wx", "obj_wy", "obj_wz",
    "u_x", "u_y", "u_z",
    "hand_x", "hand_y", "hand_z",
    "hand_vx", "hand_vy", "hand_vz",
    # relative jaw geometry
    "prel_x", "prel_y", "prel_z",
    "err_pinch_x", "err_pinch_y", "err_pinch_z",
    "v_rel_norm", "w_rel_norm",
    "opening_m", "jaw_clearance", "lateral_offset", "axial_from_pinch",
    # contact
    "bilateral", "nL", "nR", "min_pad",
    # short-horizon predicted intercept residual (analytic feature; not an expert action)
    "pred_err_x", "pred_err_y", "pred_err_z",
    "look_ahead_s",
    # stage one-hot: TRACK, CATCH, STABILIZE, LIFT
    "st_track", "st_catch", "st_stabilize", "st_lift",
]
OBS_DIM = len(OBS_NAMES)
ACT_DIM = 7
ACT_LOW = np.full(ACT_DIM, -1.0, np.float32)
ACT_HIGH = np.full(ACT_DIM, 1.0, np.float32)


def _box(low, high, shape, dtype=np.float32):
    try:
        import gymnasium.spaces as spaces

        return spaces.Box(low=low, high=high, shape=shape, dtype=dtype)
    except Exception:  # noqa: BLE001
        return {"type": "Box", "low": np.asarray(low).tolist(), "high": np.asarray(high).tolist(),
                "shape": list(shape), "dtype": str(dtype)}


@dataclass
class EnvAudit:
    observation_sufficiency: dict
    action_parameterization: dict
    action_frequency_hz: float
    interception_feasibility: dict
    stabilization_dynamics: dict
    reward_termination: dict
    learning_target: str
    excluded: list[str]


def observe_c0(sim, *, stage: str = "TRACK", look_ahead_s: float = 0.12) -> np.ndarray:
    k = sample_kin(sim)
    js = jaw_state(sim)
    flags = first_contact_flags(sim)
    rm = relative_motion(sim)
    # predicted grasp point residual (constant-velocity)
    p_pred = k["p_obj"] + k["v_obj"] * look_ahead_s
    pinch_w = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
    pred_err = p_pred - pinch_w
    st = {
        "TRACK": [1, 0, 0, 0],
        "CATCH": [0, 1, 0, 0],
        "STABILIZE": [0, 0, 1, 0],
        "LIFT_AND_HOLD": [0, 0, 0, 1],
        "LIFT": [0, 0, 0, 1],
    }.get(stage, [1, 0, 0, 0])
    vec = np.array([
        *k["p_obj"], *k["v_obj"], *k["w_obj"], *k["u_obj"],
        *k["p_hand"], *k["v_hand"],
        *js["prel"], *js["err_pinch"],
        rm["v_rel_norm"], rm["w_rel_norm"],
        js["opening_m"], js["jaw_clearance"], js["lateral_offset"], js["axial_from_pinch"],
        float(flags["bilateral"]), float(flags["nL"]), float(flags["nR"]), float(flags["min_pad"]),
        *pred_err, float(look_ahead_s),
        *st,
    ], np.float32)
    assert vec.shape[0] == OBS_DIM
    return vec


class C0RecatchEnv:
    """C-only airborne recatch environment (reset from a physical detach snap)."""

    metadata = {"render_modes": []}

    def __init__(self, sim, *, max_steps: int = 500):
        self.sim = sim
        self.max_steps = int(max_steps)
        self.observation_space = _box(-np.inf, np.inf, (OBS_DIM,))
        self.action_space = _box(ACT_LOW, ACT_HIGH, (ACT_DIM,))
        self._snap = None
        self._step_i = 0
        self._stage = "TRACK"
        self._hold_run = 0
        self._lost_run = 0
        self._recaught = False
        self._stable = False
        self._lifted = False

    def reset(self, snap, *, seed: int | None = None):
        del seed
        self._snap = snap
        restore_ballistic(self.sim, snap)
        restore_drop(self.sim, None)
        arm(self.sim)
        self._step_i = 0
        self._stage = "TRACK"
        self._hold_run = self._lost_run = 0
        self._recaught = self._stable = self._lifted = False
        obs = observe_c0(self.sim, stage=self._stage)
        return obs, {"stage": self._stage}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, np.float32).reshape(7), -1.0, 1.0)
        step_legal(self.sim, a)
        self._step_i += 1
        flags = first_contact_flags(self.sim)
        rm = relative_motion(self.sim)
        dropped = bool(latched(self.sim))
        reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {"stage": self._stage}

        if dropped:
            reward -= 5.0
            terminated = True
            info["term"] = "DROP"
        else:
            if flags["bilateral"]:
                if not self._recaught:
                    self._recaught = True
                    reward += 1.0
                    self._stage = "STABILIZE"
                self._lost_run = 0
                if rm["v_rel_norm"] <= 0.40:
                    self._hold_run += 1
                else:
                    self._hold_run = 0
                if self._hold_run >= STABLE_HOLD_STEPS and not self._stable:
                    self._stable = True
                    reward += 2.0
                    self._stage = "LIFT_AND_HOLD"
                reward += 0.02 * float(flags["bilateral"])
                reward -= 0.01 * float(rm["v_rel_norm"])
            else:
                self._lost_run += 1
                self._hold_run = 0
                if self._recaught and self._lost_run >= LOST_FLICKER_STEPS:
                    reward -= 2.0
                    terminated = True
                    info["term"] = "LOST_AFTER_RECATCH"
            if self._stable and float(sample_kin(self.sim)["obj_z"]) >= 0.53:
                if not self._lifted:
                    self._lifted = True
                    reward += 1.5
                # survival progress (shaped; full +3 at SURVIVAL_S would be given by an outer wrapper)
                reward += 0.005
            if self._step_i >= self.max_steps:
                truncated = True
                info["term"] = "TIMEOUT"

        obs = observe_c0(self.sim, stage=self._stage)
        info.update({"recatch": self._recaught, "stable": self._stable, "lifted": self._lifted,
                     "v_rel": rm["v_rel_norm"], "bilateral": flags["bilateral"]})
        return obs, float(reward), bool(terminated), bool(truncated), info


def audit_env() -> EnvAudit:
    return EnvAudit(
        observation_sufficiency={
            "dim": OBS_DIM,
            "names": OBS_NAMES,
            "covers": [
                "object pose/twist and axis for ballistic short-horizon prediction",
                "hand pose/twist and jaw-relative geometry for interception / close gate",
                "contact counts for first-contact vs bilateral vs stable grasp",
                "analytic predicted intercept residual (not an expert action)",
                "stage indicators for residual policies conditioned on the state machine",
            ],
            "not_included_on_purpose": [
                "expert action / Oracle intermediates",
                "DX/DZ/DTHETA precision errors",
                "original relative grasp pose target",
                "M111 discrete tokens",
            ],
            "gap_risk": "no tactile force magnitudes beyond contact counts; pad normals omitted (may matter for squeeze control)",
        },
        action_parameterization={
            "dim": ACT_DIM,
            "map": AIRBORNE_V3,
            "channels": ["vx_hand", "vy_hand", "vz_hand", "wx", "wy", "wz", "grip"],
            "ranges_normalized": [-1.0, 1.0],
            "physical": {"v_xy": "±1.0 m/s", "vz_up": "1.0 m/s", "vz_down": "3.8 m/s", "w": f"±{W_MAX} rad/s",
                         "grip": "TAU_OPEN…TAU_SECURE"},
            "execution": "envs.step_legal.step_legal (legal 7D)",
        },
        action_frequency_hz=1.0 / DT,
        interception_feasibility={
            "prediction": "constant-velocity object COM / grasp-point look-ahead (~0.12 s)",
            "close_gate": "jaw clearance, lateral/axial limits, relative speed, opening (reuse production geometry tests)",
            "retries": "TRACK↔CATCH allowed within episode time budget",
            "not_required": "privileged multi-second future tape or offline catch search",
        },
        stabilization_dynamics={
            "stable_criterion_s": STABLE_HOLD_STEPS * DT,
            "stable_criterion_steps": STABLE_HOLD_STEPS,
            "v_rel_gate": 0.40,
            "flicker_tolerance_steps": LOST_FLICKER_STEPS,
            "lift": "world +z after stable_recatch; no pose servo",
            "survival_s": SURVIVAL_S,
        },
        reward_termination={
            "primary": "stable airborne recatch + grasp survival (not pose restoration)",
            "positive": ["first bilateral after detach", "0.5 s stable hold", "lift height", "survival shaping"],
            "negative": ["ground drop", "lost grasp after recatch (after flicker tolerance)", "high v_rel"],
            "termination": ["DROP", "LOST_AFTER_RECATCH"],
            "truncation": ["TIMEOUT"],
            "does_not_terminate_on": ["transient contact flicker shorter than LOST_FLICKER_STEPS"],
        },
        learning_target="analytic TRACK/CATCH scaffolding + learned continuous residual on 7D AIRBORNE_V3 to maximize stable recatch and 12 s survival",
        excluded=["M111", "multi-skill routing", "D precision controllers", "unified Transformer", "pose restoration reward"],
    )


def audit_dict() -> dict[str, Any]:
    a = audit_env()
    return {
        "observation_sufficiency": a.observation_sufficiency,
        "action_parameterization": a.action_parameterization,
        "action_frequency_hz": a.action_frequency_hz,
        "interception_feasibility": a.interception_feasibility,
        "stabilization_dynamics": a.stabilization_dynamics,
        "reward_termination": a.reward_termination,
        "learning_target": a.learning_target,
        "excluded": a.excluded,
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "gymnasium_importable": _gym_ok(),
    }


def _gym_ok() -> bool:
    try:
        import gymnasium  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False
