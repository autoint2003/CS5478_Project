"""Standalone post-recatch stabilization Gymnasium-compatible environment."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from data_generation.oracles.plan_c.interception import finger_opening_m, finger_opening_vel
from envs.outcomes.ground_drop import latched
from envs.step_legal import step_legal
from experiments.precision.c2_stabilize_sac.analytic import (
    AnalyticMemory,
    AnalyticParams,
    analytic_action,
    init_memory,
)
from experiments.precision.c2_stabilize_sac.paths import (
    DT,
    LIFT_TARGET_Z,
    LOST_FLICKER_STEPS,
    MAX_EPISODE_STEPS,
    RESIDUAL_SCALE,
    STABLE_HOLD_STEPS,
)
from experiments.precision.c2_stabilize_sac.restore import restore_entry
from experiments.precision.c0_standalone_recatch.metrics import hold_survival

# gymnasium may be broken on this Python; provide a minimal Space stand-in
try:
    import gymnasium as gym
    from gymnasium import spaces

    _GYM_OK = True
except Exception:  # noqa: BLE001
    _GYM_OK = False

    class _Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.dtype = dtype
            self.shape = tuple(shape) if shape is not None else np.asarray(low).shape
            self.low = np.broadcast_to(np.asarray(low, dtype), self.shape).copy()
            self.high = np.broadcast_to(np.asarray(high, dtype), self.shape).copy()

        def sample(self):
            return np.random.uniform(self.low, self.high).astype(self.dtype)

    class _Env:
        pass

    class spaces:  # type: ignore
        Box = _Box

    class gym:  # type: ignore
        Env = _Env


OBS_DIM = 48
ACT_DIM = 7

# Contact force features from pad_bilateral Fn — simulator contact forces (privileged-ish but causal)
SIM_ONLY_FEATURES = ("fnL", "fnR")  # marked in audit; deployable if force sensing available


def observe(sim, mem: AnalyticMemory, prev_a: np.ndarray) -> np.ndarray:
    k = sample_kin(sim)
    js = jaw_state(sim)
    pb = pad_bilateral(sim)
    Rh = np.asarray(k["R_hand"], float)
    Ro_u = np.asarray(k["u_obj"], float)
    prel = Rh.T @ (np.asarray(k["p_obj"], float) - np.asarray(k["p_hand"], float))
    v_rel = Rh.T @ (np.asarray(k["v_obj"], float) - np.asarray(k["v_hand"], float))
    w_rel = Rh.T @ (np.asarray(k["w_obj"], float) - np.asarray(k["w_hand"], float))
    u_h = Rh.T @ Ro_u
    grav_h = Rh.T @ np.array([0.0, 0.0, -1.0], float)
    opening = finger_opening_m(sim)
    open_vel = finger_opening_vel(sim)
    height_err = float(LIFT_TARGET_Z - k["obj_z"])
    o = np.zeros(OBS_DIM, np.float32)
    o[0:3] = prel
    o[3:6] = v_rel
    o[6:9] = w_rel
    o[9:12] = u_h
    o[12:15] = grav_h
    o[15] = opening
    o[16] = open_vel if np.isfinite(open_vel) else 0.0
    o[17] = float(pb["nL"])
    o[18] = float(pb["nR"])
    o[19] = float(pb["bilateral"])
    o[20] = float(pb["fnL"])  # sim contact force
    o[21] = float(pb["fnR"])
    o[22] = float(LIFT_TARGET_Z)
    o[23] = height_err
    o[24:31] = prev_a
    o[31] = float(mem.s_axial)
    o[32] = float(mem.t_since_bil)
    o[33] = float(mem.bil_run_s)
    o[34] = float(mem.lift_mode)
    o[35] = float(mem.stable)
    o[36] = float(js["lateral_offset"])
    o[37] = float(js["axial_from_pinch"])
    o[38] = float(js["v_rel_norm"])
    o[39] = float(k["obj_z"])
    o[40] = float(mem.lost_run_s)
    o[41] = float(mem.t_ep)
    # pad
    return o


def reward_fn(
    sim,
    mem: AnalyticMemory,
    a_exec: np.ndarray,
    prev_a: np.ndarray,
    *,
    info: dict,
) -> float:
    """Time-scaled physical stabilization / lift reward. No pose-restore term."""
    pb = pad_bilateral(sim)
    k = sample_kin(sim)
    v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
    w_rel = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))
    fn = float(pb["fnL"] + pb["fnR"])
    r = 0.0
    # 1 bilateral
    r += 0.4 * float(pb["bilateral"])
    r += 0.1 * float(pb["any_pad"] and not pb["bilateral"])  # weak uni — not enough to hack
    # 2–3 relative motion reduction
    r += 0.5 * float(np.exp(-2.0 * v_rel))
    r += 0.3 * float(np.exp(-1.0 * w_rel))
    # 4 sustained stable
    if mem.stable:
        r += 0.6
    # 5 lift progress (only after approaching stable to avoid forever-hover hack:
    #    require bil_run or lift_mode)
    height_err = max(0.0, LIFT_TARGET_Z - float(k["obj_z"]))
    if mem.lift_mode or mem.bil_run_s >= 0.2:
        r += 0.8 * float(np.clip(1.0 - height_err / LIFT_TARGET_Z, 0.0, 1.0))
        # anti-hover: small penalty for staying low while claiming lift_mode
        if mem.lift_mode and height_err > 0.25:
            r -= 0.15
    else:
        # before lift eligibility, tiny height term only — prevents hover farming
        r += 0.05 * float(np.clip(float(k["obj_z"]) / LIFT_TARGET_Z, 0.0, 1.0))
    # 6 bonuses handled on termination
    # penalties
    if latched(sim):
        r -= 8.0
    # excessive force (squeeze) — soft
    if fn > 40.0:
        r -= 0.02 * (fn - 40.0)
    # action jerk
    r -= 0.05 * float(np.linalg.norm(a_exec - prev_a))
    if mem.lost_run_s >= DT * LOST_FLICKER_STEPS and not pb["bilateral"]:
        r -= 0.5
    # scale by dt so denser 50 Hz doesn't inflate return vs wall time
    r *= DT
    info["v_rel"] = v_rel
    info["w_rel"] = w_rel
    info["fn"] = fn
    return float(r)


class StabilizeEnv(gym.Env if _GYM_OK else object):
    metadata = {"render_modes": []}

    def __init__(
        self,
        sim,
        bank: list[dict],
        *,
        residual: bool = True,
        rng: np.random.Generator | None = None,
        phase_weights: dict[str, float] | None = None,
        max_steps: int = MAX_EPISODE_STEPS,
    ):
        self.sim = sim
        self.bank = list(bank)
        self.residual = residual
        self.rng = rng or np.random.default_rng(0)
        self.max_steps = int(max_steps)
        self.phase_weights = phase_weights or {
            "first_bilateral": 0.35,
            "early_unstable": 0.35,
            "stable_recatch": 0.15,
            "pre_lift": 0.15,
        }
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self._entry = None
        self._mem: AnalyticMemory | None = None
        self._params = AnalyticParams()
        self._prev_a = np.zeros(ACT_DIM, np.float32)
        self._step_i = 0
        self._hold_run = 0
        self._lost_run = 0
        self._scale = RESIDUAL_SCALE.copy()
        self._eval_survival = False

    def _sample_entry(self) -> dict:
        # Weighted by phase
        phases = list(self.phase_weights.keys())
        w = np.array([self.phase_weights[p] for p in phases], float)
        # filter available
        by = {p: [e for e in self.bank if (e.get("meta") or {}).get("phase") == p] for p in phases}
        usable = [p for p in phases if by[p]]
        if not usable:
            return self.bank[int(self.rng.integers(0, len(self.bank)))]
        ww = np.array([self.phase_weights[p] for p in usable], float)
        ww = ww / ww.sum()
        p = usable[int(self.rng.choice(len(usable), p=ww))]
        pool = by[p]
        return pool[int(self.rng.integers(0, len(pool)))]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        options = options or {}
        self._entry = options.get("entry") or self._sample_entry()
        restore_entry(self.sim, self._entry)
        self._mem = init_memory(self.sim, self._entry)
        self._prev_a = np.zeros(ACT_DIM, np.float32)
        self._step_i = 0
        self._hold_run = 0
        self._lost_run = 0
        obs = observe(self.sim, self._mem, self._prev_a)
        info = {
            "phase": (self._entry.get("meta") or {}).get("phase"),
            "ic_id": (self._entry.get("meta") or {}).get("ic_id"),
            "event_id": (self._entry.get("meta") or {}).get("event_id"),
            "gymnasium_importable": _GYM_OK,
            "sim_only_features": list(SIM_ONLY_FEATURES),
        }
        return obs, info

    def step(self, action):
        assert self._mem is not None
        a_rl = np.clip(np.asarray(action, np.float32).reshape(7), -1.0, 1.0)
        a_base = analytic_action(self.sim, self._mem, self._params)
        if self.residual:
            a_exec = np.clip(a_base + self._scale * a_rl, -1.0, 1.0).astype(np.float32)
        else:
            a_exec = a_base
            a_rl = np.zeros(7, np.float32)
        step_legal(self.sim, a_exec)
        self._step_i += 1
        self._mem.t_ep = self._step_i * DT

        info: dict[str, Any] = {
            "a_base": a_base.copy(),
            "a_rl": a_rl.copy(),
            "a_exec": a_exec.copy(),
            "residual_norm": float(np.linalg.norm(self._scale * a_rl)),
            "sat_frac": float(np.mean(np.abs(a_exec) > 0.98)),
        }
        r = reward_fn(self.sim, self._mem, a_exec, self._prev_a, info=info)
        self._prev_a = a_exec.copy()

        pb = pad_bilateral(sim := self.sim)
        terminated = False
        truncated = False
        # flicker-tolerant loss
        if pb["bilateral"]:
            self._lost_run = 0
            self._hold_run += 1
        else:
            self._lost_run += 1
            self._hold_run = 0
        if latched(sim):
            terminated = True
            info["term"] = "DROP"
            r -= 2.0 * DT
        elif self._lost_run >= LOST_FLICKER_STEPS and not pb["any_pad"]:
            terminated = True
            info["term"] = "LOST_GRASP"
            r -= 1.0 * DT
        elif (
            self._mem.lift_mode
            and float(sample_kin(sim)["obj_z"]) >= LIFT_TARGET_Z - 0.02
            and pb["bilateral"]
        ):
            # Successful lift — bonus. Full 12 s survival is eval-only (not every train step).
            terminated = True
            info["term"] = "LIFT_OK"
            info["lift_success"] = True
            r += 5.0  # sparse completion (not dt-scaled — once)
            if getattr(self, "_eval_survival", False):
                hs = hold_survival(sim)
                info["survival_12s"] = bool(hs["survived_12s"])
                if info["survival_12s"]:
                    r += 5.0
                else:
                    info["term"] = "HOLD_DROP"
            else:
                # Train proxy: brief closed-grip hold (0.5 s), not counted as learned policy
                from data_generation.oracles.plan_c.future_trajectory import hold_action

                ok = True
                for _ in range(25):
                    step_legal(sim, hold_action(1.0))
                    if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                        ok = False
                        break
                info["survival_12s"] = False  # unknown in train; set at eval
                info["survival_proxy_0p5s"] = bool(ok)
                if ok:
                    r += 2.0
                else:
                    info["term"] = "HOLD_DROP"
        elif self._step_i >= self.max_steps:
            truncated = True
            info["term"] = "TIMEOUT"

        info["stable"] = bool(self._mem.stable)
        info["lift_mode"] = bool(self._mem.lift_mode)
        obs = observe(sim, self._mem, self._prev_a)
        return obs, float(r), bool(terminated), bool(truncated), info
