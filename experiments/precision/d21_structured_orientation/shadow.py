"""D21: step-wise shadow of the production to_UP / return_DOWN tilt laws.

Re-implements, as an explicit per-step state machine, the control flow of
``run_fixed_axis_tilt`` (protected_rotation.py) and ``run_tilt_phase`` (open_axis.py) using the production
helper functions unchanged (scheduled_rate, contact_rate_guard, HoldModeGrip, height hold ...).
Production code is never modified. The state machine can run the analytic Oracle rotation law or accept a
``rot_fn(features) -> a[3:6]`` override (neural rotation channels); translation, grip, completion guards and
stage logic stay analytic in both cases.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from controllers.recovery.action_map import W_MAX
from data_generation.oracles.precision.corrections.orientation import _height_hold_v_hand
from data_generation.oracles.precision.mechanics.dual_loop import DT, make_action, sample_state
from data_generation.oracles.precision.mechanics.open_axis import (
    DOWN,
    UP,
    gates,
    project_out_roll,
    tilt_omega_toward,
    u_open_world,
    world_omega_to_body,
)
from data_generation.oracles.precision.mechanics.reverse_rotation import HoldModeGrip
from data_generation.oracles.precision.mechanics.rotation_braking import (
    braking_distance_deg,
    contact_rate_guard,
    scheduled_rate,
)
from data_generation.oracles.precision.mechanics.support_verification import classify_contact_mode
from data_generation.oracles.precision.state import FN_HOLD, Z_ABORT
from envs.outcomes.horizon_outcome import recovery_failed
from envs.outcomes.support_drop import latched
from evaluation.grasp_geometry import hand_R

SUBPHASE_TO_VARIANT = {
    "dzIn_to_UP": "to_UP_fixed",
    "dzIn_to_UP_adaptive_fallback": "to_UP_adaptive",
    "dzIn_return_DOWN_neg_up_axis": "return_neg_up_axis",
    "dzIn_return_DOWN": "return_support_fixed",
    "dzIn_return_DOWN_adaptive_fallback": "return_adaptive",
}
VARIANT_SUBMODE = {
    "to_UP_fixed": "to_UP", "to_UP_adaptive": "to_UP",
    "return_neg_up_axis": "return_DOWN", "return_support_fixed": "return_DOWN", "return_adaptive": "return_DOWN",
}
# PrecisionConfig defaults used by correct_dz_inward / _support_tilt (verified by action reproduction).
_C, _P, _F, _A = 0.18, 0.24, 0.06, 0.35
VARIANT_PARAMS: dict[str, dict[str, Any]] = {
    "to_UP_fixed": dict(kind="fixed", target=UP, cruise=_C, peak=_P, floor=_F, accel=_A, tol=12.0, boost=0.08,
                        kp=7.0, pre=0.0, fn_hold=FN_HOLD),
    "return_neg_up_axis": dict(kind="fixed", target=DOWN, cruise=_C * 0.85, peak=_P * 0.85, floor=_F, accel=_A,
                               tol=8.0, boost=0.12, kp=10.0, pre=0.25, fn_hold=16.0),
    "return_support_fixed": dict(kind="fixed", target=DOWN, cruise=_C * 0.85, peak=_P * 0.85, floor=_F, accel=_A,
                                 tol=8.0, boost=0.12, kp=9.0, pre=0.25, fn_hold=FN_HOLD),
    "to_UP_adaptive": dict(kind="adaptive", target=UP, rate=min(_C, 0.14), tol=7.0, boost=0.08, kp=6.5),
    "return_adaptive": dict(kind="adaptive", target=DOWN, rate=min(_C, 0.14) * 0.75, tol=7.0, boost=0.12, kp=8.5),
}
VARIANT_IDX = {  # one-hot slot within a submode controller (controller-mode identity)
    "to_UP_fixed": 0, "to_UP_adaptive": 2, "return_neg_up_axis": 0, "return_support_fixed": 1, "return_adaptive": 2,
}
MAX_ROT_STEPS = int(18.0 / DT)

STAGES = ("prelift", "rot", "settle")

PHYS_NAMES = (
    ["u_x", "u_y", "u_z", "hx_x", "hx_y", "hx_z"]
    + [f"Rdes_{i}{j}" for i in range(3) for j in range(3)]
    + ["w_x", "w_y", "w_z", "v_rel_norm", "Fn_z_L", "Fn_z_R", "ang_err_deg"]
)
STATE_NAMES = ["st_prelift", "st_rot", "st_settle", "brake_latched_prev", "t_stage_s", "rate_mem",
               "var_0", "var_1", "var_2", "side_L", "side_R", "side_none"]
REF_NAMES = ["axis0_x", "axis0_y", "axis0_z", "sign", "ang0_deg"]
D_PHYS, D_STATE, D_REF = len(PHYS_NAMES), len(STATE_NAMES), len(REF_NAMES)


def _unit(v) -> np.ndarray:
    a = np.asarray(v, float).reshape(3)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-12 else np.zeros(3)


def _ang_deg(u: np.ndarray, t: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(u, t), -1.0, 1.0))))


class TiltController:
    """Per-step production tilt law (fixed-axis or adaptive) with optional neural rotation override."""

    def __init__(self, sim, variant: str, ref: Any, *, axis_w=None, sign: float | None = None,
                 side_hint: str | None = None, abort_on_fail: bool = False, strict_contact: bool = False,
                 P_override: dict[str, Any] | None = None) -> None:
        P = dict(VARIANT_PARAMS[variant])
        if P_override:  # D22: live episode-specific primitive arguments (never changes the control law)
            P.update(P_override)
        self.variant, self.P, self.kind = variant, P, P["kind"]
        self.ref = ref
        self.abort_on_fail = abort_on_fail
        self.strict_contact = strict_contact  # production: any non-bilateral step is a contact-loss failure
        self.t = _unit(P["target"])
        self.going_up = float(np.dot(self.t, UP)) > 0.9
        self.hand_id = sim.ids.hand_body
        self.obj_id = sim.ids.object_body
        st0 = sample_state(sim)
        self.hold = HoldModeGrip(fn_hold=P["fn_hold"] if self.kind == "fixed" else FN_HOLD)
        self.hold.reset(st0["fn_tot"])
        u0 = u_open_world(sim)
        self.stage = "prelift" if (self.kind == "fixed" and int(max(0.0, P["pre"]) / DT) > 0) else "rot"
        self.k = 0  # counter inside current stage
        self.fail: str | None = None
        self.stop_reason: str | None = None
        self.done = False
        self.n_actions = 0
        self._post: str | None = None
        self.nonbil_total = 0
        self.nonbil_consec = 0
        self.max_consec = 0
        self.first_nonbil: int | None = None
        self.lost_low = 0
        if self.kind == "fixed":
            self.axis0 = _unit(axis_w)
            self.sign = float(sign)
            self.ang0 = _ang_deg(u0, self.t)
            self.side = side_hint or classify_contact_mode(sim).get("support_side")
            z0 = float(sim.data.xpos[self.obj_id][2])
            self.z_cmd = z0 + float(P["boost"])
            self.z0 = z0
            self.n_pre = int(max(0.0, P["pre"]) / DT)
            self.short_bias = float(max(5.0, 0.40 * P["tol"])) if self.going_up else 0.0
            self.soft_zero = float(max(self.short_bias, 0.55 * P["tol"]))
            self.braking = False
            self.crossed = False
            self.min_ang = self.ang0
            self.prev_ang_fd = self.ang0
            self.settle_n = 18 if self.going_up else 12
            self.rate_mem = 0.0
        else:
            self.axis0 = np.zeros(3)
            self.sign = 0.0
            self.ang0 = 0.0
            self.side = None
            self.z_ref = float(sim.data.xpos[self.obj_id][2]) + float(P["boost"])
            self.rate_mem = float(P["rate"])
            self.braking = False
            self.settle_n = 8
            self.n_pre = 0
        self.last: dict[str, Any] = {}
        self._relatch_z = False
        self._ang_pre = 1e9
        self.last_bil = True

    # ------------------------------------------------------------------ committed executed action
    def commit(self, a_exec) -> None:
        """Committed controller memory: the force-controller integrator equals the last executed grip action."""
        self.hold.ctl.a = float(np.clip(float(np.asarray(a_exec, float)[6]), self.hold.ctl.a_min, self.hold.ctl.a_max))

    # ------------------------------------------------------------------ copy
    def clone(self) -> "TiltController":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ features (pre-action only)
    def features(self, sim, stage: str, st: dict, m: dict) -> dict[str, np.ndarray]:
        u = u_open_world(sim)
        hx = np.asarray(hand_R(sim), float)[:, 0]
        Rd = np.array(sim.fsm.r_des, float).reshape(3, 3).ravel()
        w = np.asarray(sim.data.cvel[self.hand_id][0:3], float)
        phys = np.concatenate([
            u, hx, Rd, w,
            [float(st["v_rel_norm"]), float(m.get("Fn_z_L") or 0.0), float(m.get("Fn_z_R") or 0.0),
             _ang_deg(u, self.t)],
        ])
        oh = np.zeros(3)
        oh[STAGES.index(stage)] = 1.0
        var = np.zeros(3)
        var[VARIANT_IDX[self.variant]] = 1.0
        side = np.array([self.side == "L", self.side == "R", self.side not in ("L", "R")], float)
        t_stage = self.k * DT
        state = np.concatenate([oh, [float(self.braking), t_stage, float(self.rate_mem)], var, side])
        refs = np.concatenate([self.axis0, [self.sign, self.ang0]])
        return {"phys": phys.astype(np.float32), "state": state.astype(np.float32),
                "refs": refs.astype(np.float32)}

    # ------------------------------------------------------------------ post-step failure checks
    def _post_check(self, sim) -> None:
        if self._post is None or self.done:
            self._post = None
            return
        kind = self._post
        self._post = None
        st2 = sample_state(sim)
        bil = bool(st2.get("bilateral"))
        self.last_bil = bil
        lat = bool(latched(sim))
        zlow = float(sim.data.xpos[self.obj_id][2]) < Z_ABORT
        if bil:
            self.nonbil_consec = 0
        else:
            self.nonbil_total += 1
            self.nonbil_consec += 1
            self.max_consec = max(self.max_consec, self.nonbil_consec)
            if self.first_nonbil is None:
                self.first_nonbil = self.n_actions
        if self.kind == "adaptive":
            failed, self.lost_low = recovery_failed(sim, self.ref, self.lost_low)
            if failed or lat:
                self._set_fail("contact_loss")
                return
        elif lat:
            self._set_fail("contact_loss")
            return
        if self.strict_contact:
            if not bil:
                self._set_fail("contact_loss")
                return
        elif self.nonbil_consec > 5:
            self._set_fail("contact_loss_tol5")
            return
        if zlow and kind == "rot":
            self._set_fail("world_height")
            return
        if self.kind == "adaptive" and kind == "rot" and self._ang_pre <= self.P["tol"]:
            self.stop_reason = "in_tolerance"  # production: `if ang_err <= ang_tol: break` after the step
            self._to_settle()

    def _set_fail(self, why: str) -> None:
        self.fail = why
        if self.abort_on_fail:
            self.done = True
            self.stage = "done"
        else:
            self._to_settle()

    def _to_settle(self) -> None:
        self.stage = "settle"
        self.k = 0

    # ------------------------------------------------------------------ main entry
    def next_action(self, sim, rot_fn: Callable[[dict], np.ndarray] | None = None,
                    want_expert: bool = True) -> np.ndarray | None:
        """Return the 7-D action for this step, or None when the primitive has finished."""
        self._post_check(sim)
        while not self.done:
            if self.stage == "prelift":
                a = self._act_prelift(sim, rot_fn, want_expert)
            elif self.stage == "rot":
                a = self._act_rot_fixed(sim, rot_fn, want_expert) if self.kind == "fixed" \
                    else self._act_rot_adaptive(sim, rot_fn, want_expert)
            elif self.stage == "settle":
                a = self._act_settle(sim, rot_fn, want_expert)
            else:
                break
            if a is not None:
                self.n_actions += 1
                return a
        self.done = True
        return None

    def _finish_action(self, sim, rot_fn, stage, st, m, a_t, a_g, wb_expert) -> np.ndarray:
        feats = self.features(sim, stage, st, m)
        if rot_fn is not None:
            a_rot = np.asarray(rot_fn(feats), float).reshape(3)
        else:
            a_rot = wb_expert
        a = make_action(a_t, a_rot, a_g)
        self.last = {"feats": feats, "a_expert_rot": np.asarray(wb_expert, float).copy(), "stage": stage,
                     "ang_err": float(feats["phys"][-1])}
        return a

    # ------------------------------------------------------------------ stages
    def _act_prelift(self, sim, rot_fn, want_expert):
        st = sample_state(sim)
        m = classify_contact_mode(sim)
        a_g, _, _ = self.hold.step(st)
        a_t = _height_hold_v_hand(sim, self.z_cmd, kp=self.P["kp"])
        a = self._finish_action(sim, rot_fn, "prelift", st, m, a_t, a_g, np.zeros(3))
        # production prelift check: latched or not bilateral -> contact_loss (non-bilateral strict)
        self.k += 1
        if self.k >= self.n_pre:
            self.stage = "rot"
            self.k = 0
            self._relatch_z = True  # z0 / z_cmd are re-latched from the post-pre-lift state
        self._post = "pre"
        return a

    def _act_rot_fixed(self, sim, rot_fn, want_expert):
        P = self.P
        if self._relatch_z:
            self._relatch_z = False
            self.z0 = float(sim.data.xpos[self.obj_id][2])
            self.z_cmd = max(self.z0 + float(P["boost"]), Z_ABORT + 0.06)
        i = self.k
        if i >= MAX_ROT_STEPS:
            self.stop_reason = self.stop_reason or "timeout"
            self._set_fail("timeout")
            return None
        t = self.t
        u = u_open_world(sim)
        ang = _ang_deg(u, t)
        alpha = float(gates(sim)["alpha_up_deg"])
        t_s = i * DT
        braking_prev = self.braking
        if ang < self.min_ang:
            self.min_ang = ang
        if self.going_up and alpha < -0.5:
            self.crossed = True
        w_world = np.asarray(sim.data.cvel[self.hand_id][0:3], float)
        omega_along = float(np.dot(w_world, self.axis0))
        omega_cvel = max(0.0, self.sign * omega_along)
        omega_fd = max(0.0, float(np.radians(self.prev_ang_fd - ang)) / float(DT))
        self.prev_ang_fd = ang
        omega_closing = max(omega_cvel, omega_fd)
        coast = braking_distance_deg(omega_closing, decel_rad_s2=0.9 if self.going_up else 1.8,
                                     margin_deg=8.0 if self.going_up else 1.5)
        aim_remain = float(ang - self.short_bias) if self.going_up else float(ang)
        if (not self.braking) and aim_remain <= coast:
            self.braking = True
            self.stop_reason = self.stop_reason or "velocity_brake"
        if self.going_up and ang <= max(self.short_bias, self.soft_zero):
            self.braking = True
            self.stop_reason = self.stop_reason or "stop_short_of_vertical"
        if (not self.going_up) and ang <= P["tol"]:
            self.stop_reason = self.stop_reason or "in_tolerance"
            self._to_settle()
            return None
        if self.min_ang <= P["tol"] + 3.0 and ang > self.min_ang + 1.5:
            self.braking = True
            self.stop_reason = "overshoot_latch"
            self._to_settle()
            return None
        if self.going_up and self.crossed:
            self.braking = True
            self.stop_reason = "crossed_vertical"
            self._to_settle()
            return None
        st = sample_state(sim)
        m = classify_contact_mode(sim)
        rate = 0.0
        if self.braking:
            if omega_closing > 0.06:
                wb = world_omega_to_body(sim, -0.35 * omega_along * self.axis0)
            else:
                wb = np.zeros(3)
            if omega_closing < 0.05 and ang <= P["tol"] + 1.0:
                self.stop_reason = self.stop_reason or "brake_settled"
                a_g, _, _ = self.hold.step(st)
                zb = max(float(P["boost"]), 0.08)
                z_tgt = max(self.z0 + zb, Z_ABORT + 0.05)
                a_t = _height_hold_v_hand(sim, z_tgt, kp=P["kp"])
                a = self._finish_action_prev(sim, rot_fn, "rot", st, m, a_t, a_g, wb, braking_prev)
                self._to_settle()  # production breaks without post-step check
                return a
        else:
            rate = scheduled_rate(t_s=t_s, ang_err_deg=ang, ang0_deg=self.ang0, cruise=P["cruise"],
                                  peak=P["peak"], floor=P["floor"], accel_s=P["accel"],
                                  brake_deg=self.soft_zero, braking_latched=False)
            if want_expert or rot_fn is None:
                rate, _ = contact_rate_guard(sim, rate, support_side=self.side, floor=P["floor"])
            wb = np.zeros(3) if rate <= 1e-6 else world_omega_to_body(
                sim, project_out_roll(self.axis0 * (self.sign * float(W_MAX) * rate), u))
        zb = float(P["boost"])
        if ang < 100.0:
            zb = max(zb, 0.08)
        if ang < 40.0:
            zb = max(zb, 0.10)
        z_tgt = max(self.z0 + zb, Z_ABORT + 0.05)
        a_g, _, _ = self.hold.step(st)
        a_t = _height_hold_v_hand(sim, z_tgt, kp=P["kp"])
        a = self._finish_action_prev(sim, rot_fn, "rot", st, m, a_t, a_g, wb, braking_prev)
        self.k += 1
        self._post = "rot"
        return a

    def _finish_action_prev(self, sim, rot_fn, stage, st, m, a_t, a_g, wb, braking_prev):
        """Same as _finish_action but features carry the *previous-iteration* brake latch (pre-action state)."""
        cur = self.braking
        self.braking = braking_prev
        try:
            return self._finish_action(sim, rot_fn, stage, st, m, a_t, a_g, wb)
        finally:
            self.braking = cur

    def _act_rot_adaptive(self, sim, rot_fn, want_expert):
        P = self.P
        i = self.k
        if i >= MAX_ROT_STEPS:
            self.stop_reason = "timeout"
            self._set_fail("timeout")
            return None
        w_body, ang_err, decomp = tilt_omega_toward(sim, self.t, self.rate_mem)
        u = u_open_world(sim)
        ow = np.array(sim.fsm.r_des, float).reshape(3, 3) @ w_body
        ow = project_out_roll(ow, u)
        wb = world_omega_to_body(sim, ow)
        st = sample_state(sim)
        m = classify_contact_mode(sim)
        feats_rate = float(self.rate_mem)
        vrel = float(st["v_rel_norm"])
        # rate memory update happens after the command is formed (production order)
        if vrel > 0.008:
            self.rate_mem = max(0.06, self.rate_mem * 0.9)
        elif vrel < 0.003:
            self.rate_mem = min(float(P["rate"]), self.rate_mem * 1.01)
        a_g, _, _ = self.hold.step(st)
        a_t = _height_hold_v_hand(sim, self.z_ref, kp=P["kp"])
        keep = self.rate_mem
        self.rate_mem = feats_rate
        a = self._finish_action(sim, rot_fn, "rot", st, m, a_t, a_g, wb)
        self.rate_mem = keep
        self._ang_pre = float(ang_err)
        self.k += 1
        self._post = "rot"
        return a

    def _act_settle(self, sim, rot_fn, want_expert):
        P = self.P
        if self.k >= self.settle_n:
            self.done = True
            self.stage = "done"
            return None
        st = sample_state(sim)
        m = classify_contact_mode(sim)
        a_g, _, _ = self.hold.step(st)
        if self.kind == "fixed":
            w_act = np.asarray(sim.data.cvel[self.hand_id][0:3], float)
            omega_along = float(np.dot(w_act, self.axis0))
            if self.going_up and float(gates(sim)["alpha_up_deg"]) < -0.5:
                self.crossed = True
            wb = world_omega_to_body(sim, -0.45 * omega_along * self.axis0) if abs(omega_along) > 0.04 \
                else np.zeros(3)
            a_t = _height_hold_v_hand(sim, self.z_cmd, kp=P["kp"])
        else:
            wb = np.zeros(3)
            a_t = _height_hold_v_hand(sim, self.z_ref, kp=P["kp"])
        a = self._finish_action(sim, rot_fn, "settle", st, m, a_t, a_g, wb)
        self.k += 1
        return a

    # ------------------------------------------------------------------ outcome
    def outcome(self, sim) -> dict[str, Any]:
        u = u_open_world(sim)
        ang1 = _ang_deg(u, self.t)
        bil = bool(sample_state(sim).get("bilateral"))
        alpha = float(gates(sim)["alpha_up_deg"])
        crossed = bool(getattr(self, "crossed", False)) or (self.going_up and alpha < -0.5)
        if self.kind == "fixed":
            ok = self.fail is None and ang1 <= self.P["tol"] + 2.0 and bil
        else:  # run_tilt_phase: ok = fail is None and bilateral (tolerance enforced by the exit condition)
            ok = self.fail is None and bil
        if self.going_up and crossed and self.kind == "fixed":
            ok = False
        return {"ok": bool(ok), "ang1_deg": ang1, "alpha_deg": alpha, "bilateral": bil, "fail": self.fail,
                "stop_reason": self.stop_reason, "crossed": crossed, "n_actions": self.n_actions}


def step_controller(sim, ctrl: TiltController, step_fn, rot_fn=None, want_expert: bool = True):
    """One production-faithful step: ctrl -> action -> step_fn(sim, a). Returns action or None."""
    a = ctrl.next_action(sim, rot_fn=rot_fn, want_expert=want_expert)
    if a is None:
        return None
    step_fn(sim, a)
    return a
