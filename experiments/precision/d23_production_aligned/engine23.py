"""D23 engine = D22 live-composition engine (verbatim hooks) + D23 additions (marked ``D23``):
slip/return entry capture, 46-D pre vector (contact counts), per-step rotation features, grip noise, AR(1) noise,
retrained return_DOWN models (R2/R3, categorical inputs unscaled).

D22 live-composition engine.

Runs the *unmodified production* ``run_precision`` -> ``correct_dz_inward`` execution path and installs neural action
providers inside the production primitives by intercepting ``step_legal`` (no production file is edited):

* every ``step_legal`` call is made by production with the Oracle action it computed from its own state;
* a provider may overwrite selected action channels *in place* (so production's own bookkeeping, e.g. the returned
  action tape used by the verified reverse-UP candidate, records the action that was really executed);
* rollbacks are tracked through ``take_capture``/``restore_capture`` so that only committed transitions are kept;
* execution stops at the CORRECT_DZ_INWARD skill boundary (after production's own legacy-retry decision).

Providers (frozen D20/D21 checkpoints, no training):
  * to_UP / return_DOWN rotation channels a[3:6]  (D21 reference-conditioned MLPs, features from the verified
    per-step production shadow run in lock-step with the live primitive);
  * slip_dualloop a[0:3] (D20 Motion MLP) and a[6] (D20 absolute / incremental grip MLP) with the validated
    committed-memory update ``ctl.force.a <- executed grip``.
Everything else (translation, grip outside slip, all guards/latches/selection/rollback logic) is production code.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

import data_generation.oracles.precision.corrections.axial_inward as ai_mod
import data_generation.oracles.precision.mechanics.axial_sliding as as_mod
import data_generation.oracles.precision.mechanics.dual_loop as dl
import data_generation.oracles.precision.mechanics.open_axis as oa_mod
import data_generation.oracles.precision.mechanics.protected_rotation as pr_mod
import envs.simulation.capture as cap_mod
import envs.step_legal as sl_mod
from controllers.recovery.action_map import W_MAX
from data_generation.oracles.precision.mechanics.dual_loop import make_action, sample_state
from data_generation.oracles.precision.mechanics.open_axis import DOWN, UP
from data_generation.oracles.precision.residuals import measure_errors
from data_generation.oracles.precision.state_machine import run_precision
from envs.outcomes.support_drop import latched
from experiments.precision.d15_skill_specialized_imitation.on_policy_recorder import (
    _cap_sig,
    _patch_fn,
    _unpatch_fn,
)
from experiments.precision.d16_dz_submode_feedback.paths import SUBPHASE_TO_SUBMODE
from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys
from experiments.precision.d18_slip_dagger.dualloop_local import restore_d18_ic
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d20_structured_feedback.common import (
    A_MAX, A_MIN, DA_MAX, D20_CKPT, grip_execute, grip_features, motion_features,
)
from experiments.precision.d20_structured_feedback.common import load_ckpt as load_d20
from experiments.precision.d21_structured_orientation.common import D21_CKPT
from experiments.precision.d21_structured_orientation.common import load_ckpt as load_d21
from experiments.precision.d21_structured_orientation.shadow import (
    SUBPHASE_TO_VARIANT,
    TiltController,
)

ROOT_FN = "run_precision"
PROBE_FNS = (
    "check_stage1_eligible", "entry_gate", "probe_direct_handoff", "evaluate_handoff_with_axis",
    "select_support_aware_tilt_axis", "short_axis_rollout", "hold_and_confirm_stable",
    "select_horizontal_sliding_roll", "pivot_segment_metrics", "primitive_contact_pivot",
)
KEEP_FRAMES = ("correct_dz_inward", "run_goal_aware_axial_slip", "run_staged_axial_slip", "run_fixed_axis_tilt",
               "run_tilt_phase", "settle_hold", "_try_reverse_up_actions", "restore_fingertips_down",
               "_prep_support_for_flip", "_support_tilt")
NEURAL_SUBMODES = ("to_UP", "slip_dualloop", "return_DOWN")


_ROT_FEAT_NAMES = (["u0", "u1", "u2", "hx0", "hx1", "hx2"] + [f"Rd{i}" for i in range(9)] + ["w0", "w1", "w2", "vrel", "FnzL", "FnzR", "ang"]
                   + ["st_prelift", "st_rot", "st_settle", "brake", "t_stage", "rate_mem", "var0", "var1", "var2",
                      "side_L", "side_R", "side_none"] + ["ax0", "ax1", "ax2", "sign", "ang0"])
_CONST_CACHE: dict[int, np.ndarray] = {}


def _const_dims(model) -> np.ndarray:
    """Input dims that are constant in the checkpoint's training data (x_sd clamped to 1e-3): the validated domain pins them."""
    k = id(model)
    if k not in _CONST_CACHE:
        _CONST_CACHE[k] = np.nonzero(model.x_sd.numpy().ravel() <= 1.01e-3)[0]
    return _CONST_CACHE[k]


class SnapStop(BaseException):
    """Diagnostic only: stop the live run once the submode-entry capture of the target invocation is saved."""


class SkillBoundary(BaseException):
    """Raised after production's CORRECT_DZ_INWARD decision (incl. its own legacy retry) to stop at the skill boundary."""


# --------------------------------------------------------------------------------------------- arms
@dataclass(frozen=True)
class Arm:
    name: str
    rot: bool = False           # D21 rotation MLPs on to_UP / return_DOWN
    slip: bool = False          # D20 motion + grip MLP on slip_dualloop
    grip: str = "abs"           # D20 grip head: "abs" | "inc"
    seed: int = 0
    assembly: bool = False      # identity test: run every neural code path with a *perfect* network (= production action)
    gate: bool = True           # validated-domain gate for the D21 rotation networks (False only for the ungated probe)
    mask: bool = False          # secondary arms: hold training-constant input dims at their training constants (feature masking)
    zlog: bool = False          # load checkpoints only to log network-input z-scores on Oracle rows (no action change)
    snap: bool = False          # identity test only: remove float32 re-rounding of the grip (|delta|<=2.5e-7) in assembly mode
    noise: float = 0.0          # diagnostic control: Gaussian noise (normalised units) on Oracle to_UP rotation channels
    damp: int = 0               # Part F only: 1 = analytic (production) rotation action during settle stage, 2 = also while brake-latched
    # ---- D23
    rot_down: bool = True       # D21/R network active on return_DOWN when rot=True (False -> Oracle return_DOWN)
    up_var: str = "both"        # which to_UP variants the network drives: both | fixed | adaptive
    rot_up: bool = True         # D21 to_UP network active when rot=True (False -> Oracle to_UP, network only on return_DOWN)
    rd_model: str = "d21"       # return_DOWN rotation model: d21 | r2 | r3
    noise_corr: float = 0.0     # AR(1) coefficient of the to_UP rotation noise (0 = white); stationary std stays `noise`
    gnoise: float = 0.0         # Gaussian noise (normalised units) on the slip grip command a[6] (Oracle controller)
    gnoise_corr: float = 0.0    # AR(1) coefficient of the grip noise
    log_x: bool = False         # store the 39-D rotation feature vector of every rotation row
    cap_slip: bool = False      # store slip-primitive entry (blob, kwargs, previous action, tape length)
    cap_ret: bool = False       # store return_DOWN primitive entries
    # ---- D23 post-review fixes (defaults keep every D23 result unchanged)
    noise_var: str = "both"     # which to_UP variants the Gaussian rotation noise perturbs: both | adaptive | fixed
    cap_up: bool = False        # store to_UP primitive entries (fixed / adaptive)


ARMS = {
    "O": Arm("O"),
    "A": Arm("A", rot=True),
    "B": Arm("B", slip=True, grip="abs"),
    "C": Arm("C", rot=True, slip=True, grip="abs"),
    "D": Arm("D", rot=True, slip=True, grip="inc"),
    "Z": Arm("Z", zlog=True),
    "Zm": Arm("Zm", zlog=True, mask=True),
    "Am": Arm("Am", rot=True, mask=True),
    "Cm": Arm("Cm", rot=True, slip=True, grip="abs", mask=True),
    "Dm": Arm("Dm", rot=True, slip=True, grip="inc", mask=True),
    "N": Arm("N"),
}


def arm_with_seed(name: str, seed: int, assembly: bool = False, snap: bool = False, noise: float = 0.0,
                  damp: int = 0, gate: bool = True, **over) -> Arm:
    a = ARMS[name]
    kw = dict(name=a.name, rot=a.rot, slip=a.slip, grip=a.grip, seed=int(seed), assembly=assembly, gate=bool(gate),
              zlog=a.zlog, snap=snap, noise=float(noise), damp=int(damp), mask=a.mask)
    kw.update(over)
    return Arm(**kw)


class ColModel:
    """D23: retrained return_DOWN network that reads a column subset of the 39-D rotation feature vector."""

    def __init__(self, net, cols) -> None:
        self.net, self.cols = net, np.asarray(cols, int)
        mu = np.zeros(39, np.float32)
        sd = np.ones(39, np.float32)
        mu[self.cols] = net.x_mu.numpy().ravel()
        sd[self.cols] = net.x_sd.numpy().ravel()
        self.x_mu, self.x_sd = torch.as_tensor(mu), torch.as_tensor(sd)

    def predict(self, x):
        return self.net.predict(np.asarray(x, np.float32)[:, self.cols])


_MODEL_CACHE: dict[tuple, Any] = {}


def models_for(arm: Arm) -> dict[str, Any]:
    key = (arm.seed, arm.rd_model)
    if key not in _MODEL_CACHE:
        m = {}
        for sub in ("to_UP", "return_DOWN"):
            m[sub] = load_d21(D21_CKPT / f"{sub}_ref_seed{arm.seed}.pt")[0]
        for k in ("motion", "abs", "inc"):
            m[k] = load_d20(D20_CKPT / f"{k}_seed{arm.seed}.pt")
        if arm.rd_model in ("r2", "r3"):
            from experiments.precision.d23_production_aligned.paths import D23_CKPT
            net, meta = load_d21(D23_CKPT / f"return_DOWN_{arm.rd_model}_seed{arm.seed}.pt")
            m["return_" + arm.rd_model] = ColModel(net, meta["cols"])
        _MODEL_CACHE[key] = m
    return _MODEL_CACHE[key]


# --------------------------------------------------------------------------------------------- context
_FORCE_IN_SKILL = [False]   # Part F continuations call the production primitive directly (no correct_dz_inward frame)


def _infer(depth: int = 2) -> dict[str, Any]:
    f = sys._getframe(depth)
    names: list[str] = []
    frames: dict[str, Any] = {}
    for _ in range(70):
        if f is None:
            break
        n = f.f_code.co_name
        names.append(n)
        if n in KEEP_FRAMES and n not in frames:
            frames[n] = f
        if n == ROOT_FN:
            break
        f = f.f_back
    probe = next((p for p in PROBE_FNS if p in names), None)
    if "correct_dz_inward" not in names and not _FORCE_IN_SKILL[0]:
        return {"sub": "pre_skill", "probe": probe, "frames": frames}
    # identical sub-phase labelling rules to the D15 recorder (so labels match the D17 dataset)
    sub = "dzIn_pre_slip_hold"
    if "_prep_support_for_flip" in names:
        sub = "dzIn_shallow_s1_tip"
        for n in ("run_tilt_phase", "run_roll_phase"):
            fr = frames.get(n)
            if fr is not None:
                sub = str(fr.f_locals.get("phase") or n)
                break
    elif "run_fixed_axis_tilt" in names:
        sub = str(frames["run_fixed_axis_tilt"].f_locals.get("phase") or "dzIn_fixed_axis_tilt")
    elif "_try_reverse_up_actions" in names:
        sub = "dzIn_return_DOWN_reverse"
    elif "restore_fingertips_down" in names:
        sub = "dzIn_return_DOWN_restore"
    elif "run_tilt_phase" in names:
        sub = str(frames["run_tilt_phase"].f_locals.get("phase") or "dzIn_tilt")
    elif "run_goal_aware_axial_slip" in names or "run_staged_axial_slip" in names:
        fr = frames.get("run_goal_aware_axial_slip")
        if fr is not None:
            loc = fr.f_locals
            if "ctl2" in loc and loc.get("nudged"):
                sub = "dzIn_slip_nudge"
            elif "hold" in loc:
                sub = "dzIn_slip_exit_hold"
            elif "ctl_b" in loc:
                sub = "dzIn_slip_brake_regrip"
            else:
                sub = "dzIn_slip_dualloop"
        else:
            sub = "dzIn_slip_staged"
    elif "settle_hold" in names:
        sub = "dzIn_post_slip_settle" if frames["correct_dz_inward"].f_lineno < 400 else "dzIn_exit_settle"
    return {"sub": sub, "probe": probe, "frames": frames}


def submode_of(sub: str) -> str:
    if sub == "pre_skill":
        return "pre_skill"
    return SUBPHASE_TO_SUBMODE.get(sub, "other:" + sub)


# --------------------------------------------------------------------------------------------- records
@dataclass
class StepRec:
    sub: str
    probe: str | None
    pre: np.ndarray | None
    a_prod: np.ndarray
    a_exec: np.ndarray
    nmask: int = 0                      # bit i set -> channel i written by a network
    tag: str = ""                       # provider tag ("" = production Oracle / analytic)
    bil: bool = True                    # post-step bilateral
    lat: bool = False                   # post-step support-drop latch
    zmax: float = float("nan")          # max |z| of network inputs vs the checkpoint's training normalisation
    stage: str = ""                     # rotation-controller stage (prelift/rot/settle) for rotation rows
    ang: float = float("nan")           # rotation-controller angle error to target (deg), pre-action
    brk: bool = False                   # brake latch active (post-decision)
    inv_id: int = -1
    audit: tuple = ()                   # (rot_err, trans_err, grip_err) shadow-vs-production audit
    t: float = 0.0                      # sim time before the step
    mem: tuple | None = None            # slip DualLoop pre-step memory (fn_target, fn_filt, a, stick, slip)
    x: np.ndarray | None = None         # D23: 39-D rotation feature vector (pre-action)
    npost: tuple = ()                   # D23: post-step (nL, nR) contact counts
    amin: float = float("nan")          # D23: live controller grip lower bound (slip rows)
    amax: float = float("nan")


@dataclass
class Invocation:
    id: int
    kind: str                           # "fixed" | "tilt" | "slip"
    phase: str
    kw: dict
    blob: Any
    variant: str | None = None
    eligible: bool = False
    fallback_reason: str | None = None
    shadow: TiltController | None = None
    n_steps: int = 0
    n_desync: int = 0
    start_tape: int = 0
    refs: dict | None = None
    capture: Any = None
    last_net: np.ndarray | None = None
    result: dict | None = None
    t0: float = 0.0
    entry_pre: np.ndarray | None = None
    exit_pre: np.ndarray | None = None


def pre_vec(sim) -> np.ndarray:
    rp = extract_raw_phys(sim)
    ho = np.asarray(sim.data.cvel[sim.ids.hand_body][0:3], np.float32)
    oq = np.asarray(sim.data.xquat[sim.ids.object_body], np.float32)
    hq = np.asarray(sim.data.xquat[sim.ids.hand_body], np.float32)
    st = sample_state(sim)
    return np.concatenate([rp, ho, oq, hq, [float(st["fn_tot"]), float(bool(st["bilateral"])),
                                            float(st.get("nL", -1)), float(st.get("nR", -1))]]).astype(np.float32)


PRE_NAMES = (
    ["obj_z", "hand_z", "fn_L", "fn_R", "ft_L", "ft_R", "Fnz_L", "Fnz_R", "Ftz_L", "Ftz_R",
     "v_rel_x_mm_s", "v_rel_y_mm_s", "v_along_mm_s", "e_x_mm", "e_y_mm", "e_z_mm", "w_rel_x", "w_rel_y", "w_rel_z",
     "hx_x", "hx_y", "hx_z", "u_x", "u_y", "u_z", "uo_x", "uo_y", "uo_z", "rd_x", "rd_y", "rd_z",
     "hw_x", "hw_y", "hw_z", "oq_w", "oq_x", "oq_y", "oq_z", "hq_w", "hq_x", "hq_y", "hq_z", "fn_tot", "bil", "nL", "nR"]
)
PIDX = {n: i for i, n in enumerate(PRE_NAMES)}


def _res_summary(r) -> dict:
    if not isinstance(r, dict):
        return {"ok": None}
    return {k: (v if isinstance(v, (str, int, float, bool, type(None))) else None)
            for k, v in r.items() if k in ("ok", "reason", "phase", "failure_code", "stop_reason", "elapsed_s",
                                           "n_steps", "disp_along_mm", "ang_err_deg", "branch")}


class Engine:
    """One production CORRECT_DZ_INWARD execution with hooks installed."""

    def __init__(self, env, arm: Arm, *, audit: bool = True, stop: bool = True, observer_only: bool = False) -> None:
        self.env, self.arm, self.audit, self.stop, self.observer_only = env, arm, audit, stop, observer_only
        self.models = models_for(arm) if (arm.rot or arm.slip or arm.zlog) else None
        self.tape: list[StepRec] = []
        self.cap_id_to_len: dict[int, int] = {}
        self.sig_to_len: dict[tuple, int] = {}
        self.keep: list[Any] = []
        self.unknown_restore = 0
        self.total_calls = 0
        self.rb_events: list[dict] = []
        self.inv_stack: list[Invocation] = []
        self.invs: list[Invocation] = []
        self.dz_calls: list[dict] = []
        self.skill: dict[str, Any] | None = None
        self.final_err: dict[str, Any] | None = None
        self.desync = 0
        self.asm_viol = {"rot_range": 0, "grip_step": 0, "grip_range": 0, "frame_w": 0.0, "frame_fg": 0.0}
        self.fallbacks: dict[str, int] = {}
        self.ghost: list[dict] = []          # non-probe steps of production-native rolled-back attempts (never committed)
        self.snap_target: int | None = None
        self._rng = np.random.default_rng(int(arm.seed) * 7919 + 13)
        self.snap: dict | None = None
        self.entries: list[dict] = []        # D23: primitive-entry records (slip / return_DOWN)
        self._ar: dict[tuple, np.ndarray] = {}

    # -------------------------------------------------------------- capture tracking (committed transitions)
    def hooked_take(self, e):
        c = self.real_take(e)
        k = len(self.tape)
        self.cap_id_to_len[id(c)] = k
        self.keep.append(c)
        sg = _cap_sig(c)
        if sg is not None:
            self.sig_to_len[sg] = k
        return c

    def hooked_restore(self, e, c):
        self.real_restore(e, c)
        k = self.cap_id_to_len.get(id(c))
        if k is None:
            sg = _cap_sig(c)
            if sg is not None:
                k = self.sig_to_len.get(sg)
        if k is None:
            self.unknown_restore += 1
            return
        if k < len(self.tape):
            dropped = self.tape[k:]
            del self.tape[k:]
            n_np = sum(1 for s in dropped if s.probe is None)
            if n_np:
                self.ghost.append({"to": k, "recs": [s for s in dropped if s.probe is None]})
            self.rb_events.append({"to": k, "n": len(dropped), "n_nonprobe": n_np,
                                   "probe": dropped[0].probe if dropped[0].probe else None,
                                   "sub0": dropped[0].sub})

    # -------------------------------------------------------------- primitive wrappers (context only)
    def _push(self, kind, blob, kw, phase) -> Invocation:
        inv = Invocation(id=len(self.invs), kind=kind, phase=phase, kw=dict(kw), blob=blob,
                         start_tape=len(self.tape), capture=blob.get("capture") if isinstance(blob, dict) else None)
        if kind in ("fixed", "tilt"):
            var = SUBPHASE_TO_VARIANT.get(phase)
            inv.variant = var
            if var is None:
                inv.fallback_reason = "unsupported_variant:" + phase
            else:
                inv.eligible, inv.fallback_reason = self._domain_check(kind, var, kw)
        inv.t0 = float(self.env.sim.data.time)
        inv.entry_pre = pre_vec(self.env.sim)
        if isinstance(blob, dict) and ((kind == "slip" and self.arm.cap_slip) or (
                kind in ("fixed", "tilt") and self.arm.cap_ret and inv.variant is not None
                and not inv.variant.startswith("to_UP")) or (
                kind in ("fixed", "tilt") and self.arm.cap_up and inv.variant is not None
                and inv.variant.startswith("to_UP"))):
            self.entries.append({"inv_id": inv.id, "kind": kind, "phase": phase, "variant": inv.variant,
                                 "blob": blob, "kw": dict(kw), "tape_len": len(self.tape),
                                 "prev": np.array(getattr(self.env, "_prev", np.zeros(7)), np.float32).copy(),
                                 "t0": inv.t0, "pre": inv.entry_pre.copy()})
        self.invs.append(inv)
        self.inv_stack.append(inv)
        if self.snap_target is not None and inv.id == self.snap_target and self.snap is None:
            self.snap = {"capture": self.real_take(self.env), "blob": blob, "kw": dict(kw), "kind": kind, "phase": phase,
                         "inv_id": inv.id, "tape_len": len(self.tape)}
            raise SnapStop()
        return inv

    @staticmethod
    def _domain_check(kind: str, var: str, kw: dict) -> tuple[bool, str | None]:
        if kind == "fixed":
            if not bool(kw.get("use_speed_profile", True)):
                return False, "legacy_rate_profile"
            if abs(float(kw.get("max_time_s", 18.0)) - 18.0) > 1e-9:
                return False, "non_production_time_budget"
            tgt = UP if var.startswith("to_UP") else DOWN
            if float(np.dot(np.asarray(kw["target_dir_w"], float), tgt)) < 0.99:
                return False, "target_mismatch"
        else:
            if not bool(kw.get("contact_aware", True)) or bool(kw.get("allow_roll", False)) or bool(
                    kw.get("support_guard", False)):
                return False, "adaptive_config_outside_domain"
            if abs(float(kw.get("max_time_s", 10.0)) - 18.0) > 1e-9:
                return False, "non_production_time_budget"
        return True, None

    def _pop(self, inv: Invocation) -> None:
        if self.inv_stack and self.inv_stack[-1] is inv:
            inv.exit_pre = pre_vec(self.env.sim)
            self.inv_stack.pop()

    def _shadow_for(self, inv: Invocation, sim) -> TiltController:
        kw = inv.kw
        if inv.kind == "fixed":
            P = dict(cruise=float(kw.get("cruise") if kw.get("cruise") is not None else kw.get("rate_scale", 0.14)),
                     tol=float(kw.get("ang_tol_deg", 6.0)), boost=float(kw.get("z_ref_boost", 0.08)),
                     kp=float(kw.get("height_kp", 6.5)), pre=float(kw.get("pre_lift_s", 0.0)),
                     fn_hold=float(kw.get("fn_hold")) if kw.get("fn_hold") is not None else None)
            cr = P["cruise"]
            P["peak"] = float(kw["peak"]) if kw.get("peak") is not None else max(cr * 1.25, cr)
            P["floor"] = float(kw["floor"]) if kw.get("floor") is not None else min(0.06, cr)
            P["accel"] = float(kw["accel_s"]) if kw.get("accel_s") is not None else 0.35
            if P["fn_hold"] is None:
                from data_generation.oracles.precision.state import FN_HOLD
                P["fn_hold"] = float(FN_HOLD)
            ctrl = TiltController(sim, inv.variant, inv.blob["ref"], axis_w=np.asarray(kw["axis_w"], float),
                                  sign=float(kw["sign"]), side_hint=kw.get("support_side_hint"),
                                  strict_contact=True, P_override=P)
        else:
            P = dict(rate=float(kw.get("rate_scale", 0.12)), tol=float(kw.get("ang_tol_deg", 5.0)),
                     boost=float(kw.get("z_ref_boost", 0.0)), kp=float(kw.get("height_kp", 2.5)))
            ctrl = TiltController(sim, inv.variant, inv.blob["ref"], strict_contact=True, P_override=P)
        inv.refs = {"axis0": ctrl.axis0.tolist(), "sign": ctrl.sign, "ang0": ctrl.ang0, "side": ctrl.side,
                    "variant": inv.variant, "phase": inv.phase}
        return ctrl

    # -------------------------------------------------------------- the step hook
    def hooked_step(self, sim, action):
        self.total_calls += 1
        ctx = _infer(2)
        sub, probe = ctx["sub"], ctx["probe"]
        is_arr32 = isinstance(action, np.ndarray) and action.dtype == np.float32 and action.shape == (7,)
        a_prod = np.array(action, np.float32).reshape(7).copy()
        rec = StepRec(sub=sub, probe=probe, pre=None, a_prod=a_prod, a_exec=a_prod, t=float(sim.data.time))
        post_commit = None
        if probe is None:
            rec.pre = pre_vec(sim)
            if not self.observer_only:
                post_commit = self._provide(sim, action, a_prod, ctx, rec, is_arr32)
        out = self.real_step(sim, action)
        a_exec = np.array(action, np.float32).reshape(7).copy()
        rec.a_exec = a_exec
        self.env._prev = a_exec.copy()
        if probe is None:
            st2 = sample_state(sim)
            rec.bil = bool(st2.get("bilateral"))
            rec.npost = (int(st2.get("nL", -1)), int(st2.get("nR", -1)))
            rec.lat = bool(latched(sim))
            self._assembly_audit(sim, a_exec)
            if post_commit is not None:
                post_commit(a_exec)
        self.tape.append(rec)
        return out

    def _assembly_audit(self, sim, a_exec) -> None:
        """Executed-action semantics: commanded frames/values after the step equal the documented mapping."""
        rd_post = np.asarray(sim.fsm.r_des, float).reshape(3, 3)
        a = np.clip(a_exec.astype(float), -1.0, 1.0)
        if np.any(np.abs(a_exec) > 1.0 + 1e-6):
            self.asm_viol["rot_range"] += 1
        # w_cmd is the *world* angular command = R_des(before step) @ (a[3:6]*W_MAX); R_des changes only by integration
        # of that command, so the norm is frame independent: |w_cmd| = W_MAX*|a[3:6]| exactly.
        err = abs(float(np.linalg.norm(sim.fsm.w_cmd)) - float(W_MAX) * float(np.linalg.norm(a[3:6])))
        self.asm_viol["frame_w"] = max(self.asm_viol["frame_w"], err)
        del rd_post

    def _provide(self, sim, action, a_prod, ctx, rec, is_arr32):
        arm, sub = self.arm, ctx["sub"]
        inv = self.inv_stack[-1] if self.inv_stack else None
        # ------------------------------------------------------------ rotation providers (to_UP / return_DOWN)
        if inv is not None and inv.kind in ("fixed", "tilt") and sub in SUBPHASE_TO_VARIANT:
            submode = "to_UP" if sub.startswith("dzIn_to_UP") else "return_DOWN"
            up_ok = arm.rot_up and (arm.up_var == "both" or (arm.up_var == "fixed" and inv.variant == "to_UP_fixed")
                                    or (arm.up_var == "adaptive" and inv.variant == "to_UP_adaptive"))
            want = arm.rot and ((submode == "to_UP" and up_ok) or (submode == "return_DOWN" and arm.rot_down))
            if not inv.eligible:
                self.fallbacks[submode + ":" + str(inv.fallback_reason)] = \
                    self.fallbacks.get(submode + ":" + str(inv.fallback_reason), 0) + 1
                return None
            if inv.shadow is None:
                inv.shadow = self._shadow_for(inv, sim)
            sh = inv.shadow
            inv.n_steps += 1
            rec.inv_id = inv.id
            model = self.models[submode] if self.models else None
            d21_model = True
            if submode == "return_DOWN" and arm.rd_model != "d21" and self.models:
                model, d21_model = self.models["return_" + arm.rd_model], False

            def rot_fn(feats, _inv=inv):
                x = np.concatenate([feats["phys"], feats["state"], feats["refs"]]).astype(np.float32)[None]
                if arm.mask and model is not None and d21_model:
                    cd_ = _const_dims(model)
                    mu_m = model.x_mu.numpy().ravel()
                    chg = [int(i) for i in cd_ if abs(float(x[0, i]) - float(mu_m[i])) >= 0.5]
                    if chg:
                        x[0, chg] = mu_m[chg]
                        _inv.n_masked = getattr(_inv, "n_masked", 0) + 1
                        self.fallbacks["masked:" + submode + ":" + ",".join(_ROT_FEAT_NAMES[i] for i in chg)] = \
                            self.fallbacks.get("masked:" + submode + ":" + ",".join(_ROT_FEAT_NAMES[i] for i in chg), 0) + 1
                _inv.last_x = x
                if arm.log_x:
                    rec.x = x[0].copy()
                if arm.assembly:
                    net = a_prod[3:6].astype(np.float64)
                elif model is not None:
                    net = np.clip(model.predict(x)[0], -1.0, 1.0)
                else:
                    net = a_prod[3:6].astype(np.float64)
                _inv.last_net = net
                return net * float(W_MAX)  # shadow API takes rad/s; make_action() normalises exactly once

            a_sh = sh.next_action(sim, rot_fn=rot_fn, want_expert=True)
            rec.stage = str(sh.last.get("stage", "")) if a_sh is not None else ""
            rec.ang = float(sh.last.get("ang_err", float("nan"))) if a_sh is not None else float("nan")
            rec.brk = bool(getattr(sh, "braking", False))
            if a_sh is None:
                inv.n_desync += 1
                self.desync += 1
                return None
            exp_norm = np.asarray(make_action([0, 0, 0], sh.last["a_expert_rot"], 0.0), np.float32)[3:6]
            if self.audit:
                rec.audit = (float(np.max(np.abs(exp_norm - a_prod[3:6]))),
                             float(np.max(np.abs(a_sh[0:3] - a_prod[0:3]))),
                             float(np.max(np.abs(a_sh[6] - a_prod[6]))))
            if arm.noise > 0.0 and submode == "to_UP" and (
                    arm.noise_var == "both" or (arm.noise_var == "adaptive" and inv.variant == "to_UP_adaptive")
                    or (arm.noise_var == "fixed" and inv.variant == "to_UP_fixed")):
                if not is_arr32:
                    raise RuntimeError("cannot edit production action in place (non-float32 ndarray)")
                eps = self._rng.normal(0.0, arm.noise, 3)
                if arm.noise_corr > 0.0:   # AR(1) with unchanged stationary std; state reset at each primitive invocation
                    prev = self._ar.get(("rot", inv.id), np.zeros(3))
                    phi = float(arm.noise_corr)
                    eps = phi * prev + np.sqrt(1.0 - phi * phi) * eps
                    self._ar[("rot", inv.id)] = eps
                action[3:6] = np.clip(action[3:6] + eps, -1.0, 1.0).astype(np.float32)
                rec.tag = "noise:to_UP"
            if want and arm.damp and (rec.stage == "settle" or (arm.damp >= 2 and rec.brk)):
                want = False
                rec.tag = "analytic_damping"
            if want and arm.gate and model is not None and not arm.assembly and d21_model:
                cd = _const_dims(model)
                mu_ = model.x_mu.numpy().ravel()
                bad = [int(i) for i in cd if abs(float(inv.last_x[0, i]) - float(mu_[i])) >= 0.5]
                if bad:
                    want = False
                    reason = ",".join(_ROT_FEAT_NAMES[i] for i in bad)
                    rec.tag = "fallback:domain:" + reason
                    k_ = f"{submode}:domain:{reason}"
                    self.fallbacks[k_] = self.fallbacks.get(k_, 0) + 1
            if want and (arm.rot or arm.assembly):
                if not is_arr32:
                    raise RuntimeError("cannot edit production action in place (non-float32 ndarray)")
                action[3:6] = np.clip(inv.last_net, -1.0, 1.0).astype(np.float32)
                rec.nmask = 0b0111000
                rec.tag = "D21:" + submode
                z = (inv.last_x - model.x_mu.numpy()) / model.x_sd.numpy() if model is not None else None
                rec.zmax = float(np.max(np.abs(z))) if z is not None else float("nan")
            else:
                # Oracle row: still lock-step the shadow and log what the network *would* have seen
                if model is not None and self.audit:
                    z = (inv.last_x - model.x_mu.numpy()) / model.x_sd.numpy()
                    rec.zmax = float(np.max(np.abs(z)))
            return lambda a_exec, _sh=sh: _sh.commit(a_exec)
        # ------------------------------------------------------------ slip providers
        if sub == "dzIn_slip_dualloop":
            fr = ctx["frames"].get("run_goal_aware_axial_slip")
            ctl = fr.f_locals.get("ctl") if fr is not None else None
            z_ref = float(fr.f_locals.get("z_ref")) if fr is not None else None
            pre_mem = np.asarray(getattr(ctl, "_d22_pre", None), np.float64) if ctl is not None else None
            if ctl is None or pre_mem is None or z_ref is None:
                self.fallbacks["slip:no_dualloop_context"] = self.fallbacks.get("slip:no_dualloop_context", 0) + 1
                return None
            rec.mem = tuple(float(v) for v in pre_mem)
            rec.amin, rec.amax = float(ctl.force.a_min), float(ctl.force.a_max)
            rp = extract_raw_phys(sim)
            prev_grip = float(self.env._prev[6])
            xm = motion_features(rp, z_ref)[None]
            xg = grip_features(rp, pre_mem, prev_grip)[None]
            rec.zmax = float("nan")
            if self.models is not None:
                zm = (xm - self.models["motion"].x_mu.numpy()) / self.models["motion"].x_sd.numpy()
                gk = self.models[arm.grip]
                zg = (xg - gk.x_mu.numpy()) / gk.x_sd.numpy()
                rec.zmax = float(max(np.max(np.abs(zm)), np.max(np.abs(zg))))
            if inv is not None and inv.kind == "slip":
                inv.n_steps += 1
            if arm.gnoise > 0.0 and not (arm.slip or arm.assembly):
                # D23 control: Oracle slip controller + Gaussian grip noise through the same bounded/rate-limited
                # execution map used for the networks (clip to [A_MIN, A_MAX], |delta| <= DA_MAX), committed memory.
                if not is_arr32:
                    raise RuntimeError("cannot edit production action in place (non-float32 ndarray)")
                eps = float(self._rng.normal(0.0, arm.gnoise))
                if arm.gnoise_corr > 0.0:
                    prev = self._ar.get(("grip", inv.id if inv is not None else -1), np.zeros(1))
                    phi = float(arm.gnoise_corr)
                    eps = phi * float(prev[0]) + float(np.sqrt(1.0 - phi * phi)) * eps
                    self._ar[("grip", inv.id if inv is not None else -1)] = np.array([eps])
                g = grip_execute("abs", float(a_prod[6]) + eps, float(pre_mem[2]))
                action[6] = np.float32(g)
                rec.tag = "noise:grip"

                def commit_n(a_exec, _ctl=ctl):
                    _ctl.force.a = float(np.clip(float(a_exec[6]), _ctl.force.a_min, _ctl.force.a_max))

                return commit_n
            if not (arm.slip or arm.assembly):
                return None
            if not is_arr32:
                raise RuntimeError("cannot edit production action in place (non-float32 ndarray)")
            if arm.assembly:
                mot = a_prod[0:3].astype(np.float64)
                y = float(a_prod[6]) if arm.grip == "abs" else float(a_prod[6]) - float(pre_mem[2])
            else:
                mot = np.clip(self.models["motion"].predict(xm)[0], -1.0, 1.0)
                y = float(self.models[arm.grip].predict(xg)[0, 0])
            g = grip_execute(arm.grip, y, float(pre_mem[2]))
            if not (A_MIN - 1e-9 <= g <= A_MAX + 1e-9):
                self.asm_viol["grip_range"] += 1
            if abs(g - float(pre_mem[2])) > DA_MAX + 1e-9:
                self.asm_viol["grip_step"] += 1
            if arm.assembly and arm.snap and abs(float(np.float32(g)) - float(a_prod[6])) <= 2.5e-7:
                self.asm_viol["snap_n"] = self.asm_viol.get("snap_n", 0) + 1
                g = float(a_prod[6])
            action[0:3] = mot.astype(np.float32)
            action[3:6] = 0.0
            action[6] = np.float32(g)
            rec.nmask = 0b1000111
            rec.tag = "D20:slip:" + arm.grip

            def commit(a_exec, _ctl=ctl):
                # validated committed-memory update (D18 commit_executed): force memory <- executed grip a[6]
                if arm.assembly and arm.snap:
                    return  # exact identity gate: keep production's own float64 memory (only difference: float32 rounding)
                _ctl.force.a = float(np.clip(float(a_exec[6]), _ctl.force.a_min, _ctl.force.a_max))

            return commit
        # ------------------------------------------------------------ everything else: production Oracle
        sm = submode_of(sub)
        if sm in ("to_UP", "return_DOWN", "slip_dualloop") and (
                (arm.rot and sm != "slip_dualloop") or (arm.slip and sm == "slip_dualloop")):
            self.fallbacks[sm + ":" + sub] = self.fallbacks.get(sm + ":" + sub, 0) + 1
        return None

    # -------------------------------------------------------------- run
    def _install(self, with_skill_boundary: bool) -> None:
        """Install the interception layer (no production source is modified; module bindings are swapped)."""
        env = self.env
        self.real_step, self.real_take, self.real_restore = sl_mod.step_legal, cap_mod.take_capture, cap_mod.restore_capture
        self._real_dl_step = dl.DualLoopController.step
        orig = {"dz": ai_mod.correct_dz_inward, "fixed": pr_mod.run_fixed_axis_tilt, "tilt": oa_mod.run_tilt_phase,
                "slip": as_mod.run_goal_aware_axial_slip}
        self._orig = orig
        eng = self

        def w_dz(env_, blob_, cfg_, *, s1_state=None):
            call = {"start_tape": len(eng.tape), "goal_driven": bool(getattr(cfg_, "use_goal_driven_slip", True)),
                    "inward_slip_mm": float(cfg_.inward_slip_mm)}
            eng.dz_calls.append(call)
            rz = orig["dz"](env_, blob_, cfg_, s1_state=s1_state)
            call.update({"ok": bool(rz.get("ok")), "phase": rz.get("phase"), "reason": rz.get("reason"),
                         "failure_code": rz.get("failure_code"), "n_prod_actions": len(rz.get("actions") or []),
                         "branch": rz.get("branch"), "committed_len_at_return": len(eng.tape)})
            final = bool(rz.get("ok")) or not bool(getattr(cfg_, "use_goal_driven_slip", True))
            if final:
                eng.skill = {k: rz.get(k) for k in ("ok", "branch", "reused_s1", "phase", "reason", "failure_code",
                                                    "stop_reason", "disp_along_mm", "fingertips_down", "outcomes",
                                                    "alpha_up_deg")}
                eng.skill["phase_log"] = [{k: v for k, v in p.items() if isinstance(v, (str, int, float, bool, type(None)))}
                                          for p in (rz.get("phase_log") or [])]
                eng.skill["rz_actions"] = np.asarray([np.asarray(x, np.float32) for x in (rz.get("actions") or [])],
                                                     np.float32).reshape(-1, 7)
                eng.final_err = measure_errors(env_.sim)
                eng.final_state = {"qpos": np.array(env_.sim.data.qpos, float).copy(),
                                   "qvel": np.array(env_.sim.data.qvel, float).copy(),
                                   "time": float(env_.sim.data.time), "latched": bool(latched(env_.sim))}
                if eng.stop:
                    raise SkillBoundary()
            return rz

        def w_fixed(env_, blob_, **kw):
            inv = eng._push("fixed", blob_, kw, str(kw.get("phase")))
            try:
                r = orig["fixed"](env_, blob_, **kw)
                inv.result = _res_summary(r)
                return r
            finally:
                eng._pop(inv)

        def w_tilt(env_, blob_, **kw):
            inv = eng._push("tilt", blob_, kw, str(kw.get("phase")))
            try:
                r = orig["tilt"](env_, blob_, **kw)
                inv.result = _res_summary(r)
                return r
            finally:
                eng._pop(inv)

        def w_slip(env_, blob_, goal, **kw):
            inv = eng._push("slip", blob_, {"goal": goal, **kw}, "slip_dualloop")
            try:
                r = orig["slip"](env_, blob_, goal, **kw)
                inv.result = _res_summary(r)
                return r
            finally:
                eng._pop(inv)

        real_dl_step = self._real_dl_step

        def dl_step(self_, state, **kw):
            self_._d22_pre = (float(self_.slip.fn_target), float(self_.force.fn_filt), float(self_.force.a),
                              float(self_.slip.stick_count), float(self_.slip.slip_count))
            return real_dl_step(self_, state, **kw)

        self._wrap = {"fixed": w_fixed, "tilt": w_tilt, "slip": w_slip}
        patches = []
        if with_skill_boundary:
            patches.append(("correct_dz_inward", _patch_fn(ai_mod, "correct_dz_inward", w_dz)))
        if not self.observer_only:
            patches.append(("step_legal", _patch_fn(sl_mod, "step_legal", self.hooked_step)))
            patches.append(("take_capture", _patch_fn(cap_mod, "take_capture", self.hooked_take)))
            patches.append(("restore_capture", _patch_fn(cap_mod, "restore_capture", self.hooked_restore)))
            patches.append(("run_fixed_axis_tilt", _patch_fn(pr_mod, "run_fixed_axis_tilt", w_fixed)))
            patches.append(("run_tilt_phase", _patch_fn(oa_mod, "run_tilt_phase", w_tilt)))
            patches.append(("run_goal_aware_axial_slip", _patch_fn(as_mod, "run_goal_aware_axial_slip", w_slip)))
            dl.DualLoopController.step = dl_step  # type: ignore[assignment]
        self._patches = patches
        del env

    def _uninstall(self) -> None:
        for attr, p in self._patches:
            _unpatch_fn(attr, p)
        dl.DualLoopController.step = self._real_dl_step  # type: ignore[assignment]

    def run(self, traj_id: str, blob: dict, defaults, cfg=None) -> dict[str, Any]:
        cfg = cfg or production_cfg()
        env = self.env
        restore_d18_ic(env, blob["capture"], traj_id, defaults)
        frozen = {"capture": blob["capture"], "ref": blob["ref"], "sample_id": traj_id}
        self.cap_id_to_len[id(blob["capture"])] = 0
        self.keep.append(blob["capture"])
        self._install(True)
        res = None
        try:
            res = run_precision(env, frozen, "D", cfg)
        except (SkillBoundary, SnapStop):
            pass
        finally:
            self._uninstall()
        return {"res": res}

    def continue_primitive(self, snap: dict) -> dict[str, Any]:
        """Diagnostic takeover: restore a saved primitive-entry capture and re-invoke the *production* primitive with the
        original kwargs (controller memory is production-initialised at primitive entry, i.e. not reset by us)."""
        env = self.env
        _FORCE_IN_SKILL[0] = True
        self._install(False)
        self.tape, self.invs, self.inv_stack, self.rb_events, self.ghost = [], [], [], [], []
        try:
            self.real_restore(env, snap["capture"])
            if snap.get("prev") is not None:
                env._prev = np.array(snap["prev"], np.float32).copy()
            self.cap_id_to_len[id(snap["capture"])] = 0
            self.keep.append(snap["capture"])
            kw = dict(snap["kw"])
            t0 = float(env.sim.data.time)
            if snap["kind"] == "fixed":
                r = self._wrap["fixed"](env, snap["blob"], **kw)
            elif snap["kind"] == "tilt":
                r = self._wrap["tilt"](env, snap["blob"], **kw)
            else:
                goal = kw.pop("goal")
                r = self._wrap["slip"](env, snap["blob"], goal, **kw)
            self.final_err = measure_errors(env.sim)
            self.cont_result = {k: (v if isinstance(v, (str, int, float, bool, type(None))) else None) for k, v in r.items()} \
                if isinstance(r, dict) else {"ok": None}
            self.cont_result["elapsed_sim_s"] = float(env.sim.data.time - t0)
        finally:
            self._uninstall()
            _FORCE_IN_SKILL[0] = False
        return self.cont_result


torch.set_num_threads(1)
