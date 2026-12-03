"""Rollback-free on-policy Oracle recorder with D13 transactional controllers
and detailed skill/subphase/feedback instrumentation.

Does NOT modify Oracle decisions or production code.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import (
    DualLoopController,
    sample_state,
)
from data_generation.oracles.precision.mechanics.open_axis import gates
from data_generation.oracles.precision.mechanics.reverse_rotation import HoldModeGrip
from data_generation.oracles.precision.mechanics.support_verification import classify_contact_mode
from data_generation.oracles.precision.residuals import measure_errors
from data_generation.oracles.precision.state import PrecisionConfig
from data_generation.oracles.precision.state_machine import run_precision
from envs.observations.airborne_obs import OBS_DIM_AIR, OBS_VERSION, observe_airborne
from envs.observations.observable_obs import ObservableObsState
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d13_stateful_precision_refactor.on_policy_patch import (
    patched_on_policy_controllers,
)
from experiments.precision.d15_skill_specialized_imitation.paths import DT
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)


def _cap_sig(cap: dict | None) -> tuple | None:
    if not isinstance(cap, dict) or "physics" not in cap:
        return None
    ph = cap["physics"]
    return (
        round(float(ph["time"]), 9),
        tuple(np.round(np.asarray(ph["qpos"], float), 11).tolist()),
        tuple(np.round(np.asarray(ph["qvel"], float), 11).tolist()),
    )


def _infer_stack_context() -> dict[str, Any]:
    """Walk Python stack up to run_precision to tag skill, subphase, controller & FSM locals."""
    frames: list[tuple[str, Any]] = []
    f = sys._getframe(2)
    for _ in range(55):
        if f is None:
            break
        fn = f.f_code.co_name
        frames.append((fn, f))
        if fn == "run_precision":
            break
        f = f.f_back

    fn_names = [name for name, _ in frames]
    # Identify rollback-only / diagnostic probe frames
    probe_caller = None
    for probe_fn in (
        "check_stage1_eligible",
        "entry_gate",
        "probe_direct_handoff",
        "evaluate_handoff_with_axis",
        "select_support_aware_tilt_axis",
        "short_axis_rollout",
        "hold_and_confirm_stable",
        "select_horizontal_sliding_roll",
        "pivot_segment_metrics",
        "primitive_contact_pivot",
    ):
        if probe_fn in fn_names:
            probe_caller = probe_fn
            break

    # Extract run_precision FSM locals (diagnostic only, NEVER fed to policy)
    fsm_diag: dict[str, Any] = {}
    for name, fr in frames:
        if name == "run_precision":
            loc = fr.f_locals
            fp = loc.get("fsm_plan")
            fsm_diag = {
                "cycle": loc.get("cycle"),
                "done_dtheta": bool(loc.get("done_dtheta", False)),
                "done_dx": bool(loc.get("done_dx", False)),
                "done_dz": bool(loc.get("done_dz", False)),
                "dtheta_attempts": int(loc.get("dtheta_attempts", 0) or 0),
                "has_s1_state": loc.get("s1_state") is not None,
                "fsm_case": None if fp is None else getattr(fp, "case", None),
                "fsm_planned": list(loc.get("fsm_planned") or []),
                "fsm_executed": list(loc.get("fsm_executed") or []),
            }
            break

    # Identify top-level motion skill invoked by run_precision
    skill = "OTHER"
    subphase = "UNKNOWN"
    feedback_ctrl = "open_loop"
    ctrl_state: dict[str, Any] = {}

    if "correct_dtheta" in fn_names:
        skill = "CORRECT_DTHETA"
        if "restore_fingertips_down" in fn_names:
            if "run_tilt_phase" in fn_names:
                subphase = "dtheta_restore_down_tilt"
            elif "settle_hold" in fn_names:
                subphase = "dtheta_restore_down_settle"
            else:
                subphase = "dtheta_restore_down_prelift"
        elif "settle_hold" in fn_names:
            subphase = "dtheta_settle"
        else:
            subphase = "dtheta_pivot"
    elif "correct_dx_support_transfer" in fn_names:
        skill = "CORRECT_DX"
        # Look for phase tag in run_tilt_phase / run_roll_phase / run_goal_aware_axial_slip / settle_hold
        for name, fr in frames:
            if name in ("run_tilt_phase", "run_roll_phase"):
                subphase = str(fr.f_locals.get("phase") or name)
                break
            if name == "run_goal_aware_axial_slip":
                subphase = "dxST_DX4_slide"
                break
            if name == "settle_hold":
                subphase = "dxST_settle_hold"
                break
    elif "correct_dz_inward" in fn_names:
        skill = "CORRECT_DZ_INWARD"
        if "_prep_support_for_flip" in fn_names:
            for name, fr in frames:
                if name in ("run_tilt_phase", "run_roll_phase"):
                    subphase = str(fr.f_locals.get("phase") or name)
                    break
            else:
                subphase = "dzIn_shallow_s1_tip"
        elif "run_fixed_axis_tilt" in fn_names:
            for name, fr in frames:
                if name == "run_fixed_axis_tilt":
                    subphase = str(fr.f_locals.get("phase") or "dzIn_fixed_axis_tilt")
                    break
        elif "_try_reverse_up_actions" in fn_names:
            subphase = "dzIn_return_DOWN_reverse"
        elif "restore_fingertips_down" in fn_names:
            subphase = "dzIn_return_DOWN_restore"
        elif "run_tilt_phase" in fn_names:
            for name, fr in frames:
                if name == "run_tilt_phase":
                    subphase = str(fr.f_locals.get("phase") or "dzIn_tilt")
                    break
        elif "run_goal_aware_axial_slip" in fn_names or "run_staged_axial_slip" in fn_names:
            # Determine exact inner loop phase in run_goal_aware_axial_slip
            for name, fr in frames:
                if name == "run_goal_aware_axial_slip":
                    loc = fr.f_locals
                    if "ctl2" in loc and loc.get("nudged"):
                        subphase = "dzIn_slip_nudge"
                    elif "hold" in loc:
                        subphase = "dzIn_slip_exit_hold"
                    elif "ctl_b" in loc:
                        subphase = "dzIn_slip_brake_regrip"
                    else:
                        subphase = "dzIn_slip_dualloop"
                    break
            else:
                subphase = "dzIn_slip_staged"
        elif "settle_hold" in fn_names:
            # Check line number in correct_dz_inward to distinguish post-slip vs exit settle
            for name, fr in frames:
                if name == "correct_dz_inward":
                    ln = fr.f_lineno
                    subphase = "dzIn_post_slip_settle" if ln < 400 else "dzIn_exit_settle"
                    break
        else:
            subphase = "dzIn_pre_slip_hold"
    elif "correct_dz_outward" in fn_names:
        skill = "CORRECT_DZ_OUTWARD"
        for name, fr in frames:
            if name in ("run_tilt_phase", "run_fixed_axis_tilt"):
                subphase = str(fr.f_locals.get("phase") or name)
                break
            if name == "run_goal_aware_axial_slip":
                subphase = "dzOut_slip_dualloop"
                break
            if name == "settle_hold":
                subphase = "dzOut_settle"
                break
    elif "run_final_down_handoff_gate" in fn_names:
        skill = "FINAL_DOWN_AND_SETTLE"
        if "restore_fingertips_down" in fn_names:
            if "run_tilt_phase" in fn_names:
                subphase = "final_restore_down_tilt"
            elif "settle_hold" in fn_names:
                subphase = "final_restore_down_settle"
            else:
                subphase = "final_restore_down_prelift"
        elif "prepare_stable_handoff" in fn_names:
            if "hold_and_confirm_stable" in fn_names:
                subphase = "final_confirm_stable_probe"
            else:
                subphase = "final_settle_hold"
    elif "restore_fingertips_down" in fn_names:
        skill = "RESTORE_DOWN_STANDALONE"
        if "run_tilt_phase" in fn_names:
            subphase = "standalone_restore_down_tilt"
        elif "settle_hold" in fn_names:
            subphase = "standalone_restore_down_settle"
        else:
            subphase = "standalone_restore_down_prelift"
    elif "run_precision" in fn_names:
        for name, fr in frames:
            if name == "run_precision":
                # Check if inside entry_grip_settle loop (~lines 346-355)
                if "entry_grip_settle" in (fr.f_locals.get("phases") or []):
                    skill = "ENTRY_GRIP_SETTLE"
                    subphase = "entry_grip_settle"
                break

    # Detect continuous feedback controller from stack locals (inner-loop priority!)
    for name, fr in frames:
        loc = fr.f_locals
        if "ctl2" in loc and isinstance(loc.get("ctl2"), DualLoopController) and loc.get("nudged"):
            obj = loc["ctl2"]
            feedback_ctrl = "DualLoopController"
            ctrl_state = {
                "fn_target": float(obj.slip.fn_target),
                "fn_filt": float(obj.force.fn_filt),
                "force_a": float(obj.force.a),
                "stick_count": int(obj.slip.stick_count),
                "slip_count": int(obj.slip.slip_count),
            }
            break
        if "hold" in loc and isinstance(loc.get("hold"), HoldModeGrip):
            obj = loc["hold"]
            feedback_ctrl = "HoldModeGrip"
            ctrl_state = {
                "fn_tgt": float(obj._fn_tgt),
                "fn_filt": float(obj.ctl.fn_filt),
                "force_a": float(obj.ctl.a),
            }
            break
        if "ctl_b" in loc and loc.get("ctl_b") is not None and hasattr(loc.get("ctl_b"), "fn_filt"):
            obj = loc["ctl_b"]
            feedback_ctrl = "ForcePController"
            ctrl_state = {
                "fn_filt": float(obj.fn_filt),
                "force_a": float(obj.a),
            }
            break
        if "ctl" in loc and isinstance(loc.get("ctl"), DualLoopController):
            obj = loc["ctl"]
            feedback_ctrl = "DualLoopController"
            ctrl_state = {
                "fn_target": float(obj.slip.fn_target),
                "fn_filt": float(obj.force.fn_filt),
                "force_a": float(obj.force.a),
                "stick_count": int(obj.slip.stick_count),
                "slip_count": int(obj.slip.slip_count),
            }
            break

    return {
        "skill": skill,
        "subphase": subphase,
        "feedback_ctrl": feedback_ctrl,
        "ctrl_state": ctrl_state,
        "probe_caller": probe_caller,
        "fsm_diag": fsm_diag,
    }


def _patch_fn(mod, attr: str, hook) -> list[tuple[Any, Any]]:
    """Patch mod.attr AND all imported bindings across sys.modules."""
    orig = getattr(mod, attr)
    setattr(mod, attr, hook)
    patched = [(mod, orig)]
    for _name, m in list(sys.modules.items()):
        if m is None or m is mod:
            continue
        try:
            if getattr(m, attr, None) is orig:
                setattr(m, attr, hook)
                patched.append((m, orig))
        except Exception:
            continue
    return patched


def _unpatch_fn(attr: str, patched: list[tuple[Any, Any]]) -> None:
    for m, orig in patched:
        try:
            setattr(m, attr, orig)
        except Exception:
            pass


@dataclass
class RecordedStep:
    t: int
    obs: np.ndarray
    prev_action: np.ndarray
    raw_action: np.ndarray
    skill: str
    subphase: str
    feedback_ctrl: str
    ctrl_state: dict[str, Any]
    fsm_diag: dict[str, Any]
    pre_phys: dict[str, Any]


@dataclass
class RecordedEpisode:
    traj_id: str
    family: str
    donor_id: str
    split: str
    status: str
    success_new: bool
    success_12s: bool
    failures: list[str]
    steps: list[RecordedStep]
    terminal_obs: np.ndarray
    terminal_prev_action: np.ndarray
    n_result_actions: int
    n_total_step_legal_calls: int
    n_rolled_back_calls: int
    rollback_by_caller: dict[str, int]
    unknown_restore_count: int
    replay_verified: bool
    replay_max_qpos_diff: float
    replay_max_obs_diff: float
    elapsed_sec: float
    saved_captures: dict[int, dict] = field(default_factory=dict)


def _compact_capture(cap: dict, dyn_ov: Any) -> dict:
    out = dict(cap)
    out["obs_seq"] = []
    out["prev_seq"] = []
    if dyn_ov is not None:
        out["dynamics_override"] = dyn_ov
    return out


def record_on_policy_episode(
    *,
    env,
    traj_id: str,
    blob: dict,
    family: str,
    donor_id: str,
    split: str,
    cfg: PrecisionConfig | None = None,
    verify_replay: bool = True,
    save_captures: bool = False,
    capture_stride: int = 10,
) -> RecordedEpisode:
    import envs.simulation.capture as cap_mod
    import envs.step_legal as sl_mod

    t0 = time.time()
    cfg = cfg or production_cfg()
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    dyn_ov = (
        blob["capture"].get("dynamics_override")
        if isinstance(blob.get("capture"), dict)
        else None
    )
    # Match D14 rollout initial obs/prev state cleanly if capture had none, OR use capture's restored hist
    # Note: restore_capture already sets env._hist and env._prev from blob["capture"]
    frozen = {"capture": blob["capture"], "ref": blob["ref"], "sample_id": traj_id}

    tape: list[RecordedStep] = []
    cap_tape: dict[int, dict] = {}
    cap_id_to_len: dict[int, int] = {id(blob["capture"]): 0}
    sig_to_len: dict[tuple, int] = {}
    s0_sig = _cap_sig(blob["capture"])
    if s0_sig is not None:
        sig_to_len[s0_sig] = 0

    total_calls = {"n": 0}
    rolled_back_by_caller: dict[str, int] = {}
    rolled_back_total = {"n": 0}
    unknown_restore = {"n": 0}

    real_step = sl_mod.step_legal
    real_take = cap_mod.take_capture
    real_restore = cap_mod.restore_capture

    def hooked_take(e):
        c = real_take(e)
        k = len(tape)
        cap_id_to_len[id(c)] = k
        sg = _cap_sig(c)
        if sg is not None:
            sig_to_len[sg] = k
        return c

    def hooked_restore(e, c):
        real_restore(e, c)
        k = cap_id_to_len.get(id(c))
        if k is None:
            sg = _cap_sig(c)
            if sg is not None:
                k = sig_to_len.get(sg)
        if k is None:
            unknown_restore["n"] += 1
            return
        if k < len(tape):
            dropped = tape[k:]
            del tape[k:]
            for idx_drop in range(k, k + len(dropped)):
                cap_tape.pop(idx_drop, None)
            for st in dropped:
                rolled_back_total["n"] += 1
                caller = st.fsm_diag.get("_probe_caller") or st.subphase or st.skill
                rolled_back_by_caller[caller] = rolled_back_by_caller.get(caller, 0) + 1

    def hooked_step(sim, action):
        total_calls["n"] += 1
        a = np.asarray(action, np.float32).reshape(7).copy()
        obs = np.asarray(
            observe_airborne(sim.model, sim.data, sim.ids, sim.fsm, env._hist),
            np.float32,
        )
        prev = np.asarray(env._prev, np.float32).copy()
        ctx = _infer_stack_context()
        if ctx["probe_caller"] is not None:
            ctx["fsm_diag"]["_probe_caller"] = ctx["probe_caller"]

        t_idx = len(tape)
        if save_captures and ctx["probe_caller"] is None:
            is_boundary = (
                t_idx == 0
                or tape[t_idx - 1].skill != ctx["skill"]
                or tape[t_idx - 1].subphase != ctx["subphase"]
            )
            if is_boundary or (t_idx % max(1, int(capture_stride)) == 0):
                cap_tape[t_idx] = _compact_capture(real_take(env), dyn_ov)

        if ctx["probe_caller"] is None:
            st = sample_state(sim)
            g = gates(sim)
            cm = classify_contact_mode(sim)
            pre_phys = {
                "e_signed_mm": [float(x) for x in st["e_signed_mm"]],
                "e_pos_mm": float(st["e_pos_mm"]),
                "dtheta_deg": float(st["e_theta_deg"]),
                "alpha_up_deg": float(g["alpha_up_deg"]),
                "fingertips_down": bool(g["fingertips_down"]),
                "fingertips_up": bool(g["fingertips_up"]),
                "bilateral": bool(st["bilateral"]),
                "fn_L": float(st["fn_L"]),
                "fn_R": float(st["fn_R"]),
                "fn_tot": float(st["fn_tot"]),
                "v_rel_norm": float(st["v_rel_norm"]),
                "w_rel_norm": float(st["w_rel_norm"]),
                "obj_z": float(sim.data.xpos[sim.ids.object_body][2]),
                "contact_mode": str(cm.get("mode")),
                "support_side": cm.get("support_side"),
                "Fn_z_L": float(cm.get("Fn_z_L") or 0.0),
                "Fn_z_R": float(cm.get("Fn_z_R") or 0.0),
            }
        else:
            pre_phys = {}

        out = real_step(sim, a)
        env._prev = a.copy()

        tape.append(
            RecordedStep(
                t=len(tape),
                obs=obs,
                prev_action=prev,
                raw_action=a,
                skill=ctx["skill"],
                subphase=ctx["subphase"],
                feedback_ctrl=ctx["feedback_ctrl"],
                ctrl_state=ctx["ctrl_state"],
                fsm_diag=ctx["fsm_diag"],
                pre_phys=pre_phys,
            )
        )
        return out

    p_step = _patch_fn(sl_mod, "step_legal", hooked_step)
    p_take = _patch_fn(cap_mod, "take_capture", hooked_take)
    p_rest = _patch_fn(cap_mod, "restore_capture", hooked_restore)
    try:
        with patched_on_policy_controllers():
            res = run_precision(env, frozen, "D", cfg)
    finally:
        _unpatch_fn("step_legal", p_step)
        _unpatch_fn("take_capture", p_take)
        _unpatch_fn("restore_capture", p_rest)

    # Terminal observation at HANDOFF decision time (from final restored state)
    term_obs = np.asarray(
        observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
        np.float32,
    )
    term_prev = np.asarray(env._prev, np.float32).copy()

    # Exact verification against res.actions
    res_acts = [np.asarray(x, np.float32).reshape(7) for x in (res.actions or [])]
    if len(tape) != len(res_acts):
        # Production axial_inward.py L429/445 can leave failed adaptive_fallback
        # steps in res.actions after restore_capture rewinds physics. Verify:
        # (1) zero unknown restores, (2) tape is strict subsequence of res_acts,
        # (3) continuous replay of tape reproduces final physics state.
        if unknown_restore["n"] != 0 or len(tape) > len(res_acts):
            raise RuntimeError(
                f"{traj_id}: tape len {len(tape)} != res.actions len {len(res_acts)} "
                f"(unknown_restore={unknown_restore['n']})"
            )
        j = 0
        for st in tape:
            while j < len(res_acts) and float(np.max(np.abs(st.raw_action - res_acts[j]))) > 1e-6:
                j += 1
            if j >= len(res_acts):
                raise RuntimeError(
                    f"{traj_id}: tape len {len(tape)} is not a subsequence of res.actions len {len(res_acts)}"
                )
            j += 1
        verify_replay = True
        print(
            f"  [INFO] {traj_id}: cleaned {len(res_acts) - len(tape)} orphaned rolled-back "
            f"actions left in res.actions ({len(res_acts)} -> {len(tape)} on-policy steps)",
            flush=True,
        )
    elif tape:
        max_act_diff = max(
            float(np.max(np.abs(tape[i].raw_action - res_acts[i])))
            for i in range(len(tape))
        )
        if max_act_diff > 1e-6:
            raise RuntimeError(f"{traj_id}: action mismatch max_abs={max_act_diff}")

    # Optional continuous replay verification from blob["capture"]
    max_qpos_diff = 0.0
    max_obs_diff = 0.0
    replay_ok = False
    if verify_replay:
        qpos_final_oracle = np.array(env.sim.data.qpos, float).copy()
        restore_ic(env, blob["capture"], defaults=defaults)
        for st in tape:
            o_rep = np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                np.float32,
            )
            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(o_rep - st.obs))))
            sl_mod.step_legal(env.sim, st.raw_action)
            env._prev = st.raw_action.copy()
        qpos_final_rep = np.array(env.sim.data.qpos, float).copy()
        max_qpos_diff = float(np.max(np.abs(qpos_final_rep - qpos_final_oracle)))
        if len(tape) != len(res_acts) and max_qpos_diff > 0.05:
            raise RuntimeError(
                f"{traj_id}: tape replay failed qpos check max_qpos_diff={max_qpos_diff}"
            )
        replay_ok = True

    hand = res.handoff or {}
    return RecordedEpisode(
        traj_id=traj_id,
        family=family,
        donor_id=donor_id,
        split=split,
        status=str(res.status),
        success_new=bool(
            hand.get("SUCCESS_NEW")
            or str(res.status) in ("PRECISION_EXECUTED_SUCCESS", "PRECISION_SKIPPED_DIRECT_SUCCESS")
        ),
        success_12s=bool(hand.get("SUCCESS_12S")),
        failures=list(res.failures or []),
        steps=tape,
        terminal_obs=term_obs,
        terminal_prev_action=term_prev,
        n_result_actions=len(res_acts),
        n_total_step_legal_calls=int(total_calls["n"]),
        n_rolled_back_calls=int(rolled_back_total["n"]),
        rollback_by_caller=rolled_back_by_caller,
        unknown_restore_count=int(unknown_restore["n"]),
        replay_verified=replay_ok,
        replay_max_qpos_diff=max_qpos_diff,
        replay_max_obs_diff=max_obs_diff,
        elapsed_sec=time.time() - t0,
        saved_captures=cap_tape,
    )
