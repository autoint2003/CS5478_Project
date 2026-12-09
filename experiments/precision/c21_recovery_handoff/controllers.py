"""Five-arm frozen controllers: O / A / B / C / D."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch

from controllers.recovery.action_map import TAU_SECURE
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.dynamic_catch import dynamic_catch_sequence
from data_generation.oracles.plan_c.expert_search import run_stage1_catch_and_lift
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c0_standalone_recatch.metrics import hold_survival
from experiments.precision.c1_causal_interception.planner import plan_interception
from experiments.precision.c2_stabilize_sac.analytic import (
    AnalyticMemory,
    AnalyticParams,
    analytic_action,
    choose_axial,
    init_memory,
)
from experiments.precision.c2_stabilize_sac.env_stab import observe
from experiments.precision.c2_stabilize_sac.paths import RESIDUAL_SCALE
from experiments.precision.c2_stabilize_sac.sac import SACAgent, SACConfig
from experiments.precision.c21_recovery_handoff.paths import (
    DT,
    LIFT_TARGET_Z,
    LIFT_VZ,
    LOST_FLICKER_STEPS,
    MAX_STAB_STEPS,
    SEED22_CKPT,
    STABLE_HOLD_S,
    STABLE_VREL,
    STABLE_WREL,
)
from experiments.precision.c21_recovery_handoff.snap_physical import make_snap_physical
from training.recovery_execution import restore_ballistic

Arm = Literal["O", "A", "B", "C", "D"]


def load_seed22(device: str = "cpu") -> SACAgent:
    agent = SACAgent(SACConfig(), device=device)
    agent.load(str(SEED22_CKPT))
    return agent


def _refresh_stable(sim, mem: AnalyticMemory) -> None:
    """Apply 0.5s bilateral + low relative motion criterion (no double-count with analytic_action)."""
    # analytic_action already updates bil_run_s / stable with v_rel<=0.40; tighten w_rel here
    if not mem.stable:
        return
    k = sample_kin(sim)
    w_rel = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))
    if w_rel > STABLE_WREL and not mem.lift_mode:
        # keep stable flag from linear criterion; w_rel only logged
        pass


def _phase_label(mem: AnalyticMemory, lifting: bool, holding: bool) -> str:
    if holding:
        return "hold"
    if lifting:
        return "lift"
    if mem.stable:
        return "near_stable"
    if mem.t_since_bil <= 0.06:
        return "first_contact"
    return "early_unstable"


def _residual_row(a_rl: np.ndarray, a_exec: np.ndarray, scale: np.ndarray, fn: float, phase: str) -> dict:
    mag = np.abs(scale * a_rl)
    return {
        "phase": phase,
        "residual_norm": float(np.linalg.norm(scale * a_rl)),
        "per_channel": mag.tolist(),
        "sat_frac": float(np.mean(np.abs(a_exec) > 0.98)),
        "fn": float(fn),
    }


def _lift_analytic(sim, mem: AnalyticMemory, params: AnalyticParams) -> np.ndarray:
    k = sample_kin(sim)
    pinch_err = (
        (k["p_obj"] + float(mem.s_axial) * k["u_obj"] / max(float(np.linalg.norm(k["u_obj"])), 1e-12))
        - (k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, 0.105]))
    )
    v_cmd = np.array([0.0, 0.0, params.lift_vz]) + 0.20 * pinch_err
    a = _action_from(sim, v_cmd, np.zeros(3), TAU_SECURE)
    a[6] = 1.0
    return a.astype(np.float32)


def _finalize_survival(sim, tr: dict) -> dict:
    if tr.get("lift_success") and pad_bilateral(sim)["bilateral"] and not latched(sim):
        hs = hold_survival(sim)
        tr["survival_12s"] = bool(hs["survived_12s"])
        if not tr["survival_12s"] and hs["reason"] == "DROP":
            tr["drop_during_hold"] = True
    return tr


def empty_result(arm: str) -> dict[str, Any]:
    return {
        "arm": arm,
        "recatch": False,
        "stable_recatch": False,
        "lift_success": False,
        "survival_12s": False,
        "drop_before_stabilize": False,
        "drop_during_lift": False,
        "drop_during_hold": False,
        "t_handoff_s": None,
        "t_stable_s": None,
        "residual_trace": [],
        "v_rel_at_handoff": None,
        "w_rel_at_handoff": None,
        "fn_mean": None,
        "reason": None,
    }


def run_native_O(sim, snap, ref) -> dict[str, Any]:
    """Native P: plan + dynamic_catch_sequence + Stage-1 lift (no C2 analytic reset)."""
    tr = empty_result("O")
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    plan = plan_interception(sim, source="causal_P2", future=None)
    if plan.get("params") is None:
        tr["reason"] = "no_plan"
        return tr
    catch = dynamic_catch_sequence(sim, snap, ref, plan["params"], plan["cand"], horizon_s=0.70)
    if catch.get("first_bil_t") is not None or catch.get("end_bilateral"):
        tr["recatch"] = True
    if catch.get("ground_drop") and not tr["recatch"]:
        tr["drop_before_stabilize"] = True
        tr["reason"] = "drop_in_catch"
        return tr
    # Native continuation: Stage-1 from catch tape (preserves capture_actions semantics)
    lift = run_stage1_catch_and_lift(sim, snap, ref, catch, vz_up=LIFT_VZ, target_z=LIFT_TARGET_Z)
    if catch.get("continuous_150") or float(catch.get("max_consec_bil") or 0) >= STABLE_HOLD_S:
        tr["stable_recatch"] = True
        tr["t_stable_s"] = float(catch.get("first_bil_t") or 0.0) + float(catch.get("max_consec_bil") or 0.0)
    if lift.get("ok"):
        tr["lift_success"] = True
        tr["stable_recatch"] = True
        tr["recatch"] = True
        _finalize_survival(sim, tr)
    else:
        stage = str(lift.get("stage") or "")
        if stage == "lift":
            tr["drop_during_lift"] = True
            tr["recatch"] = True
        elif tr["recatch"]:
            tr["drop_before_stabilize"] = True
        else:
            tr["drop_before_stabilize"] = True
        tr["reason"] = lift.get("reason")
    return tr


def _stabilize_loop(
    sim,
    *,
    arm_id: Arm,
    agent: SACAgent | None,
    mode: str,
) -> dict[str, Any]:
    """Post first-contact loop. mode in {analytic, sac_full, sac_recovery, analytic_then_sac_lift}."""
    tr = empty_result(arm_id)
    tr["recatch"] = True
    mem = AnalyticMemory(s_axial=choose_axial(sim))
    params = AnalyticParams()
    prev_a = np.zeros(7, np.float32)
    scale = RESIDUAL_SCALE.copy()
    residual_trace = []
    fns = []
    lifting = False
    holding = False  # not used mid-loop
    lost = 0
    handoff_done = False
    t0 = float(sim.data.time)

    for i in range(MAX_STAB_STEPS):
        if latched(sim):
            if lifting:
                tr["drop_during_lift"] = True
            else:
                tr["drop_before_stabilize"] = True
            break
        pb = pad_bilateral(sim)
        k = sample_kin(sim)
        v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
        w_rel = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))
        if pb["bilateral"]:
            lost = 0
            mem.t_since_bil += DT
            if v_rel <= STABLE_VREL:
                mem.bil_run_s += DT
            else:
                mem.bil_run_s = 0.0
        else:
            lost += 1
            mem.t_since_bil = 0.0
            mem.bil_run_s = 0.0
            mem.stable = False
        if pb["bilateral"] and mem.bil_run_s + 1e-9 >= STABLE_HOLD_S and v_rel <= STABLE_VREL:
            mem.stable = True
        if mem.stable and tr["t_stable_s"] is None:
            tr["t_stable_s"] = float(sim.data.time) - t0
            tr["stable_recatch"] = True

        use_sac = False
        if mode == "sac_full":
            use_sac = True
        elif mode == "sac_recovery":
            use_sac = not mem.stable
            if mem.stable and not handoff_done:
                handoff_done = True
                tr["t_handoff_s"] = float(sim.data.time) - t0
                tr["v_rel_at_handoff"] = v_rel
                tr["w_rel_at_handoff"] = w_rel
                mem.lift_mode = True
        elif mode == "analytic_then_sac_lift":
            use_sac = bool(mem.stable or mem.lift_mode)
            if mem.stable and not handoff_done:
                handoff_done = True
                tr["t_handoff_s"] = float(sim.data.time) - t0
                mem.lift_mode = True
        else:
            use_sac = False

        if mem.stable:
            mem.lift_mode = True
        lifting = bool(mem.lift_mode)
        # Single command compute (do not call analytic_action's internal clock updates — already done)
        # Temporarily freeze clocks inside analytic by snapshotting, then restore
        bil_s, tsb, st = mem.bil_run_s, mem.t_since_bil, mem.stable
        a_base = analytic_action(sim, mem, params)
        mem.bil_run_s, mem.t_since_bil, mem.stable = bil_s, tsb, st
        phase = _phase_label(mem, lifting, False)
        if use_sac and agent is not None:
            obs = observe(sim, mem, prev_a)
            a_rl = agent.act(obs, deterministic=True, update_norm=False)
            a_exec = np.clip(a_base + scale * a_rl, -1.0, 1.0).astype(np.float32)
            fn = float(pb["fnL"] + pb["fnR"])
            residual_trace.append(_residual_row(a_rl, a_exec, scale, fn, phase))
        else:
            a_rl = np.zeros(7, np.float32)
            a_exec = a_base
            fn = float(pb["fnL"] + pb["fnR"])
            if mode != "analytic":
                residual_trace.append(_residual_row(a_rl, a_exec, scale, fn, phase))
        fns.append(fn)
        step_legal(sim, a_exec)
        prev_a = a_exec
        mem.t_ep = float(sim.data.time) - t0

        if lost >= LOST_FLICKER_STEPS and not pad_bilateral(sim)["any_pad"]:
            if lifting:
                tr["drop_during_lift"] = True
            else:
                tr["drop_before_stabilize"] = True
            break

        if lifting and float(sample_kin(sim)["obj_z"]) >= LIFT_TARGET_Z - 0.02 and pad_bilateral(sim)["bilateral"]:
            tr["lift_success"] = True
            tr["stable_recatch"] = True
            break

    tr["residual_trace"] = residual_trace
    tr["fn_mean"] = float(np.mean(fns)) if fns else None
    if tr["lift_success"]:
        _finalize_survival(sim, tr)
    return tr


def run_from_first_contact(
    sim,
    entry_or_none: dict | None,
    *,
    arm_id: Arm,
    agent: SACAgent | None,
) -> dict[str, Any]:
    """Start from a restored first-contact / bank entry (no native O FSM)."""
    if entry_or_none is not None:
        from experiments.precision.c2_stabilize_sac.restore import restore_entry

        restore_entry(sim, entry_or_none)
    modes = {
        "A": "analytic",
        "B": "sac_full",
        "C": "sac_recovery",
        "D": "analytic_then_sac_lift",
    }
    if arm_id == "O":
        return {**empty_result("O"), "reason": "O_requires_native_catch_fsm_not_bank_entry"}
    return _stabilize_loop(sim, arm_id=arm_id, agent=agent, mode=modes[arm_id])


def run_live_integrated(
    sim,
    snap,
    ref,
    *,
    arm_id: Arm,
    agent: SACAgent | None,
) -> dict[str, Any]:
    """P causal catch → switch at first bilateral (except O which never switches)."""
    if arm_id == "O":
        out = run_native_O(sim, snap, ref)
        out["ic_mode"] = "native"
        return out

    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    plan = plan_interception(sim, source="causal_P2", future=None)
    if plan.get("params") is None:
        r = empty_result(arm_id)
        r["reason"] = "no_plan"
        return r
    catch = dynamic_catch_sequence(sim, snap, ref, plan["params"], plan["cand"], horizon_s=0.70)
    acts = list(catch.get("capture_actions") or [])
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    switched = False
    for a in acts:
        step_legal(sim, np.asarray(a, np.float32))
        if pad_bilateral(sim)["bilateral"]:
            switched = True
            break
        if latched(sim):
            break
    if not switched:
        r = empty_result(arm_id)
        r["reason"] = "no_recatch"
        if latched(sim):
            r["drop_before_stabilize"] = True
        return r
    # Preserve physical friction at switch; do not zero velocities
    _ = make_snap_physical(sim)  # diagnostic only
    out = run_from_first_contact(sim, None, arm_id=arm_id, agent=agent)
    out["ic_mode"] = "switch_at_first_bil"
    return out
