"""Part E — Matched O / F / P / C0 controllers with shared Stage-1 lift path for F/P."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import CatchParams, dynamic_catch_sequence
from data_generation.oracles.plan_c.expert_search import run_stage1_catch_and_lift, search_catch
from data_generation.oracles.plan_c.future_trajectory import (
    hold_action,
    pad_bilateral,
    record_no_intervention_future,
    sample_kin,
)
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c0_standalone_recatch.baselines import run_oracle_B
from experiments.precision.c0_standalone_recatch.controller import run_c0
from experiments.precision.c0_standalone_recatch.metrics import (
    empty_trace,
    finalize_failure,
    grasp_pose_summary,
    hold_survival,
    relative_motion,
)
from experiments.precision.c1_causal_interception.paths import LIFT_TARGET_Z, STABLE_HOLD_S
from experiments.precision.c1_causal_interception.planner import plan_interception
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from training.recovery_execution import make_snap, restore_ballistic


def _fill_from_catch(tr: dict, catch_out: dict) -> dict:
    if catch_out.get("end_bilateral"):
        tr["airborne_recatch"] = True
    if catch_out.get("first_bil_t") is not None:
        tr["t_first_recatch_s"] = float(catch_out["first_bil_t"])
    if catch_out.get("vrel_at_first_contact") is not None:
        tr["v_rel_at_closure"] = float(catch_out["vrel_at_first_contact"])
    max_c = float(catch_out.get("max_consec_bil") or 0)
    if catch_out.get("continuous_150") or max_c >= STABLE_HOLD_S:
        tr["stable_recatch"] = True
        tr["t_stable_recatch_s"] = float(catch_out.get("first_bil_t") or 0.0) + max_c
    if catch_out.get("ground_drop"):
        if tr["airborne_recatch"]:
            tr["drop_after_recatch"] = True
        else:
            tr["drop_before_recatch"] = True
    if not catch_out.get("end_bilateral") and not catch_out.get("ground_drop"):
        if not catch_out.get("closing_triggered"):
            tr["tracking_timeout"] = True
        else:
            tr["closure_without_usable_contact"] = True
    tr["mechanism_note"] = catch_out.get("mechanism")
    tr["intercept_t_c"] = catch_out.get("t_c")
    tr["intercept_timing_error"] = None
    if catch_out.get("first_bil_t") is not None and catch_out.get("t_c") is not None:
        tr["intercept_timing_error"] = float(catch_out["first_bil_t"]) - float(catch_out["t_c"])
    return tr


def _stage1_after_catch(sim, snap, ref, catch_out: dict, tr: dict) -> dict:
    lift = run_stage1_catch_and_lift(sim, snap, ref, catch_out, vz_up=0.10, target_z=LIFT_TARGET_Z)
    if lift.get("ok"):
        tr["lift_success"] = True
        tr["stable_recatch"] = True
        tr["airborne_recatch"] = True
        tr["final_grasp_pose"] = grasp_pose_summary(sim)
        rm = relative_motion(sim)
        tr["v_rel_after_closure"] = rm["v_rel_norm"]
        tr["w_rel_after_closure"] = rm["w_rel_norm"]
        surv = hold_survival(sim)
        tr["survival_12s"] = bool(surv["survived_12s"])
        if not tr["survival_12s"] and surv["reason"] == "DROP":
            tr["drop_after_recatch"] = True
    else:
        stage = str(lift.get("stage") or "catch")
        reason = str(lift.get("reason") or "")
        if stage == "catch":
            if reason == "GROUND_DROP":
                tr["drop_before_recatch"] = not tr["airborne_recatch"]
                tr["drop_after_recatch"] = bool(tr["airborne_recatch"])
            elif not tr.get("airborne_recatch"):
                if tr.get("closure_without_usable_contact"):
                    pass
                else:
                    tr["tracking_timeout"] = True
        else:
            tr["drop_after_recatch"] = True
    return tr


def run_O(sim, snap, ref, *, rng: np.random.Generator, max_rollouts: int = 16) -> dict[str, Any]:
    """Original privileged Stage-1 Oracle (multi-rollout hindsight search)."""
    tr = empty_trace()
    tr["stage"] = "O"
    tr["closure_without_usable_contact"] = False
    tr["controller"] = "O"
    # Reuse C0 Stage-1 Oracle B path for matched metrics
    rec = run_oracle_B(sim, snap, ref, rng=rng, max_rollouts=max_rollouts)
    rec["controller"] = "O"
    rec.setdefault("closure_without_usable_contact", False)
    rec["plan_wall_ms"] = None
    rec["n_search_rollouts"] = max_rollouts
    rec["info_class"] = "future_tape+counterfactual_search+hindsight"
    return rec


def run_FP(
    sim,
    snap,
    ref,
    *,
    source: str,
    closure_latency_s: float = 0.06,
) -> dict[str, Any]:
    """F: privileged tape + deterministic plan + single catch execution.
    P: causal P2 prediction + same selection/execution.
    Shared FSM: dynamic_catch_sequence + Stage-1 lift. No multi-rollout search.
    """
    tr = empty_trace()
    tr["stage"] = source
    tr["controller"] = "F" if source == "privileged_tape" else "P"
    tr["closure_without_usable_contact"] = False
    tr["info_class"] = (
        "future_physical_obs+deterministic_score+single_exec"
        if source == "privileged_tape"
        else "causal_P2+deterministic_score+single_exec"
    )

    future = None
    if source == "privileged_tape":
        future = record_no_intervention_future(sim, snap, max_s=0.90)

    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    plan = plan_interception(sim, source=source, future=future, closure_latency_s=closure_latency_s)
    tr["plan_wall_ms"] = plan["plan_wall_ms"]
    tr["n_candidates"] = plan["n_candidates"]
    tr["n_feasible"] = plan["n_feasible"]
    tr["pred_error_at_plan"] = None
    if plan["best"] is None or plan["params"] is None:
        tr["tracking_timeout"] = True
        return finalize_failure(tr)

    # Diagnostic: if privileged tape available for P, measure prediction error at chosen t_c
    if source != "privileged_tape":
        fut = record_no_intervention_future(sim, snap, max_s=0.90)
        rows = fut.get("rows") or []
        if rows:
            t_c = float(plan["best"]["t_c"])
            t_arr = np.array([float(r["t_rel"]) for r in rows], float)
            j = int(np.argmin(np.abs(t_arr - t_c)))
            gt = rows[j]
            pe = float(np.linalg.norm(plan["best"]["p_grasp"] - (
                np.asarray(gt["p_obj"], float) + float(plan["best"]["s"]) * np.asarray(gt["u_obj"], float)
            )))
            tr["pred_error_at_plan"] = pe
            tr["t_ground_diag"] = fut.get("t_ground_drop")

    catch = dynamic_catch_sequence(sim, snap, ref, plan["params"], plan["cand"], horizon_s=0.70)
    # Strip pose_correct actions: use capture_actions only for Stage-1
    catch = dict(catch)
    catch["actions"] = list(catch.get("capture_actions") or catch.get("actions") or [])
    _fill_from_catch(tr, catch)
    tr["n_search_rollouts"] = 1
    tr["intercept_t_c"] = plan["best"]["t_c"]
    tr["v_rel_est_plan"] = plan["best"].get("v_rel_est")
    _stage1_after_catch(sim, snap, ref, catch, tr)
    return finalize_failure(tr)


def run_C0(sim, snap, ref) -> dict[str, Any]:
    rec = run_c0(sim, snap, ref)
    rec["controller"] = "C0"
    rec.setdefault("closure_without_usable_contact", False)
    rec["plan_wall_ms"] = None
    rec["n_search_rollouts"] = 0
    rec["info_class"] = "causal_online_state_machine"
    return rec


def run_P_at_hz(
    sim,
    snap,
    ref,
    *,
    n_sub: int,
    closure_latency_s: float = 0.06,
) -> dict[str, Any]:
    """Causal P planner + catch FSM stepped at variable control frequency.

    Physics timestep and velocity limits unchanged. open_steps / force_close scaled in time.
    """
    from controllers.recovery.action_map import TAU_OPEN, TAU_SECURE, W_MAX
    from data_generation.oracles.plan_b.release_recatch import _action_from
    from data_generation.oracles.plan_c.dynamic_catch import _should_close, jaw_state
    from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, empty_bilateral_stats, update_bilateral_stats
    from experiments.precision.c0_standalone_recatch.paths import DT as DT50

    tr = empty_trace()
    tr["controller"] = f"P_nsub{n_sub}"
    tr["closure_without_usable_contact"] = False
    dt_pol = float(sim.model.opt.timestep) * int(n_sub)
    scale = DT50 / dt_pol  # more steps per second at higher Hz

    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    plan = plan_interception(sim, source="causal_P2", future=None, closure_latency_s=closure_latency_s)
    tr["plan_wall_ms"] = plan["plan_wall_ms"]
    if plan["best"] is None or plan["params"] is None:
        tr["tracking_timeout"] = True
        return finalize_failure(tr)

    params = plan["params"]
    cand = plan["cand"]
    t_c = float(cand["t_c"])
    s = float(cand["s"])
    p_tgt = np.asarray(cand["p_grasp"], float).copy()
    v_tgt = np.asarray(cand["v_grasp"], float).copy()
    u = np.asarray(cand["u"], float).copy()

    open_steps = max(1, int(round(params.open_steps * scale)))
    force_close_s = float(params.force_close_after_s)
    # time-equivalent CatchParams for close gate
    close_p = CatchParams(
        open_steps=open_steps,
        match=params.match,
        approach_gain=params.approach_gain,
        force_close_after_s=force_close_s,
        close_vrel_max=params.close_vrel_max,
        brake=params.brake,
        wrist_gain=params.wrist_gain,
        t_c=t_c,
        s_axial=s,
    )

    t0 = float(sim.data.time)
    n_steps = int(round(0.70 / dt_pol))
    opened = False
    closing = False
    first_bil_t = None
    bil = empty_bilateral_stats()
    saw_gap = False
    contact_free = 0.0

    for i in range(n_steps):
        t_rel = float(sim.data.time) - t0
        k = sample_kin(sim)
        js = jaw_state(sim)
        if t_rel + 1e-12 >= t_c - 0.02:
            from data_generation.oracles.plan_c.future_trajectory import grasp_point, grasp_point_vel

            p_tgt = grasp_point(k["p_obj"], k["u_obj"], s)
            v_tgt = grasp_point_vel(k["v_obj"], k["w_obj"], k["u_obj"], s)
            u = k["u_obj"].copy()
        pinch_w = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z], float)
        err = p_tgt - pinch_w
        remain = max(t_c - t_rel, 0.02)
        if i < open_steps:
            grip_a, tau = -1.0, TAU_OPEN
            opened = True
        else:
            opened = True
            if not closing and _should_close(js, close_p, t_rel, True):
                closing = True
                tr["v_rel_at_closure"] = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
            if closing:
                grip_a, tau = 1.0, TAU_SECURE
            else:
                grip_a, tau = -1.0, TAU_OPEN
        pb = pad_bilateral(sim)
        if pb["bilateral"] and first_bil_t is None:
            first_bil_t = t_rel
        brake_active = first_bil_t is not None and t_rel >= first_bil_t + 0.04
        if brake_active and pb["bilateral"]:
            v_cmd = (1.0 - params.brake) * params.match * v_tgt + 0.15 * err
        else:
            v_cmd = params.approach_gain * (err / remain) + params.match * v_tgt
        z_h = k["R_hand"][:, 2]
        u_n = u / max(float(np.linalg.norm(u)), 1e-12)
        u_align = -u_n if float(np.dot(z_h, -u_n)) >= float(np.dot(z_h, u_n)) else u_n
        axis = np.cross(z_h, u_align)
        ang = float(np.linalg.norm(axis))
        if ang > 1e-8:
            w_body = k["R_hand"].T @ ((axis / ang) * min(ang * params.wrist_gain, float(W_MAX)))
        else:
            w_body = np.zeros(3)
        a = _action_from(sim, v_cmd, w_body, tau)
        a[6] = grip_a
        step_legal_nsub(sim, a, n_sub)
        pb = pad_bilateral(sim)
        if not pb["any_pad"]:
            contact_free += dt_pol
            if contact_free >= dt_pol:
                saw_gap = True
        else:
            contact_free = 0.0
        update_bilateral_stats(bil, bool(pb["bilateral"]), float(sim.data.time) - t0, dt_pol)
        if latched(sim):
            break

    if first_bil_t is not None and saw_gap:
        tr["airborne_recatch"] = True
        tr["t_first_recatch_s"] = float(first_bil_t)
    max_c = float(bil.get("max_consecutive_bil_s") or 0)
    if max_c >= STABLE_HOLD_S:
        tr["stable_recatch"] = True
        tr["t_stable_recatch_s"] = float(first_bil_t or 0.0) + max_c
    if latched(sim):
        if tr["airborne_recatch"]:
            tr["drop_after_recatch"] = True
        else:
            tr["drop_before_recatch"] = True
    elif closing and not tr["airborne_recatch"]:
        tr["closure_without_usable_contact"] = True
    elif not tr["airborne_recatch"]:
        tr["tracking_timeout"] = True

    # Stage-1 lift if stable-ish bilateral
    if pad_bilateral(sim)["bilateral"] and not latched(sim) and tr["airborne_recatch"]:
        # short hold then lift
        for _ in range(int(round(0.16 / dt_pol))):
            step_legal_nsub(sim, hold_action(1.0), n_sub)
            if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                tr["drop_after_recatch"] = True
                break
        if not tr["drop_after_recatch"]:
            while float(sample_kin(sim)["obj_z"]) < LIFT_TARGET_Z - 0.02:
                if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                    tr["drop_after_recatch"] = True
                    break
                a = _action_from(sim, np.array([0.0, 0.0, 0.08]), np.zeros(3), TAU_SECURE)
                a[6] = 1.0
                step_legal_nsub(sim, a, n_sub)
                if float(sim.data.time) - t0 > 8.0:
                    break
            if pad_bilateral(sim)["bilateral"] and not latched(sim):
                tr["lift_success"] = True
                tr["stable_recatch"] = True
                tr["final_grasp_pose"] = grasp_pose_summary(sim)
                # survival still at 50 Hz hold (authority-equivalent closed grip)
                surv = hold_survival(sim)
                tr["survival_12s"] = bool(surv["survived_12s"])
    tr["n_search_rollouts"] = 1
    tr["control_hz"] = 1.0 / dt_pol
    tr["intercept_t_c"] = t_c
    return finalize_failure(tr)


def capture_bank_state(sim, *, meta: dict) -> dict[str, Any]:
    """Exact simulator state + light controller memory for post-recatch bank."""
    snap = make_snap(sim)
    return {
        "snap": snap,
        "meta": dict(meta),
        "qpos": np.asarray(sim.data.qpos, float).copy(),
        "qvel": np.asarray(sim.data.qvel, float).copy(),
        "time": float(sim.data.time),
        "kin": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in sample_kin(sim).items() if k in (
                    "p_obj", "v_obj", "w_obj", "u_obj", "p_hand", "v_hand", "obj_z")},
        "bilateral": bool(pad_bilateral(sim)["bilateral"]),
        "ground_drop": int(latched(sim)),
    }
