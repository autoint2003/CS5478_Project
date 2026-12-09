"""Matched baselines for C0.

A — Existing complete C Oracle: privileged catch search + lift + pose_correct_and_handoff.
B — Standalone C Oracle without precision: privileged catch search + Stage-1 lift only.
C — Simplified C0 online state machine (no privileged multi-rollout search, no pose restore).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.expert_search import lift_and_validate, run_stage1_catch_and_lift, search_catch
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from experiments.precision.c0_standalone_recatch.controller import run_c0
from experiments.precision.c0_standalone_recatch.metrics import (
    empty_trace,
    finalize_failure,
    grasp_pose_summary,
    hold_survival,
    relative_motion,
)
from training.recovery_execution import restore_ballistic


def _instrument_from_catch(sim, catch_out: dict, t0: float, tr: dict) -> dict:
    """Fill recatch metrics from a catch search result already executed into ``sim`` state
    (callers restore and replay; this helper only reads catch_out metadata when sim is at post-catch)."""
    if catch_out.get("end_bilateral") and catch_out.get("genuine_detach_gap"):
        tr["airborne_recatch"] = True
    elif catch_out.get("end_bilateral"):
        tr["airborne_recatch"] = True
        tr["mechanism_note"] = catch_out.get("mechanism")
    if catch_out.get("first_bil_t") is not None:
        tr["t_first_recatch_s"] = float(catch_out["first_bil_t"])
    if catch_out.get("vrel_at_first_contact") is not None:
        tr["v_rel_at_closure"] = float(catch_out["vrel_at_first_contact"])
    if catch_out.get("continuous_150") or float(catch_out.get("max_consec_bil") or 0) >= 0.5:
        tr["stable_recatch"] = True
        tr["t_stable_recatch_s"] = float(catch_out.get("first_bil_t") or 0.0) + float(catch_out.get("max_consec_bil") or 0.0)
    if catch_out.get("ground_drop"):
        if tr["airborne_recatch"]:
            tr["drop_after_recatch"] = True
        else:
            tr["drop_before_recatch"] = True
    if not catch_out.get("end_bilateral") and not catch_out.get("ground_drop"):
        tr["tracking_timeout"] = True
    tr["mechanism_note"] = catch_out.get("mechanism")
    return tr


def run_oracle_A(sim, snap, ref, *, rng: np.random.Generator, max_rollouts: int = 24) -> dict[str, Any]:
    """Complete historical C Oracle (catch search + lift_and_validate with pose_correct)."""
    tr = empty_trace()
    tr["stage"] = "ORACLE_A"
    search = search_catch(sim, snap, ref, rng=rng, max_rollouts=max_rollouts)
    best = search.get("best")
    if best is None:
        tr["tracking_timeout"] = True
        return finalize_failure(tr)
    _instrument_from_catch(sim, best, 0.0, tr)
    lift = lift_and_validate(sim, snap, ref, best)
    if lift.get("ok") or lift.get("SUCCESS_NEW"):
        tr["lift_success"] = True
        tr["stable_recatch"] = True
        tr["airborne_recatch"] = True
        # After lift_and_validate the sim is at post-handoff / SUCCESS path; survival via flag
        if lift.get("SUCCESS_NEW"):
            tr["survival_12s"] = True
        else:
            # Stage reached elevated but SUCCESS_NEW false — try hold survival if still bilateral
            if pad_bilateral(sim)["bilateral"] and not latched(sim):
                tr["final_grasp_pose"] = grasp_pose_summary(sim)
                surv = hold_survival(sim)
                tr["survival_12s"] = bool(surv["survived_12s"])
            else:
                tr["drop_after_recatch"] = True
    else:
        stage = str(lift.get("stage") or "catch")
        if stage == "catch":
            if latched(sim) or lift.get("reason") == "GROUND_DROP":
                tr["drop_before_recatch"] = not tr["airborne_recatch"]
                tr["drop_after_recatch"] = bool(tr["airborne_recatch"])
            else:
                tr["tracking_timeout"] = not tr["airborne_recatch"]
        elif stage == "lift":
            tr["drop_after_recatch"] = True
        else:
            # pose_correct failure after lift
            if pad_bilateral(sim)["bilateral"] and not latched(sim):
                tr["lift_success"] = True
                tr["final_grasp_pose"] = grasp_pose_summary(sim)
                surv = hold_survival(sim)
                tr["survival_12s"] = bool(surv["survived_12s"])
            else:
                tr["drop_after_recatch"] = True
    if tr["final_grasp_pose"] is None and not latched(sim) and pad_bilateral(sim)["bilateral"]:
        tr["final_grasp_pose"] = grasp_pose_summary(sim)
    rm = relative_motion(sim)
    if tr["v_rel_after_closure"] is None and tr["airborne_recatch"]:
        tr["v_rel_after_closure"] = rm["v_rel_norm"]
        tr["w_rel_after_closure"] = rm["w_rel_norm"]
    return finalize_failure(tr)


def run_oracle_B(sim, snap, ref, *, rng: np.random.Generator, max_rollouts: int = 24) -> dict[str, Any]:
    """Standalone C without precision correction (Stage-1 catch + lift only)."""
    tr = empty_trace()
    tr["stage"] = "ORACLE_B"
    search = search_catch(sim, snap, ref, rng=rng, max_rollouts=max_rollouts)
    best = search.get("best")
    if best is None:
        tr["tracking_timeout"] = True
        return finalize_failure(tr)
    _instrument_from_catch(sim, best, 0.0, tr)
    lift = run_stage1_catch_and_lift(sim, snap, ref, best)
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
        reason = str(lift.get("reason") or "")
        stage = str(lift.get("stage") or "catch")
        if stage == "catch":
            if reason == "GROUND_DROP":
                tr["drop_before_recatch"] = not tr["airborne_recatch"]
                tr["drop_after_recatch"] = bool(tr["airborne_recatch"])
            else:
                tr["tracking_timeout"] = not tr["airborne_recatch"]
        else:
            tr["drop_after_recatch"] = True
    return finalize_failure(tr)


def run_controller_C(sim, snap, ref) -> dict[str, Any]:
    return run_c0(sim, snap, ref)
