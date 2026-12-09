"""Single-candidate execution: catch FSM → frozen analytic A → lift → 12s survival."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import CatchParams, dynamic_catch_sequence
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c0_standalone_recatch.metrics import hold_survival
from experiments.precision.c2_stabilize_sac.analytic import (
    AnalyticMemory,
    AnalyticParams,
    analytic_action,
    choose_axial,
)
from experiments.precision.c3_interception_learn.paths import (
    CATCH_HORIZON_S,
    DT,
    LIFT_TARGET_Z,
    LOST_FLICKER_STEPS,
    MAX_STAB_STEPS,
    STABLE_HOLD_S,
    STABLE_VREL,
)
from training.recovery_execution import restore_ballistic


def empty_outcome() -> dict[str, Any]:
    return {
        "airborne_recatch": False,
        "stable_recatch": False,
        "lift_success": False,
        "survival_12s": False,
        "drop_stage": None,  # before_recatch | stabilize | lift | hold | none
        "genuine_detach_gap": False,
        "t_first_contact_s": None,
        "t_airborne_recatch_s": None,
        "t_stable_s": None,
        "v_rel_at_contact": None,
        "w_rel_at_contact": None,
        "mechanism": None,
        "wall_catch_s": None,
        "wall_total_s": None,
    }


def _analytic_continue(sim, *, t0_ep: float) -> dict[str, Any]:
    """Frozen C2 analytic stabilizer from live post-catch state (no tape replay)."""
    out = {
        "stable_recatch": False,
        "lift_success": False,
        "survival_12s": False,
        "drop_stage": None,
        "t_stable_s": None,
    }
    mem = AnalyticMemory(s_axial=choose_axial(sim))
    # If already bilateral after genuine catch, start bil clock
    if pad_bilateral(sim)["bilateral"]:
        mem.t_since_bil = DT
    params = AnalyticParams()
    lost = 0
    for _ in range(MAX_STAB_STEPS):
        if latched(sim):
            out["drop_stage"] = "lift" if mem.lift_mode else "stabilize"
            break
        pb = pad_bilateral(sim)
        k = sample_kin(sim)
        v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
        if pb["bilateral"]:
            lost = 0
        else:
            lost += 1
        a = analytic_action(sim, mem, params)
        # enforce stable gate consistent with contract
        if pb["bilateral"] and v_rel <= STABLE_VREL:
            pass  # analytic_action already tracks bil_run_s
        if mem.stable and out["t_stable_s"] is None:
            out["t_stable_s"] = float(sim.data.time) - t0_ep
            out["stable_recatch"] = True
            mem.lift_mode = True
        step_legal(sim, a)
        if lost >= LOST_FLICKER_STEPS and not pad_bilateral(sim)["any_pad"]:
            out["drop_stage"] = "lift" if mem.lift_mode else "stabilize"
            break
        if mem.lift_mode and float(sample_kin(sim)["obj_z"]) >= LIFT_TARGET_Z - 0.02 and pad_bilateral(sim)["bilateral"]:
            out["lift_success"] = True
            out["stable_recatch"] = True
            break
    if out["lift_success"] and pad_bilateral(sim)["bilateral"] and not latched(sim):
        hs = hold_survival(sim)
        out["survival_12s"] = bool(hs["survived_12s"])
        if not out["survival_12s"] and hs["reason"] == "DROP":
            out["drop_stage"] = "hold"
    return out


def execute_candidate(
    sim,
    snap,
    ref,
    params: CatchParams,
    *,
    run_survival: bool = True,
) -> dict[str, Any]:
    """Exact restore → live catch → analytic A. Commands recomputed from live state."""
    import time

    t_wall0 = time.perf_counter()
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    t0 = float(sim.data.time)
    start_bil = bool(pad_bilateral(sim)["bilateral"])

    catch = dynamic_catch_sequence(sim, snap, ref, params, None, horizon_s=CATCH_HORIZON_S)
    wall_catch = time.perf_counter() - t_wall0

    out = empty_outcome()
    out["mechanism"] = catch.get("mechanism")
    out["genuine_detach_gap"] = bool(catch.get("genuine_detach_gap"))
    out["wall_catch_s"] = float(wall_catch)
    out["start_bilateral"] = start_bil
    out["params"] = {
        "t_c": params.t_c, "s_axial": params.s_axial, "match": params.match,
        "approach_gain": params.approach_gain, "force_close_after_s": params.force_close_after_s,
        "wrist_gain": params.wrist_gain, "open_steps": params.open_steps,
        "close_vrel_max": params.close_vrel_max, "brake": params.brake,
    }

    # Strict airborne recatch: detach gap then bilateral (not impact-coincident preservation)
    genuine = bool(catch.get("genuine_detach_gap"))
    got_bil = bool(catch.get("end_bilateral") or catch.get("first_bil_t") is not None)
    if genuine and got_bil and not int(catch.get("ground_drop") or 0):
        out["airborne_recatch"] = True
        out["t_airborne_recatch_s"] = catch.get("first_bil_t")
        out["t_first_contact_s"] = catch.get("first_pad_t")
        out["v_rel_at_contact"] = catch.get("vrel_at_first_contact")
    elif not genuine and got_bil:
        # Preservation / partial slip — NOT airborne recatch under C3 contract
        out["mechanism"] = catch.get("mechanism") or "NO_DETACH_PRESERVATION"
        out["wall_total_s"] = time.perf_counter() - t_wall0
        return out
    else:
        out["drop_stage"] = "before_recatch" if catch.get("ground_drop") else None
        out["wall_total_s"] = time.perf_counter() - t_wall0
        return out

    # Land at post-catch without pose_correct: replay THIS candidate's capture_actions only
    acts = list(catch.get("capture_actions") or [])
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    for a in acts:
        step_legal(sim, np.asarray(a, np.float32))
        if latched(sim):
            break
    k = sample_kin(sim)
    out["w_rel_at_contact"] = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))

    if latched(sim) or not pad_bilateral(sim)["bilateral"]:
        out["drop_stage"] = "stabilize"
        out["wall_total_s"] = time.perf_counter() - t_wall0
        return out

    if not run_survival:
        out["wall_total_s"] = time.perf_counter() - t_wall0
        return out

    cont = _analytic_continue(sim, t0_ep=t0)
    out["stable_recatch"] = bool(cont["stable_recatch"])
    out["lift_success"] = bool(cont["lift_success"])
    out["survival_12s"] = bool(cont["survival_12s"])
    out["t_stable_s"] = cont.get("t_stable_s")
    if cont.get("drop_stage"):
        out["drop_stage"] = cont["drop_stage"]
    elif out["survival_12s"]:
        out["drop_stage"] = "none"
    out["wall_total_s"] = time.perf_counter() - t_wall0
    return out
