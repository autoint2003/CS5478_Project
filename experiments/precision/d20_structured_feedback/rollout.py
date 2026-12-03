"""D20 closed-loop slip_dualloop rollout harness (fp32, 600-step production budget, no global FSM advance)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.residuals import evaluate_slip_goal, measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import _measure_step
from experiments.precision.d17_goal_conditioned_feedback.features import (
    extract_raw_phys, normalize_phys, normalize_ref,
)
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop, check_local_slip_domain, make_slip_goal, restore_d18_ic,
)
from experiments.precision.d20_structured_feedback.common import (
    MAX_SLIP_STEPS, world_up_in_hand, world_vz_from_action,
)

H_SHORT, H_LONG = 160, 300


def run_rollout(*, env, defaults, item, z, cap, controller: Callable[[dict], np.ndarray], norm_stats,
                oracle: bool = False) -> dict[str, Any]:
    tid, tr = item["traj_id"], int(item["t_restart"])
    restore_d18_ic(env, cap, tid, defaults)
    s0 = sample_state(env.sim)
    shadow = LocalSlipDualLoop()
    shadow.reset_entry(s0["fn_tot"])
    cur_ref = np.asarray(z["raw_ref"][tr], np.float32).copy()
    z_ref = float(cur_ref[1])
    tol = float(item["slip_axis_tol_mm"])
    dx_entry = float(z["raw_phys"][tr, 13])
    goal = make_slip_goal(tol)
    prev = np.asarray(z["prev_actions"][tr], np.float32).copy()

    states = [_measure_step(env.sim)]
    acts, prevs, exps, valid = [], [], [], []
    hand_z, cmd_vzw, pre_fa = [], [], []
    domain_alive = True
    for k in range(MAX_SLIP_STEPS):
        hit, _ = evaluate_slip_goal(measure_errors(env.sim), goal)
        if hit and states[-1]["bilateral"]:
            break
        if k == 0:
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist)
            obs_k = np.asarray(z["observations"][tr], np.float32)
            rp_k = np.asarray(z["raw_phys"][tr], np.float32)
        else:
            obs_k = np.asarray(observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                               np.float32)
            rp_k = extract_raw_phys(env.sim)
        enh_k = normalize_phys(rp_k, norm_stats)
        ref_k = normalize_ref(cur_ref, norm_stats)
        st_sim = sample_state(env.sim)
        if domain_alive:
            dom = check_local_slip_domain(env.sim, st_sim, goal, dx_entry=dx_entry, step_from_entry=k,
                                          max_steps=MAX_SLIP_STEPS, require_bilateral=(k > 0))
            domain_alive = dom.valid_for_query
        valid.append(bool(domain_alive))
        pre_mem = shadow.pre_memory()
        s_prop, a_exp = shadow.propose_local_expert(env.sim, st_sim, z_ref)
        exps.append(a_exp if domain_alive else None)
        ctx = {"k": k, "obs": obs_k, "prev": prev, "enh": enh_k, "ref": ref_k, "a_exp": a_exp, "rp": rp_k,
               "z_ref": z_ref, "pre_mem": pre_mem, "st": st_sim}
        act = np.asarray(a_exp if oracle else controller(ctx), np.float32)
        prevs.append(prev.copy())
        hand_z.append(float(rp_k[1]))
        pre_fa.append(float(pre_mem[2]))
        cmd_vzw.append(float(world_vz_from_action(act[:3], world_up_in_hand(rp_k))))
        step_legal(env.sim, act)
        env._prev = act.copy()
        prev = act.copy()
        acts.append(act)
        shadow.commit_executed(s_prop, act)
        states.append(_measure_step(env.sim))
        if states[-1]["support_drop"]:
            break
    res = summarize(states, acts, prevs, exps, valid, z_ref, tol, hand_z, cmd_vzw, pre_fa)
    res.update({"traj_id": tid, "donor_id": item["donor_id"], "restart_id": item["restart_id"]})
    return res


def _window(arr, n):
    return arr[: n + 1]


def summarize(states, actions, prevs, exps, valid, z_ref, tol, hand_z, cmd_vzw, pre_fa) -> dict[str, Any]:
    dz = np.array([s["dz_mm"] for s in states], float)
    bil = np.array([s["bilateral"] for s in states], bool)
    fn = np.array([s["fn_tot"] for s in states], float)
    va = np.array([s["v_along_mm_s"] for s in states], float)
    oz = np.array([s["obj_z"] for s in states], float)
    T = len(states) - 1  # number of executed steps
    A = np.array(actions, float) if actions else np.zeros((0, 7))
    support_drop = bool(states[-1]["support_drop"])

    hit_k = raw_hit_k = loss_k = None
    for k in range(len(states)):
        if raw_hit_k is None and abs(dz[k]) <= tol:
            raw_hit_k = k
        if hit_k is None and abs(dz[k]) <= tol and bool(np.all(bil[: k + 1])):
            hit_k = k
        if loss_k is None and not bil[k]:
            loss_k = k
    goal_valid = hit_k is not None
    ended_budget = (T >= MAX_SLIP_STEPS) and not goal_valid and not support_drop
    irreversible = bool(support_drop or (not bil[-1] and not goal_valid))
    any_loss = loss_k is not None
    transient = bool(any_loss and not irreversible)
    if goal_valid:
        mode = "valid_goal_completion"
    elif raw_hit_k is not None:
        mode = "fall_cross_raw_only"
    elif any_loss:
        mode = "drop_before_raw"
    else:
        mode = "timeout_stuck_bilateral"

    def metrics(n: int) -> dict[str, float]:
        """Metrics on the first n executed steps (states[0..n], actions[0..n-1])."""
        n = max(1, min(n, T)) if T > 0 else 0
        fw, vw, oww = fn[: n + 1], va[: n + 1], oz[: n + 1]
        ex_idx = [k for k in range(n) if exps[k] is not None]
        gb = [float(A[k, 6] - exps[k][6]) for k in ex_idx]
        dgi = [abs((A[k, 6] - prevs[k][6]) - (exps[k][6] - prevs[k][6])) for k in ex_idx]
        return {
            "n_steps": n,
            "hh_err_obj_mm": float(np.mean(np.abs(oww - z_ref)) * 1e3),
            "hh_err_obj_end_mm": float(abs(oww[-1] - z_ref) * 1e3),
            "fn_mean": float(np.mean(fw)), "fn_var": float(np.var(fw)),
            "fn_hf_rms": float(np.sqrt(np.mean(np.diff(fw) ** 2))) if len(fw) > 1 else 0.0,
            "va_mean": float(np.mean(vw)), "va_rms_err": float(np.sqrt(np.mean((vw + 1.0) ** 2))),
            "dz_progress_mm": float(dz[0] - dz[n]),
            "grip_bias": float(np.mean(gb)) if gb else None,
            "grip_mae": float(np.mean(np.abs(gb))) if gb else None,
            "grip_inc_err_mae": float(np.mean(dgi)) if dgi else None,
            "bil_all": bool(np.all(bil[: n + 1])),
        }

    w_end = hit_k if goal_valid else T
    out = {
        "goal_valid": goal_valid, "failure_mode": mode, "hit_time_s": (hit_k * 0.02) if goal_valid else None,
        "any_bilateral_loss": any_loss, "loss_k": loss_k, "irreversible_loss": irreversible,
        "transient_loss_only": transient, "bil_loss_frac": float(1.0 - bil.mean()),
        "support_drop": support_drop, "timeout_preserving_contact": bool(ended_budget and bil[-1]),
        "strict_bilateral": bool(np.all(bil)), "T": T,
        "full": metrics(w_end),
        "H160": {**metrics(H_SHORT), "ended_before_H": bool(T < H_SHORT)},
        "H300": {**metrics(H_LONG), "ended_before_H": bool(T < H_LONG)},
        "valid_query_coverage": float(np.mean(valid[: max(w_end, 1)])) if valid else 0.0,
        # actuation-response audit quantities
        "entry_ez_mm": float((z_ref - oz[0]) * 1e3),
        "mean_cmd_vzw_mm_s": float(np.mean(cmd_vzw) * 1e3) if cmd_vzw else 0.0,
        "mean_abs_cmd_vzw_mm_s": float(np.mean(np.abs(cmd_vzw)) * 1e3) if cmd_vzw else 0.0,
    }
    hz = np.array(hand_z + [np.nan], float)
    if len(hand_z) > 40:
        hv = np.diff(np.array(hand_z)) / 0.02
        cm = np.array(cmd_vzw)[:-1]
        sl = slice(30, None)
        out["late_hand_vz_mm_s_mean"] = float(np.mean(hv[sl]) * 1e3)
        out["late_cmd_vzw_mm_s_mean"] = float(np.mean(cm[sl]) * 1e3)
        out["late_hand_vz_abs_mm_s_mean"] = float(np.mean(np.abs(hv[sl])) * 1e3)
    out["hand_dz_total_mm"] = float((hand_z[-1] - hand_z[0]) * 1e3) if len(hand_z) > 1 else 0.0
    out["obj_dz_total_mm"] = float((oz[-1] - oz[0]) * 1e3)
    return out
