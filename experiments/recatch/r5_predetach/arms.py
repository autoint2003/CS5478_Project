"""Matched control arms A/B/C/D — live physics only, no training."""

from __future__ import annotations

import numpy as np

from data_generation.oracles.plan_c.expert_search import rebuild_settled_root
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral
from data_generation.oracles.plan_c.interception import (
    DT,
    N_SUB,
    TimelineEvents,
    _policy_hold_substeps,
    ball_hits,
    launch_ball,
)
from envs.outcomes.ground_drop import arm, disarm, latched, restore_state as restore_drop
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r0_direct_rl.reward import potential
from experiments.recatch.r0_direct_rl.sac import SACAgent
from experiments.recatch.r5_predetach.policy import outcome_from_info, reset_collision, run_r0_from_obs
from experiments.recatch.r5_predetach.state import capture_bundle, physical_features, restore_bundle


def _attach_env_at_live(env: DirectRecatchEnv, *, prev_a: np.ndarray, mode: str) -> np.ndarray:
    """Bind env counters onto the live sim. Does not rewrite qpos/qvel/ctrl."""
    env._reset_episode_state()
    env.entry = {"force_detached": mode == "detach", "synthetic": False, "ic_id": "live"}
    # Keep ground-drop detector armed on the live post-impact branch.
    arm(env.sim)
    env.t0 = float(env.sim.data.time)
    env.prev_a = np.asarray(prev_a, np.float32).reshape(7).copy()
    pb = pad_bilateral(env.sim)
    env.start_bilateral = True
    if mode == "detach":
        env.had_detach = True
        env.lost_run_s = 0.020
        env.contact_free_run = 0.0 if pb["any_pad"] else env.dt_pol
    else:
        # Still possibly grasped (impact / early delay).
        env.had_detach = not bool(pb["bilateral"])
        env.lost_run_s = 0.0 if pb["bilateral"] else env.dt_pol
        env.contact_free_run = 0.0 if pb["any_pad"] else env.dt_pol
    env.prev_phi = potential(env.sim)
    return env.observe()


def arm_a_early_r0(env: DirectRecatchEnv, agent: SACAgent, donor: dict) -> dict:
    """Activate R0 at impact Snap A; record R0-produced loss/detach states."""
    obs, _ = reset_collision(env, donor)
    none_bil = 0.0
    first_loss_bundle = None
    confirmed_bundle = None
    first_loss_feat = None
    confirmed_feat = None
    pre_loss_contact = None
    was_bil = True
    done = False
    info: dict = {}
    steps = 0
    while not done and steps < env.max_steps:
        pb0 = pad_bilateral(env.sim)
        if was_bil and pb0["bilateral"]:
            # keep last bilateral contact geometry
            pre_loss_contact = physical_features(env.sim)
        a = agent.act(obs, deterministic=True, update_norm=False)
        obs, _, term, trunc, info = env.step(a)
        steps += 1
        pb = pad_bilateral(env.sim)
        if was_bil and not pb["bilateral"] and first_loss_bundle is None:
            first_loss_bundle = capture_bundle(env)
            first_loss_feat = physical_features(env.sim)
        if not pb["bilateral"]:
            none_bil += env.dt_pol
        else:
            none_bil = 0.0
        if none_bil + 1e-12 >= 0.020 and confirmed_bundle is None and first_loss_feat is not None:
            confirmed_bundle = capture_bundle(env)
            confirmed_feat = physical_features(env.sim)
        was_bil = bool(pb["bilateral"])
        done = term or trunc

    out = outcome_from_info(info)
    out.update({
        "arm": "A",
        "ic_id": donor["ic_id"],
        "policy_steps": steps,
        "produced_first_loss": first_loss_bundle is not None,
        "produced_confirmed_detach": confirmed_bundle is not None,
        "detach_feat": confirmed_feat,
        "first_loss_feat": first_loss_feat,
        "pre_loss_contact": pre_loss_contact,
        "first_loss_bundle": first_loss_bundle,
        "confirmed_bundle": confirmed_bundle,
        "opening_trace_min": float(np.min(env.opening_trace)) if env.opening_trace else None,
        "opening_trace_max": float(np.max(env.opening_trace)) if env.opening_trace else None,
        "sat_frac": (
            float(np.mean([np.mean(np.abs(x) >= 0.999) for x in env.action_trace]))
            if env.action_trace else None
        ),
    })
    return out


def arm_b_restore_continue(
    env: DirectRecatchEnv,
    agent: SACAgent,
    donor: dict,
    arm_a_row: dict,
    *,
    twin_env: DirectRecatchEnv | None = None,
) -> dict:
    """Restore A-produced confirmed detach and continue R0; check restore equivalence."""
    bundle = arm_a_row.get("confirmed_bundle")
    if bundle is None:
        return {
            "arm": "B",
            "ic_id": donor["ic_id"],
            "skipped": True,
            "reason": "arm_A_no_confirmed_detach",
            "airborne_recatch": False,
            "stable_recatch": False,
            "lift_success": False,
            "survival_12s": False,
            "restore_equivalence": {"checked": False},
        }
    obs = restore_bundle(env, bundle)
    eq = {"checked": False}
    if twin_env is not None:
        obs_t = restore_bundle(twin_env, bundle)
        a0 = agent.act(obs, deterministic=True, update_norm=False)
        a_t = agent.act(obs_t, deterministic=True, update_norm=False)
        nobs, r, term, trunc, info = env.step(a0)
        nobs_t, r_t, term_t, trunc_t, _ = twin_env.step(a_t)
        eq = {
            "checked": True,
            "obs0_match": bool(np.allclose(obs, obs_t, atol=1e-6)),
            "act_match": bool(np.allclose(a0, a_t, atol=1e-7)),
            "nobs_match": bool(np.allclose(nobs, nobs_t, atol=1e-5)),
            "reward_match": bool(abs(float(r) - float(r_t)) < 1e-6),
            "term_match": bool(term == term_t and trunc == trunc_t),
        }
        if term or trunc:
            out = outcome_from_info(info)
            out.update({
                "arm": "B", "ic_id": donor["ic_id"], "skipped": False,
                "restore_equivalence": eq, "policy_steps": 1,
                "label_match_A": {
                    "airborne": out["airborne_recatch"] == arm_a_row.get("airborne_recatch"),
                    "stable": out["stable_recatch"] == arm_a_row.get("stable_recatch"),
                    "survival": out["survival_12s"] == arm_a_row.get("survival_12s"),
                },
            })
            return out
        obs = nobs
    cont = run_r0_from_obs(env, agent, obs, deterministic=True)
    cont["arm"] = "B"
    cont["ic_id"] = donor["ic_id"]
    cont["skipped"] = False
    cont["restore_equivalence"] = eq
    cont["label_match_A"] = {
        "airborne": cont["airborne_recatch"] == arm_a_row.get("airborne_recatch"),
        "stable": cont["stable_recatch"] == arm_a_row.get("stable_recatch"),
        "survival": cont["survival_12s"] == arm_a_row.get("survival_12s"),
    }
    return cont


def _nominal_to_event(sim, cfg: dict, *, activate_at: str, delay_s: float | None = None) -> dict:
    """Closed-hold from settled grasp until an activation event. Leaves sim live."""
    # Full scene reset avoids ball/latch pollution from prior arms on the same sim.
    if hasattr(sim, "reset"):
        sim.reset()
    else:
        restore_drop(sim, None)
        disarm(sim)
        if hasattr(sim, "park_ball"):
            sim.park_ball()
    pre = rebuild_settled_root(sim, cfg)
    if not pre.get("bilateral"):
        return {"ok": False, "reason": "no_settled_bilateral"}
    restore_drop(sim, None)
    disarm(sim)
    launch_ball(
        sim,
        speed=float(cfg["speed"]),
        approach=str(cfg["approach"]),
        offset=float(cfg["offset"]),
        z_off=float(cfg.get("z_off", 0.0)),
    )
    act = hold_action(1.0)
    t0 = float(sim.data.time)
    ev = TimelineEvents()
    none_bil_run = 0.0
    was_bilateral = True
    armed = False
    rows: list[dict] = []
    max_s = 1.2
    while float(sim.data.time) - t0 < max_s - 1e-9:
        if not armed and ball_hits(sim):
            arm(sim)
            armed = True
        _policy_hold_substeps(sim, act, rows, t0)
        for g in rows[-N_SUB:]:
            tr = float(g["t_rel"])
            if g["ball_hit"] and ev.first_ball_contact_t is None:
                ev.first_ball_contact_t = tr
            bil = bool(g["bilateral"] or (g["cs_nL"] > 0 and g["cs_nR"] > 0))
            if was_bilateral and not bil and ev.first_bilateral_depart_t is None:
                ev.first_bilateral_depart_t = tr
            if not bil:
                none_bil_run += DT
            else:
                none_bil_run = 0.0
            if none_bil_run + 1e-12 >= 0.020 and ev.first_sustained_loss_t is None:
                ev.first_sustained_loss_t = tr
            if g["ground_drop"] and ev.first_ground_drop_t is None:
                ev.first_ground_drop_t = tr
            was_bilateral = bil

        tr_now = float(sim.data.time) - t0
        fire = False
        reason = None
        if activate_at == "impact" and ev.first_ball_contact_t is not None:
            fire, reason = True, "first_impact"
        elif activate_at == "impact_delay" and ev.first_ball_contact_t is not None and delay_s is not None:
            if tr_now + 1e-12 >= float(ev.first_ball_contact_t) + float(delay_s):
                fire, reason = True, f"impact_plus_{int(1000 * delay_s)}ms"
        elif activate_at in ("depart", "first_loss") and ev.first_bilateral_depart_t is not None:
            fire, reason = True, (
                "first_contact_degradation" if activate_at == "depart" else "first_genuine_loss"
            )
        elif activate_at == "confirmed" and ev.first_sustained_loss_t is not None:
            fire, reason = True, "confirmed_detach"

        if latched(sim) and not fire:
            return {
                "ok": False,
                "reason": "ground_before_activation",
                "impact_t": ev.first_ball_contact_t,
                "depart_t": ev.first_bilateral_depart_t,
                "confirmed_t": ev.first_sustained_loss_t,
                "t": tr_now,
            }
        if fire:
            return {
                "ok": True,
                "reason": reason,
                "impact_t": ev.first_ball_contact_t,
                "depart_t": ev.first_bilateral_depart_t,
                "confirmed_t": ev.first_sustained_loss_t,
                "t": tr_now,
                "feat": physical_features(sim),
                "prev_a": act.copy(),
            }
        if latched(sim):
            break
    return {
        "ok": False,
        "reason": "activation_event_never_occurred",
        "impact_t": ev.first_ball_contact_t,
        "depart_t": ev.first_bilateral_depart_t,
        "confirmed_t": ev.first_sustained_loss_t,
        "t": float(sim.data.time) - t0,
    }


def arm_c_nominal_then_r0(env: DirectRecatchEnv, agent: SACAgent, donor: dict) -> dict:
    gate = _nominal_to_event(env.sim, donor["cfg"], activate_at="confirmed")
    if not gate.get("ok"):
        return {
            "arm": "C",
            "ic_id": donor["ic_id"],
            "activation_ok": False,
            "activation_reason": gate.get("reason"),
            "airborne_recatch": False,
            "stable_recatch": False,
            "lift_success": False,
            "survival_12s": False,
            "retention_no_detach": False,
            "unconditional_fail": True,
            "detach_feat": gate.get("feat"),
        }
    obs = _attach_env_at_live(env, prev_a=gate["prev_a"], mode="detach")
    cont = run_r0_from_obs(env, agent, obs, deterministic=True)
    cont.update({
        "arm": "C",
        "ic_id": donor["ic_id"],
        "activation_ok": True,
        "activation_reason": gate.get("reason"),
        "activation_t": gate.get("t"),
        "impact_t": gate.get("impact_t"),
        "detach_feat": gate.get("feat"),
        "unconditional_fail": False,
    })
    return cont


DELAYS = (
    ("impact", None),
    ("impact_delay", 0.020),
    ("impact_delay", 0.040),
    ("impact_delay", 0.060),
    ("depart", None),
    ("first_loss", None),
    ("confirmed", None),
)


def arm_d_delayed(env: DirectRecatchEnv, agent: SACAgent, donor: dict) -> dict:
    rows = []
    for activate_at, delay in DELAYS:
        gate = _nominal_to_event(env.sim, donor["cfg"], activate_at=activate_at, delay_s=delay)
        label = activate_at if delay is None else f"impact_plus_{int(delay * 1000)}ms"
        if activate_at == "first_loss":
            label = "first_genuine_loss"
        elif activate_at == "depart":
            label = "first_contact_degradation"
        elif activate_at == "confirmed":
            label = "confirmed_detach"
        elif activate_at == "impact":
            label = "first_impact"
        if not gate.get("ok"):
            rows.append({
                "activation": label,
                "activation_ok": False,
                "reason": gate.get("reason"),
                "airborne_recatch": False,
                "stable_recatch": False,
                "lift_success": False,
                "survival_12s": False,
                "retention_no_detach": False,
                "counted_unconditional": True,
            })
            continue
        mode = "detach" if activate_at in ("depart", "first_loss", "confirmed") else "early"
        obs = _attach_env_at_live(env, prev_a=gate["prev_a"], mode=mode)
        cont = run_r0_from_obs(env, agent, obs, deterministic=True)
        rows.append({
            "activation": label,
            "activation_ok": True,
            "reason": gate.get("reason"),
            "activation_t": gate.get("t"),
            "airborne_recatch": cont["airborne_recatch"],
            "stable_recatch": cont["stable_recatch"],
            "lift_success": cont["lift_success"],
            "survival_12s": cont["survival_12s"],
            "retention_no_detach": cont.get("retention_no_detach"),
            "term": cont.get("term"),
            "v_rel_at_contact": cont.get("v_rel_at_contact"),
            "counted_unconditional": True,
            "detach_feat": gate.get("feat"),
        })
    return {"arm": "D", "ic_id": donor["ic_id"], "delays": rows}
