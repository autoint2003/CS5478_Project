"""Instrumented long-horizon autonomous rollouts (student + Oracle baselines)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d1_m111_fidelity_attribution.policies import InterventionPolicy
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import (
    production_cfg,
    run_d_oracle,
)
from experiments.precision.d5_d_only_handoff_ablation.ablation import (
    _geom,
    _geom_ready,
    _probe_handoff_ready,
)
from experiments.precision.d14_horizon_corrected_eval.paths import (
    CHECKPOINT_HORIZONS,
    CORRECTED_HORIZON,
    RHO,
)
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)
from experiments.precision.d14_horizon_corrected_eval.fast_policy import RingPolicy
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action


def _classify_terminal(
    *,
    stop: str,
    auto_sn: bool,
    first_hand: int | None,
    first_irreversible: int | None,
    first_contact: int | None,
    ever_ready: bool,
    n_actions: int,
    max_steps: int,
) -> str:
    if auto_sn:
        return "G_success"
    if stop == "policy_handoff" and not auto_sn:
        return "B_premature_HANDOFF"
    if stop == "budget" and n_actions >= max_steps:
        return "A_horizon_censored"
    if first_irreversible is not None:
        return "D_error_growth_or_irreversible"
    if first_contact is not None and stop == "budget":
        return "E_contact_loss"
    if ever_ready and stop == "budget":
        return "A_horizon_censored_after_geom_ready"
    return "F_unstable_or_other"


def rollout_student(
    env,
    *,
    traj_id: str,
    blob: dict,
    model,
    book,
    device,
    max_pos: int,
    max_steps: int = CORRECTED_HORIZON,
) -> dict[str, Any]:
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    hist = ObservableObsState(0.02)
    env._hist = hist
    env._prev = np.zeros(7, np.float32)
    ring = RingPolicy(model, device, max_pos=max_pos, use_amp=True)
    ring.reset()

    g0 = _geom(env.sim)
    th0 = float(g0.get("dtheta_deg") or 0.0)
    ep0 = float(g0.get("e_pos_mm") or 0.0)

    first_hand = None
    first_contact = None
    first_theta_up = None
    first_epos_up = None
    first_irreversible = None
    first_geom_ready = None
    first_wrong_dir = None  # dtheta increases >2° while e_pos also grows
    ever_ready = False
    contact_loss = 0
    prev_bil = True
    stop = "budget"

    # Sparse series for checkpoint metrics (store every step would be huge)
    # Keep geom every step as compact floats for checkpoints
    dtheta_s: list[float] = []
    epos_s: list[float] = []
    bil_s: list[bool] = []
    ready_s: list[bool] = []

    checkpoints: dict[str, Any] = {}

    def _snap(t_end: int) -> dict:
        if t_end <= 0 or not dtheta_s:
            idx = 0
        else:
            idx = min(t_end, len(dtheta_s)) - 1
        return {
            "t": min(t_end, len(dtheta_s)),
            "dtheta_deg": dtheta_s[idx] if dtheta_s else None,
            "e_pos_mm": epos_s[idx] if epos_s else None,
            "bilateral": bil_s[idx] if bil_s else None,
            "geom_ready": ready_s[idx] if ready_s else False,
            "contact_loss_events_so_far": contact_loss,
            "ever_geom_ready": ever_ready,
            "still_running": stop == "budget" and len(dtheta_s) >= t_end,
        }

    for t in range(max_steps):
        obs = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
            np.float32,
        )
        tok, resid = ring.step(obs, env._prev)
        if tok == HANDOFF:
            if first_hand is None:
                first_hand = t
            stop = "policy_handoff"
            break
        if tok < 0 or tok >= MOTION_K:
            stop = "illegal_token"
            break
        action = decode_m111_action(book, tok, resid, rho=RHO)
        step_legal(env.sim, action)
        env._prev = np.asarray(action, np.float32).copy()

        g = _geom(env.sim)
        th = float(g.get("dtheta_deg") or 0.0)
        ep = float(g.get("e_pos_mm") or 0.0)
        bil = bool(g.get("bilateral", True))
        ready = bool(_geom_ready(g))
        dtheta_s.append(th)
        epos_s.append(ep)
        bil_s.append(bil)
        ready_s.append(ready)

        if prev_bil and not bil:
            contact_loss += 1
            if first_contact is None:
                first_contact = t
        prev_bil = bil
        if ready:
            ever_ready = True
            if first_geom_ready is None:
                first_geom_ready = t
        if t > 5 and th > th0 + 2.0 and first_theta_up is None:
            first_theta_up = t
        if t > 5 and ep > ep0 + 2.0 and first_epos_up is None:
            first_epos_up = t
        if (
            first_wrong_dir is None
            and t > 10
            and th > th0 + 3.0
            and ep > ep0 + 2.0
        ):
            first_wrong_dir = t
        if first_irreversible is None and (not bil) and (th > 25 or ep > 25) and t > 20:
            first_irreversible = t

        # Record checkpoint snapshots when we cross horizons
        for H in CHECKPOINT_HORIZONS:
            key = f"H{H}"
            if key not in checkpoints and (t + 1) >= H:
                checkpoints[key] = _snap(H)

    # Fill remaining checkpoints if terminated early
    for H in CHECKPOINT_HORIZONS:
        key = f"H{H}"
        if key not in checkpoints:
            # Early termination: freeze last state; do not pretend continuation
            snap = _snap(len(dtheta_s))
            snap["terminated_before_horizon"] = True
            snap["terminal_step"] = len(dtheta_s)
            checkpoints[key] = snap

    final_probe = _probe_handoff_ready(env, blob["ref"])
    auto = bool(stop == "policy_handoff" and final_probe.get("SUCCESS_NEW"))
    n_actions = len(dtheta_s)
    category = _classify_terminal(
        stop=stop,
        auto_sn=auto,
        first_hand=first_hand,
        first_irreversible=first_irreversible,
        first_contact=first_contact,
        ever_ready=ever_ready,
        n_actions=n_actions,
        max_steps=max_steps,
    )

    # Cumulative SUCCESS_NEW at each horizon (same stopping semantics)
    cum_sn = {}
    for H in CHECKPOINT_HORIZONS:
        if auto and first_hand is not None and first_hand < H:
            cum_sn[f"H{H}"] = 1
        else:
            cum_sn[f"H{H}"] = 0

    # Progress at 800 vs final
    prog_800 = checkpoints.get("H800") or {}
    prog_final = {
        "t": n_actions,
        "dtheta_deg": dtheta_s[-1] if dtheta_s else None,
        "e_pos_mm": epos_s[-1] if epos_s else None,
        "bilateral": bil_s[-1] if bil_s else None,
        "geom_ready": ready_s[-1] if ready_s else False,
        "ever_geom_ready": ever_ready,
    }

    restore_default_dynamics(env.sim, defaults)
    return {
        "traj_id": traj_id,
        "SUCCESS_NEW": int(auto),
        "terminal_reason": stop,
        "termination_category": category,
        "terminal_step": n_actions if stop != "policy_handoff" else (first_hand or n_actions),
        "n_actions": n_actions,
        "first_HANDOFF_prediction_t": first_hand,
        "first_significant_physical_divergence_t": first_theta_up or first_epos_up,
        "first_theta_increase_t": first_theta_up,
        "first_epos_increase_t": first_epos_up,
        "first_contact_instability_t": first_contact,
        "first_incorrect_correction_direction_t": first_wrong_dir,
        "first_irreversible_control_failure_t": first_irreversible,
        "first_geometrically_ready_t": first_geom_ready,
        "contact_loss_events": contact_loss,
        "ever_geom_ready": int(ever_ready),
        "diagnostic_final_SUCCESS_NEW": int(bool(final_probe.get("SUCCESS_NEW"))),
        "final_dtheta_deg": prog_final["dtheta_deg"],
        "final_e_pos_mm": prog_final["e_pos_mm"],
        "final_bilateral": prog_final["bilateral"],
        "progress_at_800": prog_800,
        "progress_at_final": prog_final,
        "checkpoints": checkpoints,
        "cumulative_SUCCESS_NEW": cum_sn,
        "entry_dtheta_deg": th0,
        "entry_e_pos_mm": ep0,
        "max_pos": max_pos,
        "max_steps": max_steps,
        # Action divergence vs expert requires paired expert tape — not fabricated;
        # mark unavailable for pure student rollouts.
        "first_significant_action_divergence_t": None,
        "action_divergence_note": "requires paired expert tape; not fabricated",
    }


def rollout_oracle(
    env,
    *,
    traj_id: str,
    blob: dict,
    family: str,
    arm: str,
    codec: M111Codec | None,
) -> dict[str, Any]:
    """Raw / encoded Oracle via production run_precision (own termination)."""
    if arm == "raw_oracle":
        pol = InterventionPolicy(name="A_raw", use_raw=True, use_m111=False, log_physics=True)
    elif arm == "encoded_rho_0.45":
        pol = InterventionPolicy(name=arm, use_m111=True, rho=RHO, log_physics=True)
    else:
        raise ValueError(arm)
    run = run_d_oracle(traj_id=traj_id, blob=blob, policy=pol, codec=codec, env=env, cfg=production_cfg())
    n = int(run.n_result_actions)
    sn = bool(run.success_new)
    # Horizon censoring analysis vs 800 / 5000 (Oracle stops on its own)
    censored_at_800 = (not sn) and n >= 800  # weak; better: would need force-stop
    # From length: if Oracle needed >800 steps to succeed, 800 would censor a success path
    would_be_censored_at_800 = sn and n > 800
    category = (
        "G_success"
        if sn
        else ("A_horizon_or_oracle_budget" if "budget" in str(run.status).lower() else "oracle_failure")
    )
    return {
        "traj_id": traj_id,
        "family": family,
        "arm": arm,
        "SUCCESS_NEW": int(sn),
        "SUCCESS_12S": int(bool(run.success_12s)),
        "terminal_reason": str(run.status),
        "termination_category": category,
        "terminal_step": n,
        "n_actions": n,
        "dtheta_deg": run.dtheta_deg,
        "e_pos_mm": run.e_pos_mm,
        "contact_loss_events": run.contact_loss_events,
        "would_be_horizon_censored_at_800_if_success_needs_gt_800": bool(would_be_censored_at_800),
        "exceeds_d12_horizon": n > 800,
        "exceeds_corrected_horizon": n > CORRECTED_HORIZON,
        "within_corrected_horizon": n <= CORRECTED_HORIZON,
        "phase_seq": list(run.phase_seq or []),
        "failures": list(run.failures or []),
    }
