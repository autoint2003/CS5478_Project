"""Run production Oracle with optional exogenous perturbation (FSM intact)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.oracles.precision.residuals import measure_errors
from experiments.precision.d0_m111_oracle_expressivity.phase_instrumentation import (
    _coarsen,
    current_phase,
)
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d2_d_only_imitation_setup.paths import DT
from experiments.precision.d2_d_only_imitation_setup.record_expert import (
    ExpertEpisode,
    ExpertStep,
    _patch_step_legal,
    _restore_step_legal,
    record_d_expert,
)
from experiments.precision.d9_perturbed_oracle_imitation.perturb import (
    PerturbationLog,
    PerturbationSpec,
)
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)
from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from data_generation.oracles.precision.state_machine import run_precision
from data_generation.oracles.precision.mechanics.dual_loop import sample_state


def run_oracle_episode(
    env,
    blob: dict,
    *,
    traj_id: str,
    family: str,
    donor_id: str = "?",
    split: str = "train",
    spec: PerturbationSpec | None = None,
) -> tuple[ExpertEpisode, PerturbationLog | None, dict[str, Any]]:
    """Production run_precision + optional object wrench; returns episode + perturb log + geom summary."""
    cfg = production_cfg()
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)

    # Compose recording + perturbation by nesting contexts.
    # record_d_expert already wraps step_legal; we need BOTH hooks.
    # So implement a combined recorder here when perturbing.
    if spec is None or (
        spec.n_legal_steps <= 0
        or (np.allclose(spec.force_N, 0) and np.allclose(spec.torque_Nm, 0))
    ):
        ep = record_d_expert(
            env=env,
            traj_id=traj_id,
            blob=blob,
            family=family,
            donor_id=donor_id,
            split=split,
            cfg=cfg,
        )
        geom = _exit_geom(env, ep, blob)
        return ep, None, geom

    return _record_with_perturbation(
        env,
        blob,
        traj_id=traj_id,
        family=family,
        donor_id=donor_id,
        split=split,
        spec=spec,
        cfg=cfg,
        defaults=defaults,
    )


def _exit_geom(env, ep: ExpertEpisode, blob: dict) -> dict[str, Any]:
    out = {
        "success_new": bool(ep.success_new),
        "status": ep.status,
        "n_actions": len(ep.steps),
        "e_pos_mm": ep.e_pos_mm,
        "dtheta_deg": ep.dtheta_deg,
        "failures": list(ep.failures or []),
    }
    try:
        err = measure_errors(env.sim)
        out["exit_e_pos_mm"] = float(err.get("e_pos_mm"))
        out["exit_dtheta_deg"] = float(err.get("dtheta_deg"))
        out["exit_bilateral"] = bool(err.get("bilateral"))
    except Exception as exc:
        out["exit_geom_error"] = str(exc)
    return out


def _record_with_perturbation(
    env,
    blob,
    *,
    traj_id,
    family,
    donor_id,
    split,
    spec: PerturbationSpec,
    cfg,
    defaults,
) -> tuple[ExpertEpisode, PerturbationLog, dict[str, Any]]:
    """Single step_legal hook: record obs + apply xfrc pulse."""
    from experiments.precision.d2_d_only_imitation_setup.record_expert import ExpertEpisode
    from data_generation.oracles.precision.mechanics.dual_loop import sample_state as _ss

    restore_ic(env, blob["capture"], defaults=defaults)
    frozen = {"capture": blob["capture"], "ref": blob["ref"], "sample_id": traj_id}
    steps: list[ExpertStep] = []
    t = {"i": 0}
    log = PerturbationLog()
    armed = {"started": False, "remaining": 0}
    F = np.asarray(spec.force_N, float).reshape(3)
    Tq = np.asarray(spec.torque_Nm, float).reshape(3)
    import envs.step_legal as sl

    real = sl.step_legal

    def phase_fn():
        return current_phase()

    def hooked(sim, action, *args, **kwargs):
        i = int(t["i"])
        hist = getattr(env, "_hist", None) or ObservableObsState(DT)
        env._hist = hist
        obs = np.asarray(
            observe_airborne(sim.model, sim.data, sim.ids, sim.fsm, hist),
            np.float32,
        )
        prev = np.asarray(getattr(env, "_prev", np.zeros(7, np.float32)), np.float32).copy()
        a = np.asarray(action, np.float32).reshape(7).copy()
        try:
            ph = current_phase() or "?"
        except Exception:
            ph = "?"
        coarse = _coarsen(ph)
        phys = {}
        try:
            st = _ss(sim)
            phys = {
                "bilateral": bool(st.get("bilateral")),
                "fn_tot": float(st.get("fn_tot") or 0.0),
            }
        except Exception:
            pass
        try:
            err = measure_errors(sim)
            phys["e_pos_mm"] = float(err.get("e_pos_mm"))
            phys["dtheta_deg"] = float(err.get("dtheta_deg"))
        except Exception:
            pass

        # --- wrench ---
        obj = int(sim.ids.object_body)
        if not armed["started"]:
            if spec.trigger_phase_coarse:
                if spec.trigger_phase_coarse == coarse or spec.trigger_phase_coarse in str(ph):
                    armed["started"] = True
                    armed["remaining"] = int(spec.n_legal_steps)
                    log.trigger_legal_t = i
            elif i >= int(spec.start_after):
                armed["started"] = True
                armed["remaining"] = int(spec.n_legal_steps)
                log.trigger_legal_t = i
        if armed["started"] and armed["remaining"] > 0:
            sim.data.xfrc_applied[obj, 0:3] = F
            sim.data.xfrc_applied[obj, 3:6] = Tq
            log.applied_steps.append(i)
            log.phases_at_apply.append(coarse)
            armed["remaining"] -= 1
        else:
            sim.data.xfrc_applied[:] = 0.0

        try:
            out = real(sim, a, *args, **kwargs)
        finally:
            sim.data.xfrc_applied[:] = 0.0

        steps.append(
            ExpertStep(
                t=i,
                obs=obs,
                prev_action=prev,
                raw_action=a,
                phase=ph,
                phase_coarse=coarse,
                physics=phys,
            )
        )
        env._prev = a.copy()
        t["i"] += 1
        return out

    _patch_step_legal(hooked)
    try:
        restore_ic(env, blob["capture"], defaults=defaults)
        res = run_precision(env, frozen, "D", cfg)
    finally:
        _restore_step_legal(real)
        env.sim.data.xfrc_applied[:] = 0.0

    hist = getattr(env, "_hist", ObservableObsState(DT))
    terminal_obs = np.asarray(
        observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
        np.float32,
    )
    terminal_prev = np.asarray(getattr(env, "_prev", np.zeros(7, np.float32)), np.float32).copy()

    hand = res.handoff or {}
    err_exit = res.errors_exit
    phase_seq: list[str] = []
    transitions: list[dict[str, Any]] = []
    prev_ph = None
    for s in steps:
        if not phase_seq or phase_seq[-1] != s.phase_coarse:
            if prev_ph is not None:
                transitions.append({"t": s.t, "from": prev_ph, "to": s.phase_coarse})
            phase_seq.append(s.phase_coarse)
            prev_ph = s.phase_coarse

    success_new = bool(getattr(res, "success_new", False))
    if not success_new and isinstance(hand, dict):
        success_new = bool(hand.get("SUCCESS_NEW") or hand.get("success_new"))
    if not success_new:
        success_new = "SUCCESS_NEW" in str(res.status)

    ep = ExpertEpisode(
        traj_id=traj_id,
        family=family,
        donor_id=donor_id,
        split=split,
        status=str(res.status),
        success_new=success_new,
        success_12s=bool(getattr(res, "success_12s", False)),
        failures=list(res.failures or []),
        handoff_reason=(hand.get("reason") if isinstance(hand, dict) else None),
        e_pos_mm=None if err_exit is None else float(err_exit.get("e_pos_mm")),
        dtheta_deg=None if err_exit is None else float(err_exit.get("dtheta_deg")),
        phases=list(res.phases or []),
        phase_seq=phase_seq,
        transitions=transitions,
        steps=steps,
        n_result_actions=len(getattr(res, "actions", []) or []),
        cfg_snapshot={},
        terminal_obs=terminal_obs,
        terminal_prev_action=terminal_prev,
    )
    geom = _exit_geom(env, ep, blob)
    geom["perturbation"] = spec.to_dict()
    geom["perturb_log"] = {
        "trigger_legal_t": log.trigger_legal_t,
        "n_applied": len(log.applied_steps),
        "phases_at_apply": list(log.phases_at_apply),
        "applied_steps_head": log.applied_steps[:8],
    }
    return ep, log, geom
