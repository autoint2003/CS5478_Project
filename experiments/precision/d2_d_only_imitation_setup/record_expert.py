"""Record complete production-Oracle D trajectories with policy-visible observations.

Executes RAW Oracle actions (not M111-decoded). FSM/phase labels are diagnostic
only and are stored alongside, never as policy inputs.
"""

from __future__ import annotations

import hashlib
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.residuals import measure_errors
from data_generation.oracles.precision.state import PrecisionConfig
from data_generation.oracles.precision.state_machine import run_precision
from envs.observations.airborne_obs import OBS_DIM_AIR, OBS_VERSION, observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.simulation.capture import restore_capture
from experiments.precision.d0_m111_oracle_expressivity.phase_instrumentation import (
    _coarsen,
    current_phase,
)
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d2_d_only_imitation_setup.paths import DT
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)


@dataclass
class ExpertStep:
    t: int
    obs: np.ndarray
    prev_action: np.ndarray
    raw_action: np.ndarray
    phase: str
    phase_coarse: str
    physics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExpertEpisode:
    traj_id: str
    family: str
    donor_id: str
    split: str
    status: str
    success_new: bool
    success_12s: bool
    failures: list[str]
    handoff_reason: str | None
    e_pos_mm: float | None
    dtheta_deg: float | None
    phases: list[str]
    phase_seq: list[str]
    transitions: list[dict[str, Any]]
    steps: list[ExpertStep]
    n_result_actions: int
    cfg_snapshot: dict[str, Any]
    terminal_obs: np.ndarray | None = None
    terminal_prev_action: np.ndarray | None = None
    obs_version: str = OBS_VERSION
    obs_dim: int = OBS_DIM_AIR


def _patch_step_legal(hook: Callable) -> Callable:
    import envs.step_legal as sl

    original = sl.step_legal
    sl.step_legal = hook  # type: ignore[assignment]
    for _name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            if getattr(mod, "step_legal", None) is original:
                setattr(mod, "step_legal", hook)
        except Exception:
            continue
    return original


def _restore_step_legal(original: Callable) -> None:
    import envs.step_legal as sl

    current = sl.step_legal
    sl.step_legal = original  # type: ignore[assignment]
    for _name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            if getattr(mod, "step_legal", None) is current:
                setattr(mod, "step_legal", original)
        except Exception:
            continue


def _phys(sim) -> dict[str, Any]:
    s = sample_state(sim)
    return {
        "e_signed_mm": [float(x) for x in s["e_signed_mm"]],
        "e_pos_mm": float(s["e_pos_mm"]),
        "dtheta_deg": float(s["e_theta_deg"]),
        "bilateral": bool(s["bilateral"]),
        "fn_L": float(s["fn_L"]),
        "fn_R": float(s["fn_R"]),
        "fn_tot": float(s["fn_tot"]),
        "v_rel_norm": float(s["v_rel_norm"]),
        "w_rel_norm": float(s["w_rel_norm"]),
    }


@contextmanager
def _recording_oracle(env, steps: list[ExpertStep]):
    import envs.step_legal as sl

    real = sl.step_legal
    hist = ObservableObsState(DT)
    env._hist = hist
    env._prev = np.zeros(7, np.float32)
    t = {"i": 0}

    def hooked(sim, action):
        a = np.asarray(action, np.float32).reshape(7).copy()
        obs = np.asarray(
            observe_airborne(sim.model, sim.data, sim.ids, sim.fsm, hist),
            np.float32,
        )
        if obs.shape != (OBS_DIM_AIR,):
            raise RuntimeError(f"obs dim {obs.shape}")
        prev = np.asarray(env._prev, np.float32).copy()
        phase = current_phase()
        coarse = _coarsen(phase)
        out = real(sim, a)
        env._prev = a.copy()
        try:
            phys = _phys(sim)
        except Exception as exc:  # pragma: no cover
            phys = {"error": str(exc)}
        steps.append(
            ExpertStep(
                t=t["i"],
                obs=obs,
                prev_action=prev,
                raw_action=a,
                phase=phase,
                phase_coarse=coarse,
                physics=phys,
            )
        )
        t["i"] += 1
        return out

    _patch_step_legal(hooked)
    try:
        yield
    finally:
        _restore_step_legal(real)


def record_d_expert(
    *,
    env,
    traj_id: str,
    blob: dict,
    family: str,
    donor_id: str,
    split: str,
    cfg: PrecisionConfig | None = None,
) -> ExpertEpisode:
    cfg = cfg or production_cfg()
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    frozen = {"capture": blob["capture"], "ref": blob["ref"], "sample_id": traj_id}
    steps: list[ExpertStep] = []

    with _recording_oracle(env, steps):
        restore_ic(env, blob["capture"], defaults=defaults)
        res = run_precision(env, frozen, "D", cfg)

    # Post-terminal airborne observation for HANDOFF supervised row.
    hist = getattr(env, "_hist", ObservableObsState(DT))
    terminal_obs = np.asarray(
        observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
        np.float32,
    )
    terminal_prev = np.asarray(getattr(env, "_prev", np.zeros(7, np.float32)), np.float32).copy()

    hand = res.handoff or {}
    err_exit = res.errors_exit
    if err_exit is None:
        try:
            restore_capture(env, res.capture or blob["capture"])
            err_exit = measure_errors(env.sim)
        except Exception:
            err_exit = None

    phase_seq: list[str] = []
    transitions: list[dict[str, Any]] = []
    prev = None
    for s in steps:
        if not phase_seq or phase_seq[-1] != s.phase_coarse:
            if prev is not None:
                transitions.append({"t": s.t, "from": prev, "to": s.phase_coarse})
            phase_seq.append(s.phase_coarse)
            prev = s.phase_coarse

    cfg_keys = (
        "evaluate_handoff",
        "try_direct_handoff",
        "use_explicit_fsm",
        "use_support_transfer_dx",
        "use_verified_lateral_fallback",
        "allow_mid_precision_reconfigure",
        "use_goal_driven_slip",
        "force_precision",
        "admit_success_key",
        "global_action_budget",
        "working_pos_mm",
        "working_theta_deg",
    )
    ep = ExpertEpisode(
        traj_id=traj_id,
        family=family,
        donor_id=donor_id,
        split=split,
        status=str(res.status),
        success_new=(
            bool(hand.get("SUCCESS_NEW"))
            or str(res.status)
            in ("PRECISION_EXECUTED_SUCCESS", "PRECISION_SKIPPED_DIRECT_SUCCESS")
        ),
        success_12s=bool(hand.get("SUCCESS_12S")),
        failures=list(res.failures or []),
        handoff_reason=(hand.get("std_reason") or hand.get("reason")),
        e_pos_mm=None if not err_exit else float(err_exit.get("e_pos_mm") or np.nan),
        dtheta_deg=None if not err_exit else float(err_exit.get("dtheta_deg") or np.nan),
        phases=list(res.phases or []),
        phase_seq=phase_seq,
        transitions=transitions,
        steps=steps,
        n_result_actions=int(len(res.actions or [])),
        cfg_snapshot={k: getattr(cfg, k) for k in cfg_keys},
        terminal_obs=terminal_obs,
        terminal_prev_action=terminal_prev,
    )
    restore_default_dynamics(env.sim, defaults)
    return ep


def episode_to_arrays(ep: ExpertEpisode) -> dict[str, np.ndarray]:
    """Core tensors + diagnostic side channels (not policy inputs)."""
    n = len(ep.steps)
    if n == 0:
        raise RuntimeError(f"{ep.traj_id}: empty episode")
    obs = np.stack([s.obs for s in ep.steps], axis=0).astype(np.float32)
    prev = np.stack([s.prev_action for s in ep.steps], axis=0).astype(np.float32)
    raw = np.stack([s.raw_action for s in ep.steps], axis=0).astype(np.float32)
    phases = np.asarray([s.phase_coarse for s in ep.steps], dtype=object)
    # Append terminal HANDOFF placeholder row (obs after last action; prev=last action)
    # Actual HANDOFF token is filled during encoding.
    return {
        "observations": obs,
        "prev_actions": prev,
        "raw_actions": raw,
        "phases_coarse": phases,
    }


def traj_stem_hash(traj_id: str) -> str:
    return hashlib.sha1(traj_id.encode("utf-8")).hexdigest()[:16]
