"""Execute the production Precision Oracle on a D capture (no source edits)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from data_generation.oracles.precision.residuals import measure_errors
from data_generation.oracles.precision.state import PrecisionConfig
from data_generation.oracles.precision.state_machine import run_precision
from envs.simulation.capture import restore_capture
from experiments.precision.d0_m111_oracle_expressivity.m111_codec import M111Codec
from experiments.precision.d0_m111_oracle_expressivity.phase_instrumentation import (
    StepLog,
    instrumented_oracle,
    phase_sequence,
    transition_events,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)


def production_cfg() -> PrecisionConfig:
    """Explicit production defaults (v2.3 scheduler)."""
    return PrecisionConfig(
        evaluate_handoff=True,
        try_direct_handoff=True,
        use_explicit_fsm=True,
        use_support_transfer_dx=True,
        use_verified_lateral_fallback=False,
        allow_mid_precision_reconfigure=False,
        use_goal_driven_slip=True,
        force_precision=False,
        admit_success_key="SUCCESS_NEW",
    )


@dataclass
class OracleRun:
    traj_id: str
    mode: str
    status: str
    success_new: bool
    success_12s: bool
    n_actions: int
    n_result_actions: int
    phases: list[str]
    phase_seq: list[str]
    transitions: list[dict[str, Any]]
    errors_entry: dict | None
    errors_exit: dict | None
    failures: list[str]
    handoff_reason: str | None
    e_pos_mm: float | None
    dtheta_deg: float | None
    step_log: StepLog
    wall_s: float
    cfg_snapshot: dict[str, Any]


def _cfg_snapshot(cfg: PrecisionConfig) -> dict[str, Any]:
    keys = (
        "evaluate_handoff",
        "try_direct_handoff",
        "use_explicit_fsm",
        "use_support_transfer_dx",
        "use_verified_lateral_fallback",
        "allow_mid_precision_reconfigure",
        "use_goal_driven_slip",
        "force_precision",
        "admit_success_key",
        "max_correction_cycles",
        "global_action_budget",
        "max_dtheta_attempts",
        "ex_tol_mm",
        "ey_tol_mm",
        "ez_tol_mm",
        "theta_tol_deg",
        "working_pos_mm",
        "working_theta_deg",
        "lateral_axis_tol_mm",
        "dz_safe_ex_mm",
    )
    return {k: getattr(cfg, k) for k in keys}


def run_d_oracle(
    *,
    traj_id: str,
    blob: dict,
    mode: str,
    codec: M111Codec | None,
    env=None,
    cfg: PrecisionConfig | None = None,
) -> OracleRun:
    """mode ∈ {'raw','m111_encode'}."""
    import time

    cfg = cfg or production_cfg()
    owns_env = env is None
    if owns_env:
        env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    frozen = {"capture": blob["capture"], "ref": blob["ref"], "sample_id": traj_id}

    t0 = time.perf_counter()
    with instrumented_oracle(mode=mode, codec=codec, log=StepLog(mode=mode)) as slog:
        # Ensure restore again after entry instrumentation context starts
        restore_ic(env, blob["capture"], defaults=defaults)
        res = run_precision(env, frozen, "D", cfg)
    wall = time.perf_counter() - t0

    hand = res.handoff or {}
    err_exit = res.errors_exit
    if err_exit is None:
        try:
            restore_capture(env, res.capture or blob["capture"])
            err_exit = measure_errors(env.sim)
        except Exception:
            err_exit = None

    out = OracleRun(
        traj_id=traj_id,
        mode=mode,
        status=str(res.status),
        success_new=bool(hand.get("SUCCESS_NEW"))
        or str(res.status) in ("PRECISION_EXECUTED_SUCCESS", "PRECISION_SKIPPED_DIRECT_SUCCESS"),
        success_12s=bool(hand.get("SUCCESS_12S")),
        n_actions=int(len(slog.records)),
        n_result_actions=int(len(res.actions or [])),
        phases=list(res.phases or []),
        phase_seq=phase_sequence(slog),
        transitions=transition_events(slog),
        errors_entry=res.errors_entry,
        errors_exit=err_exit,
        failures=list(res.failures or []),
        handoff_reason=(hand.get("std_reason") or hand.get("reason")),
        e_pos_mm=None if not err_exit else float(err_exit.get("e_pos_mm") or np.nan),
        dtheta_deg=None if not err_exit else float(err_exit.get("dtheta_deg") or np.nan),
        step_log=slog,
        wall_s=float(wall),
        cfg_snapshot=_cfg_snapshot(cfg),
    )
    restore_default_dynamics(env.sim, defaults)
    return out
