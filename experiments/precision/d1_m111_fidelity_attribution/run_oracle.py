"""Execute production Precision Oracle under a D1 intervention policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from data_generation.oracles.precision.residuals import measure_errors
from data_generation.oracles.precision.state import PrecisionConfig
from data_generation.oracles.precision.state_machine import run_precision
from envs.simulation.capture import restore_capture
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d1_m111_fidelity_attribution.instrumentation import (
    StepLog,
    instrumented_oracle,
    phase_sequence,
    transition_events,
)
from experiments.precision.d1_m111_fidelity_attribution.policies import InterventionPolicy
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)


def production_cfg() -> PrecisionConfig:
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
    policy_name: str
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
    contact_loss_events: int
    policy: dict[str, Any]


def run_d_oracle(
    *,
    traj_id: str,
    blob: dict,
    policy: InterventionPolicy,
    codec: M111Codec | None,
    env=None,
    cfg: PrecisionConfig | None = None,
) -> OracleRun:
    import time

    cfg = cfg or production_cfg()
    owns_env = env is None
    if owns_env:
        env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    frozen = {"capture": blob["capture"], "ref": blob["ref"], "sample_id": traj_id}

    # Diagnostic rho override: clone codec without touching on-disk codebook.
    use_codec = codec
    if codec is not None and policy.rho is not None and abs(float(policy.rho) - codec.rho_label) > 1e-12:
        use_codec = codec.with_rho(float(policy.rho))

    t0 = time.perf_counter()
    with instrumented_oracle(policy=policy, codec=use_codec, log=StepLog(policy_name=policy.name)) as slog:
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

    contact_loss = 0
    prev_bilat = True
    for r in slog.records:
        bil = bool((r.physics or {}).get("bilateral", True))
        if prev_bilat and not bil:
            contact_loss += 1
        prev_bilat = bil

    out = OracleRun(
        traj_id=traj_id,
        policy_name=policy.name,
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
        contact_loss_events=int(contact_loss),
        policy=policy.describe(),
    )
    restore_default_dynamics(env.sim, defaults)
    return out
