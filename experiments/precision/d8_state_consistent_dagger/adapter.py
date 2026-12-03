"""A2 — Experimental Oracle adapters (no production behavior changes).

Production has no propose/commit API. Valid use is on-policy IC runs only.
Fresh mid-state run_precision is exposed as an INVALID diagnostic path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from data_generation.oracles.precision.state import PrecisionConfig
from data_generation.oracles.precision.state_machine import run_precision
from envs.simulation.capture import take_capture
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d2_d_only_imitation_setup.record_expert import (
    ExpertEpisode,
    record_d_expert,
)
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)


@dataclass(frozen=True)
class AdapterLimitations:
    supports_propose_commit: bool = False
    supports_offpolicy_fsm_update: bool = False
    supports_mid_primitive_controller_restore: bool = False
    valid_for_dagger_labels: bool = False
    reason: str = (
        "Production run_precision is a monolithic episode runner. FSM flags are "
        "stack locals. Controllers are not in take_capture. Executed≠proposed has "
        "no defined FSM update. Fresh run_precision mid-episode resets FSM."
    )


LIMITATIONS = AdapterLimitations()


def cfg_snapshot(cfg: PrecisionConfig) -> dict[str, Any]:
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
        "global_action_budget",
    )
    return {k: getattr(cfg, k, None) for k in keys}


class ProductionOracleRunner:
    """On-policy production Oracle from IC — used for A3 equivalence only."""

    def __init__(self, env, cfg: PrecisionConfig | None = None):
        self.env = env
        self.cfg = cfg or production_cfg()
        self.defaults = snapshot_default_dynamics(env.sim)
        self.limitations = LIMITATIONS

    def run_from_ic(
        self,
        blob: dict,
        *,
        traj_id: str,
        family: str = "?",
        donor_id: str = "?",
        split: str = "train",
    ) -> ExpertEpisode:
        return record_d_expert(
            env=self.env,
            traj_id=traj_id,
            blob=blob,
            family=family,
            donor_id=donor_id,
            split=split,
            cfg=self.cfg,
        )


class InvalidFreshOracleQuery:
    """INVALID diagnostic: fresh run_precision from a mid-episode physical capture.

    Resets Precision FSM locals (done_*=False, s1_state=None, …).
    MUST NOT supply DAgger training labels.
    """

    VALID_FOR_DAGGER = False

    def __init__(self, env, cfg: PrecisionConfig | None = None):
        self.env = env
        self.cfg = cfg or production_cfg()
        self.defaults = snapshot_default_dynamics(env.sim)
        self.limitations = LIMITATIONS

    def run_from_mid_capture(
        self,
        capture: dict,
        ref: dict,
        *,
        traj_id: str,
        family: str = "?",
    ) -> ExpertEpisode:
        blob = {"capture": capture, "ref": ref, "sample_id": f"{traj_id}__fresh_mid"}
        return record_d_expert(
            env=self.env,
            traj_id=f"{traj_id}__fresh_mid",
            blob=blob,
            family=family,
            donor_id="invalid_fresh_query",
            split="train",
            cfg=self.cfg,
        )


def replay_actions_from_ic(env, blob: dict, actions: list[np.ndarray], *, upto: int | None = None) -> list[dict]:
    """Replay a frozen action tape from IC; return captures after each step."""
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    env._prev = np.zeros(7, np.float32)
    caps = []
    n = len(actions) if upto is None else min(int(upto), len(actions))
    for i in range(n):
        a = np.asarray(actions[i], np.float32)
        step_legal(env.sim, a)
        env._prev = a.copy()
        caps.append({"t": i, "capture": take_capture(env)})
    return caps


def adapter_capability_report() -> dict[str, Any]:
    return {
        "limitations": {
            "supports_propose_commit": LIMITATIONS.supports_propose_commit,
            "supports_offpolicy_fsm_update": LIMITATIONS.supports_offpolicy_fsm_update,
            "supports_mid_primitive_controller_restore": LIMITATIONS.supports_mid_primitive_controller_restore,
            "valid_for_dagger_labels": LIMITATIONS.valid_for_dagger_labels,
            "reason": LIMITATIONS.reason,
        },
        "production_runner": {
            "class": "ProductionOracleRunner",
            "valid_use": "on-policy pure-Oracle equivalence from IC only",
            "valid_for_dagger_labels": False,
        },
        "invalid_fresh_query": {
            "class": "InvalidFreshOracleQuery",
            "valid_for_dagger_labels": False,
            "purpose": "empirical demonstration that mid-state re-entry resets FSM",
        },
        "missing_for_valid_dagger": [
            "propose(obs, fsm_state) → action without committing",
            "commit(executed_action) → FSM update consistent with actual execution",
            "snapshot/restore of done_*, s1_state, attempts, DualLoop/HoldModeGrip",
            "mid-primitive controller checkpointing",
        ],
        "part_a2_status": "NO_VALID_OFFPOLICY_ADAPTER",
        "cfg_snapshot_keys": list(cfg_snapshot(production_cfg()).keys()),
    }
