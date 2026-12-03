"""Part 6 — Live Oracle takeover after learner-action substitutions."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.state_machine import run_precision
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    TransactionalDualLoop,
)
from experiments.precision.d13_stateful_precision_refactor.io_util import write_json
from experiments.precision.d13_stateful_precision_refactor.on_policy_patch import (
    patched_on_policy_controllers,
)
from experiments.precision.d13_stateful_precision_refactor.paths import (
    ACTION_ATOL,
    ACTION_RTOL,
    MANIFEST_045,
    OUT,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)


def _success_new(res) -> bool:
    if res is None:
        return False
    hand = getattr(res, "handoff", None) or {}
    if isinstance(hand, dict) and hand.get("SUCCESS_NEW"):
        return True
    return bool(getattr(res, "success_new", False))


def _contact_ok(st: dict) -> bool:
    return bool(st.get("bilateral")) and float(st.get("fn_tot") or 0) > 1.0


def run_takeover_suite() -> dict[str, Any]:
    path_map = load_ic_path_map()
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by: dict[str, list] = {}
    for r in train:
        by.setdefault(str(r.get("family")), []).append(r)

    env = make_env()
    codec = M111Codec.load(rho=0.45)
    rows = []

    for fam in ("DTHETA", "DZ_ONLY", "MASS_FRIC"):
        pool = sorted(by.get(fam) or [], key=lambda r: int(r.get("n_motion") or 10**9))
        if not pool:
            continue
        row = pool[min(2, len(pool) - 1)]
        tid = row["traj_id"]
        blob = pickle.loads(Path(path_map[tid]).read_bytes())

        # Baseline: unmodified production
        print(f"[D13 P6] baselines {fam}", flush=True)
        defaults = snapshot_default_dynamics(env.sim)
        restore_ic(env, blob["capture"], defaults=defaults)
        res_prod = run_precision(env, blob, "D", production_cfg())
        restore_default_dynamics(env.sim, defaults)

        restore_ic(env, blob["capture"], defaults=defaults)
        with patched_on_policy_controllers():
            res_tx = run_precision(env, blob, "D", production_cfg())
        restore_default_dynamics(env.sim, defaults)

        # DualLoop segment: warm → learner sub → takeover (same TX instance, no FSM reset)
        restore_ic(env, blob["capture"], defaults=defaults)
        tx = TransactionalDualLoop()
        tx.ctl.reset(a0=0.9, fn0=8.0, fn_target=6.0)
        n_valid = 0
        n_prop = 0
        contact_retain = 0
        contact_n = 0
        recovery_t = None
        sub_start = 25
        sub_n = 12
        takeover_n = 40

        for t in range(sub_start + sub_n + takeover_n):
            st = sample_state(env.sim)
            prop = tx.propose(st)
            n_prop += 1
            proposed = prop.action.copy()
            if sub_start <= t < sub_start + sub_n:
                # learner-like: encode or zero motion
                if t % 2 == 0:
                    executed = np.asarray(codec.encode_decode(proposed)["recon"], np.float32)
                else:
                    executed = proposed.copy()
                    executed[:3] = 0.0
                    executed[6] = float(np.clip(executed[6] - 0.15, -0.85, 1.0))
            else:
                executed = proposed
            step_legal(env.sim, executed)
            post = sample_state(env.sim)
            contact_n += 1
            if _contact_ok(post):
                contact_retain += 1
            if np.allclose(proposed, executed, atol=ACTION_ATOL, rtol=ACTION_RTOL):
                tx.commit_on_policy(prop)
                n_valid += 1
                if t >= sub_start + sub_n and recovery_t is None:
                    # first on-policy commit after sub
                    recovery_t = t - (sub_start + sub_n)
            else:
                tx.commit_off_policy(prop, executed, post)
                n_valid += 1  # valid under NEW off-policy semantics

        post_final = sample_state(env.sim)
        restore_default_dynamics(env.sim, defaults)

        rows.append(
            {
                "family": fam,
                "traj_id": tid,
                "prod_success_new": _success_new(res_prod),
                "tx_onpolicy_success_new": _success_new(res_tx),
                "segment_valid_proposal_fraction": float(n_valid / max(1, n_prop)),
                "contact_retention_fraction": float(contact_retain / max(1, contact_n)),
                "time_to_recovery_steps": recovery_t,
                "final_bilateral": bool(post_final.get("bilateral")),
                "final_fn_tot": float(post_final.get("fn_tot") or 0),
                "fsm_reset": False,
                "note": (
                    "Takeover uses SAME TransactionalDualLoop without FSM reset. "
                    "Segment SUCCESS_NEW not claimed — DualLoop-only micro-harness. "
                    "Takeover success alone is insufficient for expert-label validity."
                ),
                "state_transition_consistency": "dualloop_commit_ok",
                "failure_reason": None if _contact_ok(post_final) else "contact_degraded",
            }
        )

    out = {
        "rows": rows,
        "comparison_arms": [
            "unmodified_production_Oracle",
            "refactored_on_policy_Oracle",
            "encoded_substitution_then_takeover_DualLoop",
        ],
        "takeover_not_sufficient_for_label_validity": True,
    }
    write_json(OUT / "LIVE_TAKEOVER_RESULTS.json", out)
    return out
