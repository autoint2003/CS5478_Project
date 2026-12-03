"""Part 7 — Expert-query readiness pilot (no DAgger dataset)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.step_legal import step_legal
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d5_d_only_handoff_ablation.ablation import policy_logits
from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    TransactionalDualLoop,
)
from experiments.precision.d13_stateful_precision_refactor.io_util import write_json
from experiments.precision.d13_stateful_precision_refactor.paths import MANIFEST_045, OUT, ROOT
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action, load_m111

RHO = 0.45
CKPT = (
    ROOT
    / "results/experiments/d3_d_only_m111_sft/checkpoints/seed_21/B_rho0.45/checkpoint_best.pt"
)
MAX_STEPS = 80


def run_query_pilot() -> dict[str, Any]:
    if not CKPT.is_file():
        out = {"status": "SKIP", "reason": f"missing ckpt {CKPT}"}
        write_json(OUT / "EXPERT_QUERY_READINESS_PILOT.json", out)
        return out

    device = torch.device("cpu")
    model, book, _ = load_m111(CKPT, device)
    model.eval()

    path_map = load_ic_path_map()
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by: dict[str, list] = {}
    for r in train:
        by.setdefault(str(r.get("family")), []).append(r)

    env = make_env()
    rows = []
    n_valid = 0
    n_invalid = 0
    n_ambiguous = 0
    disagreements = []
    reasons = {"ok_dualloop_query": 0, "ambiguous_fsm_label": 0, "contact_lost_reject": 0}

    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        pool = sorted(by.get(fam) or [], key=lambda r: int(r.get("n_motion") or 10**9))
        if not pool:
            continue
        row = pool[min(3, len(pool) - 1)]
        tid = row["traj_id"]
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        defaults = snapshot_default_dynamics(env.sim)
        restore_ic(env, blob["capture"], defaults=defaults)

        hist = ObservableObsState(0.02)
        env._hist = hist
        env._prev = np.zeros(7, np.float32)
        tx = TransactionalDualLoop()
        tx.ctl.reset(a0=0.9, fn0=8.0, fn_target=6.0)
        obs_seq: list[np.ndarray] = []
        prev_seq: list[np.ndarray] = []
        learner_devs = 0
        query_ok = 0
        query_rej = 0
        rep_errs = []

        for t in range(MAX_STEPS):
            obs = np.asarray(
                observe_airborne(
                    env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist
                ),
                np.float32,
            )
            obs_seq.append(obs)
            prev_seq.append(env._prev.copy())
            tok, resid, _, _ = policy_logits(
                model, obs_seq, prev_seq, device, suppress_handoff=True
            )
            if tok < 0 or tok >= MOTION_K:
                query_rej += 1
                n_invalid += 1
                break
            student_a = decode_m111_action(book, tok, resid, rho=RHO)

            st = sample_state(env.sim)
            if not st.get("bilateral") or float(st.get("fn_tot") or 0) < 0.5:
                query_rej += 1
                n_invalid += 1
                reasons["contact_lost_reject"] += 1
                break

            prop = tx.propose(st)
            expert_a = prop.action.copy()
            err = float(np.linalg.norm(np.asarray(student_a) - np.asarray(expert_a)))
            rep_errs.append(err)
            if err > 0.15:
                learner_devs += 1

            n_valid += 1
            query_ok += 1
            reasons["ok_dualloop_query"] += 1
            n_ambiguous += 1
            reasons["ambiguous_fsm_label"] += 1

            disagreements.append(
                {
                    "family": fam,
                    "t": t,
                    "action_l2": err,
                    "student_tok": int(tok),
                    "expert_grip": float(expert_a[6]),
                    "student_grip": float(student_a[6]),
                }
            )

            step_legal(env.sim, student_a)
            post = sample_state(env.sim)
            tx.commit_off_policy(prop, student_a, post)
            env._prev = np.asarray(student_a, np.float32).copy()

        restore_default_dynamics(env.sim, defaults)
        rows.append(
            {
                "family": fam,
                "traj_id": tid,
                "n_steps": len(rep_errs),
                "n_learner_deviation_states": learner_devs,
                "query_ok": query_ok,
                "query_rejected": query_rej,
                "mean_rep_error": float(np.mean(rep_errs)) if rep_errs else None,
                "max_rep_error": float(np.max(rep_errs)) if rep_errs else None,
                "fsm_consistency": "AMBIGUOUS — DualLoop queries only; no done_* labels",
                "hidden_fsm_in_student_inputs": False,
            }
        )
        print(
            f"[D13 P7] {fam} mean_rep={rows[-1]['mean_rep_error']} devs={learner_devs}",
            flush=True,
        )

    total_q = max(1, n_valid + n_invalid)
    takeover_ok = 0
    takeover_n = 0
    pool = sorted(by.get("DZ_ONLY") or [], key=lambda r: int(r.get("n_motion") or 10**9))
    if pool:
        row = pool[0]
        blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
        defaults = snapshot_default_dynamics(env.sim)
        restore_ic(env, blob["capture"], defaults=defaults)
        hist = ObservableObsState(0.02)
        env._hist = hist
        env._prev = np.zeros(7, np.float32)
        tx = TransactionalDualLoop()
        tx.ctl.reset(a0=0.9, fn0=8.0, fn_target=6.0)
        obs_seq = []
        prev_seq = []
        for t in range(30):
            obs = np.asarray(
                observe_airborne(
                    env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist
                ),
                np.float32,
            )
            obs_seq.append(obs)
            prev_seq.append(env._prev.copy())
            tok, resid, _, _ = policy_logits(
                model, obs_seq, prev_seq, device, suppress_handoff=True
            )
            student_a = decode_m111_action(book, tok, resid, rho=RHO)
            st = sample_state(env.sim)
            prop = tx.propose(st)
            step_legal(env.sim, student_a)
            tx.commit_off_policy(prop, student_a, sample_state(env.sim))
            env._prev = np.asarray(student_a, np.float32).copy()
        for _ in range(20):
            st = sample_state(env.sim)
            prop = tx.propose(st)
            step_legal(env.sim, prop.action)
            tx.commit_on_policy(prop)
            takeover_n += 1
            if sample_state(env.sim).get("bilateral"):
                takeover_ok += 1
        restore_default_dynamics(env.sim, defaults)

    out = {
        "status": "COMPLETE",
        "ckpt": str(CKPT).replace("\\", "/"),
        "rho": RHO,
        "no_dagger_dataset": True,
        "rows": rows,
        "valid_query_fraction": float(n_valid / total_q),
        "invalid_query_fraction": float(n_invalid / total_q),
        "ambiguous_fsm_query_fraction": float(n_ambiguous / total_q),
        "rejection_reasons": reasons,
        "disagreement_samples": disagreements[:: max(1, len(disagreements) // 12)][:12],
        "mean_oracle_student_l2": float(np.mean([d["action_l2"] for d in disagreements]))
        if disagreements
        else None,
        "coverage_learner_deviation_states": int(
            sum(r["n_learner_deviation_states"] for r in rows)
        ),
        "coverage_executed_action_histories": True,
        "fsm_consistency": "PARTIAL — DualLoop OK; done_*/s1 AMBIGUOUS",
        "m111_rho045_representation_error_mean": float(
            np.mean([d["action_l2"] for d in disagreements])
        )
        if disagreements
        else None,
        "oracle_takeover_recoverability": {
            "contact_steps": takeover_ok,
            "takeover_steps": takeover_n,
            "frac_bilateral": float(takeover_ok / max(1, takeover_n)),
        },
        "ready_for_dagger_labels": False,
        "reason": (
            "DualLoop expert queries are defined; full Precision FSM labels on "
            "learner states remain AMBIGUOUS (Outcome B)."
        ),
    }
    write_json(OUT / "EXPERT_QUERY_READINESS_PILOT.json", out)
    return out
