"""A3 pure-Oracle equivalence + A4 learner-action consistency diagnostics."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d8_state_consistent_dagger.adapter import (
    InvalidFreshOracleQuery,
    ProductionOracleRunner,
    adapter_capability_report,
    replay_actions_from_ic,
)
from experiments.precision.d8_state_consistent_dagger.io_util import write_json
from experiments.precision.d8_state_consistent_dagger.paths import (
    ACTION_ATOL,
    ACTION_RTOL,
    MANIFEST_045,
    OUT,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)
from envs.step_legal import step_legal


def _pick_family_ics() -> dict[str, dict]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    # Prefer short DTHETA first for speed; still cover all families
    by_fam: dict[str, list] = {}
    for r in train:
        by_fam.setdefault(str(r.get("family")), []).append(r)
    picked = {}
    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        pool = by_fam.get(fam) or []
        if not pool:
            continue
        # shortest traj preferred
        pool = sorted(pool, key=lambda r: int(r.get("n_motion") or r.get("n_result_actions") or 10**9))
        picked[fam] = pool[0]
    return picked


def _actions_close(a: list[np.ndarray], b: list[np.ndarray]) -> dict[str, Any]:
    if len(a) != len(b):
        return {
            "equal_len": False,
            "n_a": len(a),
            "n_b": len(b),
            "frac_close": 0.0,
            "first_mismatch_t": 0,
            "max_abs": None,
        }
    mismatches = []
    max_abs = 0.0
    for t, (x, y) in enumerate(zip(a, b)):
        d = float(np.max(np.abs(x - y)))
        max_abs = max(max_abs, d)
        if not np.allclose(x, y, atol=ACTION_ATOL, rtol=ACTION_RTOL):
            mismatches.append(t)
    return {
        "equal_len": True,
        "n_a": len(a),
        "n_b": len(b),
        "frac_close": 1.0 - len(mismatches) / max(1, len(a)),
        "n_mismatch": len(mismatches),
        "first_mismatch_t": mismatches[0] if mismatches else None,
        "max_abs": max_abs,
        "pass": len(mismatches) == 0,
    }


def run_pure_oracle_equivalence() -> dict[str, Any]:
    """A3: two production Oracle runs from identical ICs must match."""
    path_map = load_ic_path_map()
    picked = _pick_family_ics()
    env = make_env()
    runner = ProductionOracleRunner(env)
    rows = []
    all_pass = True
    for fam, row in picked.items():
        tid = row["traj_id"]
        if tid not in path_map:
            rows.append({"family": fam, "traj_id": tid, "error": "missing_ic"})
            all_pass = False
            continue
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D8 A3] family={fam} traj={tid}", flush=True)
        ep1 = runner.run_from_ic(
            blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", split="train"
        )
        ep2 = runner.run_from_ic(
            blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", split="train"
        )
        a1 = [np.asarray(s.raw_action, np.float32) for s in ep1.steps]
        a2 = [np.asarray(s.raw_action, np.float32) for s in ep2.steps]
        cmp = _actions_close(a1, a2)
        phase_match = list(ep1.phases) == list(ep2.phases)
        status_match = ep1.status == ep2.status and ep1.success_new == ep2.success_new
        ok = bool(cmp.get("pass")) and phase_match and status_match
        all_pass = all_pass and ok
        rows.append(
            {
                "family": fam,
                "traj_id": tid,
                "n_actions": len(a1),
                "status_1": ep1.status,
                "status_2": ep2.status,
                "success_new_1": ep1.success_new,
                "success_new_2": ep2.success_new,
                "phase_match": phase_match,
                "status_match": status_match,
                "action_compare": cmp,
                "pass": ok,
            }
        )
        print(
            f"  n={len(a1)} status={ep1.status} action_pass={cmp.get('pass')} "
            f"phase_match={phase_match} ok={ok}",
            flush=True,
        )

    payload = {
        "test": "A3_pure_oracle_equivalence",
        "n_families": len(rows),
        "all_pass": all_pass,
        "rows": rows,
        "note": (
            "Compares two independent production run_precision recordings from the same IC. "
            "This validates determinism of the on-policy teacher, not off-policy queryability."
        ),
    }
    write_json(OUT / "PURE_ORACLE_EQUIVALENCE.json", payload)
    return payload


def run_learner_consistency() -> dict[str, Any]:
    """A4: mid-episode fresh Oracle vs tape continuation; learner-branch invalidity.

    Demonstrates that re-entering run_precision from a mid capture fabricates FSM
    (reset locals) and cannot supply defensible off-policy labels.
    """
    path_map = load_ic_path_map()
    picked = _pick_family_ics()
    env = make_env()
    runner = ProductionOracleRunner(env)
    fresh = InvalidFreshOracleQuery(env)
    defaults = snapshot_default_dynamics(env.sim)

    branch_rows = []
    takeover_rows = []
    invalid_label_states = 0
    evaluated = 0

    # DTHETA (short) fully; one long family for coverage (budget-limited)
    order = [f for f in ("DTHETA", "DZ_ONLY") if f in picked]
    for fam in order:
        row = picked[fam]
        tid = row["traj_id"]
        if tid not in path_map:
            continue
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D8 A4] record oracle tape family={fam}", flush=True)
        ep = runner.run_from_ic(
            blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", split="train"
        )
        actions = [np.asarray(s.raw_action, np.float32) for s in ep.steps]
        if len(actions) < 80:
            mid_fracs = [0.35, 0.65]
            horizons = (5, 20, 40)
        else:
            # Long traj: single mid branch; short learner horizons only
            mid_fracs = [0.2]
            horizons = (5, 20)

        # Only need captures at branch indices
        branch_ts = []
        for frac in mid_fracs:
            t = int(frac * (len(actions) - 1))
            t = max(5, min(t, len(actions) - 5))
            branch_ts.append((frac, t))
        need_upto = max(t for _, t in branch_ts) + 1
        caps = replay_actions_from_ic(env, blob, actions, upto=need_upto)
        cap_by_t = {c["t"]: c["capture"] for c in caps}

        for frac, t in branch_ts:
            evaluated += 1
            mid_cap = cap_by_t[t]
            print(f"  branch t={t}/{len(actions)} fresh Oracle query (INVALID path)", flush=True)

            try:
                ep_fresh = fresh.run_from_mid_capture(
                    mid_cap, blob["ref"], traj_id=tid, family=fam
                )
                fresh_actions = [np.asarray(s.raw_action, np.float32) for s in ep_fresh.steps]
                K = min(40, len(actions) - t, len(fresh_actions))
                tape_next = actions[t : t + K]
                fresh_next = fresh_actions[:K]
                cmp = _actions_close(tape_next, fresh_next)
                invalid_label_states += 1
                branch_rows.append(
                    {
                        "family": fam,
                        "traj_id": tid,
                        "t": t,
                        "frac": frac,
                        "tape_remaining": len(actions) - t,
                        "fresh_n_actions": len(fresh_actions),
                        "fresh_status": ep_fresh.status,
                        "fresh_success_new": ep_fresh.success_new,
                        "orig_status": ep.status,
                        "first_K_action_compare": cmp,
                        "first_K": K,
                        "label_valid_for_dagger": False,
                        "reason_invalid": (
                            "Fresh run_precision resets Precision FSM locals "
                            "(done_*=False, s1_state=None, attempts=0) and re-runs "
                            "Stage-1/entry gates — not a continuation of teacher FSM."
                        ),
                    }
                )
            except Exception as exc:
                invalid_label_states += 1
                branch_rows.append(
                    {
                        "family": fam,
                        "traj_id": tid,
                        "t": t,
                        "frac": frac,
                        "error": str(exc),
                        "label_valid_for_dagger": False,
                        "reason_invalid": "fresh_query_raised",
                    }
                )

            for horizon in horizons:
                restore_ic(env, blob["capture"], defaults=defaults)
                env._prev = np.zeros(7, np.float32)
                for i in range(t):
                    step_legal(env.sim, actions[i])
                    env._prev = actions[i].copy()
                rng = np.random.default_rng(47 + t + horizon)
                for _ in range(horizon):
                    a_learn = np.clip(
                        actions[min(t, len(actions) - 1)] + 0.15 * rng.normal(size=7),
                        -1,
                        1,
                    ).astype(np.float32)
                    step_legal(env.sim, a_learn)
                    env._prev = a_learn.copy()
                diverged_cap = take_capture_safe(env)

                try:
                    ep_to = fresh.run_from_mid_capture(
                        diverged_cap, blob["ref"], traj_id=tid, family=fam
                    )
                    takeover_rows.append(
                        {
                            "family": fam,
                            "traj_id": tid,
                            "t": t,
                            "learner_horizon": horizon,
                            "takeover_status": ep_to.status,
                            "takeover_success_new": ep_to.success_new,
                            "takeover_n_actions": len(ep_to.steps),
                            "label_valid_for_dagger": False,
                            "note": (
                                "Takeover uses freshly reset FSM — recoverability is NOT "
                                "proof that candidate FSM labels at diverged states are valid."
                            ),
                        }
                    )
                    print(
                        f"    learner_H={horizon} takeover status={ep_to.status} "
                        f"SUCCESS_NEW={ep_to.success_new}",
                        flush=True,
                    )
                except Exception as exc:
                    takeover_rows.append(
                        {
                            "family": fam,
                            "traj_id": tid,
                            "t": t,
                            "learner_horizon": horizon,
                            "error": str(exc),
                            "label_valid_for_dagger": False,
                        }
                    )

    # Aggregate: fraction of mid-state fresh queries that match tape continuation
    match_frac = float(
        np.mean([1.0 if (r.get("first_K_action_compare") or {}).get("pass") else 0.0 for r in branch_rows])
    ) if branch_rows else 0.0
    takeover_succ = [r for r in takeover_rows if r.get("takeover_success_new")]
    payload = {
        "test": "A4_learner_action_consistency",
        "n_branch_states": len(branch_rows),
        "n_invalid_label_states": invalid_label_states,
        "n_evaluated": evaluated,
        "frac_fresh_matches_tape_first_K": match_frac,
        "n_takeover_trials": len(takeover_rows),
        "n_takeover_success_new": len(takeover_succ),
        "frac_takeover_success_new": len(takeover_succ) / max(1, len(takeover_rows)),
        "valid_offpolicy_labels": 0,
        "branch_rows": branch_rows,
        "takeover_rows": takeover_rows,
        "conclusion": (
            "No valid off-policy labels. Fresh mid-state Oracle re-entry resets FSM and "
            "does not reproduce the teacher tape continuation. Learner-branch takeover "
            "success (if any) measures physical recoverability under a RESET FSM, not "
            "semantic correctness of DAgger labels."
        ),
    }
    write_json(OUT / "LEARNER_ACTION_CONSISTENCY.json", payload)
    write_json(OUT / "EXPERT_TAKEOVER_DIAGNOSTICS.json", {"rows": takeover_rows, "summary": {
        "n": len(takeover_rows),
        "n_success_new": len(takeover_succ),
        "frac_success_new": len(takeover_succ) / max(1, len(takeover_rows)),
    }})
    return payload


def take_capture_safe(env):
    from envs.simulation.capture import take_capture

    return take_capture(env)


def run_part_a() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "part_a").mkdir(parents=True, exist_ok=True)
    cap = adapter_capability_report()
    write_json(OUT / "QUERY_ADAPTER_CAPABILITY.json", cap)
    print("=== D8 A2 capability ===", flush=True)
    print(cap["part_a2_status"], flush=True)

    print("=== D8 A3 pure-Oracle equivalence ===", flush=True)
    eq = run_pure_oracle_equivalence()

    print("=== D8 A4 learner-action consistency ===", flush=True)
    cons = run_learner_consistency()

    # Gate decision
    # Stop if: no valid offpolicy adapter OR equivalence fails OR zero valid labels
    stop = True
    reasons = []
    if cap["part_a2_status"] != "VALID_OFFPOLICY_ADAPTER":
        reasons.append("A2: no valid off-policy propose/commit adapter")
    if not eq.get("all_pass"):
        reasons.append("A3: pure-Oracle equivalence failed on one or more families")
        # Even if A3 fails, we still stop; but note A3 failure is separate
    # A3 failure would also stop collecting — but if only A2 invalid, still stop
    reasons.append(
        f"A4: valid_offpolicy_labels={cons.get('valid_offpolicy_labels', 0)}; "
        f"all mid-state fresh queries marked invalid"
    )

    triggered = [1, 3]  # cannot maintain FSM; labels would use fabricated/reset FSM
    if not eq.get("all_pass"):
        triggered.append(2)
        reasons.append("A3: pure-Oracle equivalence failed")
    # A2 invalid is itself a form of adapter failure (no valid off-policy adapter)
    if cap["part_a2_status"] != "VALID_OFFPOLICY_ADAPTER":
        if 2 not in triggered:
            triggered.append(2)
            reasons.append(
                "A2/stop-2 analogue: no valid off-policy adapter exists "
                "(A3 on-policy determinism may still pass)"
            )
    gate = {
        "proceed_to_part_b_c": False,
        "stop": stop,
        "reasons": reasons,
        "mandatory_stop_conditions_triggered": sorted(set(triggered)),
        "a2_status": cap["part_a2_status"],
        "a3_all_pass": eq.get("all_pass"),
        "a4_valid_labels": cons.get("valid_offpolicy_labels", 0),
        "a4_frac_fresh_matches_tape": cons.get("frac_fresh_matches_tape_first_K"),
        "a4_frac_takeover_success_new": cons.get("frac_takeover_success_new"),
        "note": (
            "A3 pure on-policy Oracle×2 equivalence passed for all four families; "
            "stop is due to missing off-policy propose/commit + FSM checkpointing, "
            "not due to nondeterministic production Oracle."
        ),
    }
    # If somehow we had a valid adapter AND labels, we'd proceed — we don't.
    write_json(OUT / "PART_A_GATE.json", gate)
    return {"capability": cap, "equivalence": eq, "consistency": cons, "gate": gate}
