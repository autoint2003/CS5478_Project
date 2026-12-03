"""Write D13_REPORT.md."""

from __future__ import annotations

from typing import Any

from experiments.precision.d13_stateful_precision_refactor.paths import OUT, RECOMMENDED_CL_HORIZON


def write_d13_report(
    *,
    horizon: dict,
    dep: dict,
    eq: dict,
    sub: dict,
    takeover: dict,
    pilot: dict,
    go: dict,
) -> None:
    lines = [
        "# D13 — Stateful Precision Oracle Refactor",
        "# and Off-Policy Semantics Validation",
        "",
        f"**GO/NO-GO outcome: {go.get('outcome')}** — {go.get('rationale')}",
        "",
        "No Transformer training. No DAgger collection.",
        "",
        "## Part 0 — Evaluation Horizon Audit",
        "",
        f"- D12 CL budget: `{horizon.get('d12_max_steps')}` steps",
        f"- Train Oracle median length: `{horizon.get('d2_train_length', {}).get('median')}`",
        f"- Frac train longer than 800: `{horizon.get('d2_train_length', {}).get('frac_longer_than_800')}`",
        f"- Confound: {horizon.get('confound')}",
        f"- Recommended future full-episode horizon: **{RECOMMENDED_CL_HORIZON}**",
        "- D12 artifacts are preserved and not reinterpreted.",
        "",
        "See `EVALUATION_HORIZON_AUDIT.json` / `.md`.",
        "",
        "## Part 1–2 — PrecisionState + Propose/Commit",
        "",
        "- `precision_state.py` — explicit FSM + DualLoop memory, clone/serialize",
        "- `dual_loop_tx.py` — propose (no committed mutation) / commit_on_policy / commit_off_policy",
        "- `hold_mode_tx.py` — same transactional split for HoldModeGrip",
        "- `on_policy_patch.py` — production DualLoop/HoldMode `.step` → propose+commit_on_policy",
        "- `stateful_api.py` — public API surface",
        "",
        "## Part 3 — On-Policy Equivalence",
        "",
        f"- DualLoop unit equivalence: `{eq.get('dualloop_unit', {}).get('pass')}`",
        f"- Clone/restore: `{eq.get('clone_ok')}`",
        f"- All families pass: `{eq.get('all_pass')}`",
        "",
    ]
    for r in eq.get("rows") or []:
        lines.append(
            f"- {r.get('family')}: pass={r.get('pass')} "
            f"n={r.get('actions', {}).get('n')} "
            f"max_abs={r.get('actions', {}).get('max_abs')} "
            f"SN {r.get('success_new_prod')}→{r.get('success_new_tx')}"
        )
    lines += [
        "",
        "See `ON_POLICY_EQUIVALENCE.json`.",
        "",
        "## Part 4 — Off-Policy Transition Semantics",
        "",
        f"- Defined off-policy variables: {dep.get('n_defined_off_policy')}",
        f"- Ambiguous: {dep.get('n_ambiguous_off_policy')} — {dep.get('ambiguous_names')}",
        f"- Verdict: {dep.get('verdict')}",
        "",
        "Newly defined DualLoop/HoldMode off-policy semantics are **not** automatically",
        "equivalent to the historical production Oracle.",
        "",
        "See `STATE_VARIABLE_DEPENDENCY_AUDIT.json`, `OFF_POLICY_TRANSITION_SEMANTICS.json`.",
        "",
        "## Part 5 — Substitution + Replay",
        "",
        f"- Suite pass: `{sub.get('all_pass')}`",
        f"- Replay-from-snapshot: `{sub.get('replay_from_snapshot_ok')}`",
        f"- Note: {sub.get('coverage_note')}",
        "",
        "## Part 6 — Live Takeover",
        "",
    ]
    for r in takeover.get("rows") or []:
        lines.append(
            f"- {r.get('family')}: contact_ret={r.get('contact_retention_fraction')} "
            f"recovery_t={r.get('time_to_recovery_steps')} "
            f"prod_SN={r.get('prod_success_new')} tx_SN={r.get('tx_onpolicy_success_new')}"
        )
    if takeover.get("skipped"):
        lines.append("- Skipped (on-policy gate failed).")
    lines += [
        "",
        "Takeover success alone is insufficient for expert-label validity.",
        "",
        "## Part 7 — Expert Query Readiness Pilot",
        "",
        f"- Status: `{pilot.get('status')}`",
        f"- Valid DualLoop query fraction: `{pilot.get('valid_query_fraction')}`",
        f"- Ambiguous FSM fraction: `{pilot.get('ambiguous_fsm_query_fraction')}`",
        f"- Mean Oracle–student L2: `{pilot.get('mean_oracle_student_l2')}`",
        f"- Ready for DAgger labels: `{pilot.get('ready_for_dagger_labels')}`",
        f"- Reason: {pilot.get('reason')}",
        "",
        "## Part 8 — GO/NO-GO",
        "",
        f"- Outcome: **{go.get('outcome')}**",
        f"- Future DAgger authorized: `{go.get('future_dagger_authorized')}`",
        "",
        "## Final Questions",
        "",
        f"- **Q1** Stepwise reproduce production? `{go.get('answers', {}).get('Q1_reproduces_production_stepwise')}`",
        f"- **Q2** Clone/restore all persistent state? `{go.get('answers', {}).get('Q2_clone_restore')}`",
        f"- **Q3** Off-policy transitions well-defined? `{go.get('answers', {}).get('Q3_offpolicy_well_defined')}`",
        f"- **Q4** Defensible labels on learner states? `{go.get('answers', {}).get('Q4_defensible_labels_on_learner_states')}`",
        f"- **Q5** Oracle recover after substitutions? `{go.get('answers', {}).get('Q5_oracle_recover_after_substitution')}`",
        f"- **Q6** Ready for controlled DAgger? `{go.get('answers', {}).get('Q6_ready_for_controlled_dagger')}`",
        f"- **Q7** D12 horizon needs correction? `{go.get('answers', {}).get('Q7_d12_horizon_needs_correction')}` "
        f"(use ≥{RECOMMENDED_CL_HORIZON})",
        "",
    ]
    (OUT / "D13_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
