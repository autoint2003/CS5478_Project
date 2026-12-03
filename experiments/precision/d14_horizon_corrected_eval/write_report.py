"""Write D14_REPORT.md."""

from __future__ import annotations

from typing import Any

from experiments.precision.d14_horizon_corrected_eval.paths import (
    CORRECTED_HORIZON,
    D12_HORIZON,
    OUT,
)


def write_d14_report(
    *,
    audit: dict,
    ctx: dict,
    paired: dict,
    fail: dict,
    answers: dict,
    spot: dict | None,
) -> None:
    ms = paired.get("per_model_summary") or {}
    ora = paired.get("oracle_summary") or {}
    lines = [
        "# D14 — Horizon-Corrected Closed-Loop Evaluation",
        "",
        "No training. No DAgger. D12 checkpoints reused unchanged.",
        "",
        "## Part A — D12 Protocol Audit",
        "",
        f"- Limit site: `eval_cl.rollout(max_steps={D12_HORIZON})`",
        f"- Applies to autonomous + HANDOFF-suppressed; **not** expert-state restarts",
        f"- D12 traces: autonomous SUCCESS_NEW = "
        f"`{(audit.get('d12_trace_reproduction') or {}).get('frac_autonomous_SUCCESS_NEW')}`",
        f"- Val Oracle trajs >800: "
        f"`{(audit.get('oracle_on_same_val_ics') or {}).get('n_longer_than_800')}` / "
        f"`{(audit.get('oracle_on_same_val_ics') or {}).get('n_ics')}`",
        "",
    ]
    if spot:
        lines.append(
            f"- Spot-check H=800 reproduce (seed20 A): status_match="
            f"`{spot.get('all_status_match')}` steps_match=`{spot.get('all_steps_match')}` "
            f"SN_match=`{spot.get('all_sn_match')}`"
        )
        lines.append("")
    lines += [
        "## Part B — Corrected Evaluation (H≥5000)",
        "",
        f"- Corrected horizon: **{CORRECTED_HORIZON}**",
        f"- Raw Oracle SUCCESS_NEW: `{ora.get('raw_oracle', {}).get('SUCCESS_NEW')}` / "
        f"`{ora.get('raw_oracle', {}).get('n')}` "
        f"(mean steps `{ora.get('raw_oracle', {}).get('mean_n_actions')}`)",
        f"- Encoded ρ=0.45 SUCCESS_NEW: `{ora.get('encoded_rho_0.45', {}).get('SUCCESS_NEW')}` / "
        f"`{ora.get('encoded_rho_0.45', {}).get('n')}`",
        "",
    ]
    for model, s in ms.items():
        lines.append(
            f"- **{model}**: SN rate `{s.get('SUCCESS_NEW_rate_mean')}` "
            f"± `{s.get('SUCCESS_NEW_rate_std_across_seeds')}` (seeds); "
            f"geom_ready `{s.get('geom_ready_rate_mean')}`"
        )
    lines += [
        "",
        "Primary metric uses **autonomous HANDOFF** (no suppression).",
        "",
        "## Part C — Context Capacity",
        "",
        f"- No positional embedding expansion; no untrained extrapolation",
        f"- Summary: `{ctx.get('summary')}`",
        "",
        "## Part D — Failure-Time Analysis",
        "",
        f"- Overall categories: `{fail.get('overall_termination_categories')}`",
        f"- Physical divergence before 800: `{fail.get('physical_divergence_before_800')}`",
        f"- HANDOFF before 800: `{fail.get('HANDOFF_before_800')}`",
        "",
        "Hitting the time limit is **not** equated with physical control failure "
        "(category A = horizon-censored).",
        "",
        "## Part E — Paired Horizons",
        "",
        "Cumulative SUCCESS_NEW and geometry at H∈{800,1600,3200,5000} in "
        "`PAIRED_CHECKPOINT_COMPARISONS.json`. Early terminations are frozen — "
        "not pretended to continue.",
        "",
        "## Part F — Answers",
        "",
    ]
    for k in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"):
        a = answers.get(k) or {}
        lines.append(f"### {k}")
        lines.append(f"- **Answer:** `{a.get('answer')}`")
        lines.append(f"- {a.get('detail')}")
        lines.append("")
    lines += [
        "Zero SUCCESS_NEW after horizon correction does **not** prove neural imitation "
        "is impossible; it strengthens the closed-loop distribution-shift diagnosis "
        "when early divergence dominates truncation.",
        "",
        "## Provenance",
        "",
        "- Checkpoints: `results/experiments/d12_full_history_transformer/checkpoints/`",
        "- Val panel: D2/D3 `traj_rows(rho=0.45, split=val)` (9 ICs)",
        "- D0–D13 artifacts unmodified; P64 sealed panel not accessed",
        "",
    ]
    (OUT / "D14_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
