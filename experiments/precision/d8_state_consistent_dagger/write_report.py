"""Render D8_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d8_state_consistent_dagger.paths import OUT


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D8_REPORT.md"
    lines: list[str] = []
    lines.append("# D8 — State-Consistent DAgger for D Precision Oracle")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append(
        "Fixed: production Precision Oracle, M111 ρ=0.45, architecture, 160-ctx, success predicates. "
        "No PPO/GRPO. Train-donor collection only if Part A passes."
    )
    lines.append("")

    sem = master.get("semantics") or {}
    verd = (sem.get("verdict") or {})
    lines.append("## Part A1 — Oracle state semantics")
    lines.append("")
    lines.append(f"**Verdict:** `{verd.get('part_a_verdict')}` — {verd.get('meaning')}")
    lines.append("")
    lines.append("API: production exposes only monolithic `run_precision` (no propose/commit/query).")
    lines.append("")
    lines.append("| State | Exact restore? | Assumes own action executed? |")
    lines.append("|---|---|---|")
    for it in sem.get("mutable_state_inventory") or []:
        lines.append(
            f"| `{it.get('name')}` | {it.get('exact_restore')} | {it.get('assumes_command_executed')} |"
        )
    lines.append("")
    lines.append("See `ORACLE_STATE_SEMANTICS.json`.")
    lines.append("")

    lines.append("## Part A2 — Query adapter")
    lines.append("")
    cap = master.get("capability") or {}
    lines.append(f"Status: **{cap.get('part_a2_status')}**")
    lines.append("")
    lines.append((cap.get("limitations") or {}).get("reason") or "")
    lines.append("")
    lines.append("Missing for valid DAgger:")
    for x in cap.get("missing_for_valid_dagger") or []:
        lines.append(f"- {x}")
    lines.append("")
    lines.append("See `QUERY_ADAPTER_CAPABILITY.json`.")
    lines.append("")

    lines.append("## Part A3 — Pure-Oracle equivalence")
    lines.append("")
    eq = master.get("equivalence") or {}
    lines.append(f"All families pass: **{eq.get('all_pass')}**")
    lines.append("")
    for r in eq.get("rows") or []:
        lines.append(
            f"- {r.get('family')}: n={r.get('n_actions')} status={r.get('status_1')} "
            f"pass={r.get('pass')} action_frac_close="
            f"{(r.get('action_compare') or {}).get('frac_close')}"
        )
    lines.append("")
    lines.append("See `PURE_ORACLE_EQUIVALENCE.json`.")
    lines.append("")

    lines.append("## Part A4 — Learner-action consistency / takeover")
    lines.append("")
    cons = master.get("consistency") or {}
    lines.append(f"Valid off-policy labels: **{cons.get('valid_offpolicy_labels')}**")
    lines.append(f"Invalid labeled states: {cons.get('n_invalid_label_states')}")
    lines.append(f"Fresh-vs-tape first-K match frac: {cons.get('frac_fresh_matches_tape_first_K')}")
    lines.append(
        f"Takeover SUCCESS_NEW frac (reset-FSM diagnostic): {cons.get('frac_takeover_success_new')}"
    )
    lines.append("")
    lines.append(cons.get("conclusion") or "")
    lines.append("")
    lines.append("See `LEARNER_ACTION_CONSISTENCY.json`, `EXPERT_TAKEOVER_DIAGNOSTICS.json`.")
    lines.append("")

    gate = master.get("gate") or {}
    lines.append("## Gate decision")
    lines.append("")
    lines.append(f"**Proceed to Parts B/C:** `{gate.get('proceed_to_part_b_c')}`")
    lines.append("")
    if gate.get("stop"):
        lines.append("### STOPPED before DAgger collection/training")
        lines.append("")
        for r in gate.get("reasons") or []:
            lines.append(f"- {r}")
        lines.append("")
        lines.append(
            "Triggered mandatory stop conditions: "
            f"`{gate.get('mandatory_stop_conditions_triggered')}` "
            "(1=cannot maintain FSM under learner actions; "
            "2=adapter/equivalence failure; "
            "3=labels would use fabricated/reset FSM)."
        )
        lines.append("")
    else:
        lines.append("Parts B/C executed — see collection/training artifacts.")
        lines.append("")

    lines.append("## Answers")
    lines.append("")
    ans = master.get("answers") or {}
    for k in ("q1", "q2", "q3", "q4", "q5", "q6"):
        lines.append(f"**{k.upper()}.** {ans.get(k)}")
        lines.append("")

    lines.append("## Provenance")
    lines.append("")
    lines.append(f"`{master.get('provenance')}`")
    lines.append("")
    lines.append("D0–D7 / P64 artifacts untouched. No DAgger training performed under stop.")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
