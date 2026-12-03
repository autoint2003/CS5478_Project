"""Render D9_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d9_perturbed_oracle_imitation.paths import OUT


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D9_REPORT.md"
    lines: list[str] = []
    lines.append("# D9 — Perturbation-Augmented Oracle Imitation")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append(
        "Physically perturbed on-policy Oracle demonstrations (FSM stays alive). "
        "Not DAgger. Fixed M111 ρ=0.45 / architecture / context."
    )
    lines.append("")

    lines.append("## Part A — Feasibility")
    lines.append("")
    feas = master.get("feasibility") or {}
    lines.append(f"Injection: `{feas.get('injection')}`")
    lines.append(f"Oracle FSM touched: **{feas.get('oracle_fsm_touched')}**")
    lines.append("")
    eq = master.get("equivalence") or {}
    lines.append(f"No-perturbation equivalence: **{eq.get('all_pass')}**")
    for r in eq.get("rows") or []:
        lines.append(f"- {r.get('family')}: pass={r.get('pass')} n={r.get('n')}")
    lines.append("")
    pilot = master.get("pilot") or {}
    lines.append(
        f"Pilot: trials={pilot.get('n_trials')} applied={pilot.get('n_applied')} "
        f"meaningful={pilot.get('n_meaningful')} destroy={pilot.get('n_immediate_destroy')} "
        f"pert_SUCCESS_NEW={pilot.get('n_pert_success_new_with_apply')} "
        f"oracle_can_recover={pilot.get('oracle_can_recover')}"
    )
    lines.append("")
    gate = master.get("gate") or {}
    lines.append(f"**Proceed to B/C:** `{gate.get('proceed_to_part_b_c')}`")
    if gate.get("stop"):
        lines.append("")
        lines.append("### STOPPED")
        for r in gate.get("reasons") or []:
            lines.append(f"- {r}")
        lines.append("")
    else:
        lines.append("")
        lines.append("## Part B — Paired datasets")
        lines.append("")
        col = master.get("collection") or {}
        lines.append(
            f"Clean eps={col.get('n_clean')} perturbed={col.get('n_perturbed')} "
            f"rejected={col.get('n_rejected')} coverage=`{col.get('coverage')}`"
        )
        cov = master.get("coverage") or {}
        lines.append(f"Coverage comparison: `{ {k: cov.get(k) for k in ('action_std_norm_ratio_pert_over_clean','pert_applied_episodes') if k in cov} }`")
        lines.append("")
        lines.append("## Part C — SFT + closed-loop")
        lines.append("")
        train = master.get("train") or {}
        for sid, row in sorted(train.items(), key=lambda x: int(x[0])):
            a = (row.get("A") or {}).get("best") or {}
            b = (row.get("B") or {}).get("best") or {}
            lines.append(
                f"- seed {sid}: A_clean_aug best val_acc={a.get('val_token_acc')} "
                f"@epoch {a.get('epoch')}; B_perturbed_aug best val_acc={b.get('val_token_acc')} "
                f"@epoch {b.get('epoch')}; matched updates="
                f"{(row.get('A') or {}).get('n_updates')}"
            )
        sel = master.get("seed_selection") or {}
        lines.append(f"Selected seed (val auto): `{sel.get('selected_seed')}` ranking=`{sel.get('ranking')}`")
        lines.append(f"Across-seed CL counts: `{master.get('across_seed_cl')}`")
        lines.append(f"Selected-seed CL summary: `{master.get('cl_summary')}`")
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
    lines.append("D0–D8 / P64 untouched.")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
