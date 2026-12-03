"""Render D11_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d11_stateful_oracle_interface.paths import OUT


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D11_REPORT.md"
    lines = [
        "# D11 — Stateful Oracle Action Interception and Expert Query Validation",
        "",
        f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`",
        "",
        "Interface validation only. No DAgger / SFT / PPO / GRPO.",
        "",
        "## Part A — Action/state coupling",
        "",
        f"Indivisible unit: `{(master.get('audit') or {}).get('indivisible_unit')}`",
        f"Recommendation preview: `{(master.get('audit') or {}).get('recommendation_preview')}`",
        "",
        "## Part B — Interception + identity equivalence",
        "",
        f"Equivalence: `{master.get('equivalence')}`",
        "",
        "## Part C — Off-policy substitution",
        "",
        f"`{master.get('substitution_summary')}`",
        "",
        "## Part D — Query coverage pilot",
        "",
        f"{master.get('part_d') or 'Skipped — Part C off-policy semantics invalid.'}",
        "",
        "## Part E — Stateful refactor",
        "",
        f"`{master.get('refactor_plan')}`",
        "",
        "## Part F — GO/NO-GO",
        "",
        f"**Decision:** `{master.get('gate')}`",
        "",
        "## Answers",
        "",
    ]
    ans = master.get("answers") or {}
    for k in ("q1", "q2", "q3", "q4", "q5", "q6", "q7"):
        lines.append(f"**{k.upper()}.** {ans.get(k)}")
        lines.append("")
    lines += ["## Provenance", "", f"`{master.get('provenance')}`", "", "D0–D10 / P64 untouched."]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
