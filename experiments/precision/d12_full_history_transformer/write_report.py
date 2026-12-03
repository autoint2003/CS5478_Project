"""Render D12_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d12_full_history_transformer.paths import OUT


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D12_REPORT.md"
    lines = [
        "# D12 — Full-History Transformer and Implicit FSM-State Learnability",
        "",
        f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`",
        "",
        "Context ablation 160 / 640 / full. No DAgger, no FSM inputs to student.",
        "",
        "## Part A — Dataset + FSM instrumentation",
        "",
        f"Dataset: `{master.get('dataset_audit')}`",
        f"FSM audit: `{master.get('fsm_audit')}`",
        "",
        "## Part B — Observability + probes",
        "",
        f"Observability: `{master.get('observability')}`",
        f"Probes: `{master.get('probes')}`",
        "",
        "## Part C — Training",
        "",
        f"`{master.get('train_summary')}`",
        "",
        "## Part D — Offline",
        "",
        f"`{master.get('offline_summary')}`",
        "",
        "## Part E — Closed-loop",
        "",
        f"`{master.get('cl_summary')}`",
        "",
        "## Part F — Interpretation",
        "",
        f"**Outcome class:** `{master.get('interpretation')}`",
        "",
        "## Answers",
        "",
    ]
    ans = master.get("answers") or {}
    for k in ("q1", "q2", "q3", "q4", "q5", "q6", "q7"):
        lines.append(f"**{k.upper()}.** {ans.get(k)}")
        lines.append("")
    lines += [
        "## Compute",
        "",
        f"`{master.get('compute')}`",
        "",
        "## Provenance",
        "",
        f"`{master.get('provenance')}`",
        "",
        "D0–D11 / P64 untouched.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
