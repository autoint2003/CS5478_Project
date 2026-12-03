"""Render D10_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d10_targeted_perturbation.paths import OUT


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D10_REPORT.md"
    lines = [
        "# D10 — Learner-Distribution Coverage and Targeted Oracle Perturbation",
        "",
        f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`",
        "",
        "Parts A–C: coverage/recoverability gates. SFT only if GO.",
        "",
        "## Part A — Learner deviation distribution",
        "",
        f"`{master.get('learner_audit')}`",
        "",
        "## Part B — Targeted pilot + equivalence",
        "",
        f"Equivalence: `{master.get('equivalence')}`",
        f"Protocol: `{master.get('targeted_protocol_meta')}`",
        f"Pilot recoverability: `{master.get('recoverability')}`",
        "",
        "## Part C — Coverage / M111 / Gate",
        "",
        f"Coverage: `{master.get('coverage_summary')}`",
        f"M111: `{master.get('m111')}`",
        f"**GO/NO-GO:** `{master.get('gate')}`",
        "",
    ]
    if master.get("train"):
        lines += ["## Part D — SFT", "", f"`{master.get('train')}`", ""]
    else:
        lines += ["## Part D — SFT", "", "Not executed (gate stop or not requested).", ""]

    lines += ["## Answers", ""]
    ans = master.get("answers") or {}
    for k in ("q1", "q2", "q3", "q4", "q5", "q6", "q7"):
        lines.append(f"**{k.upper()}.** {ans.get(k)}")
        lines.append("")
    lines += ["## Provenance", "", f"`{master.get('provenance')}`", "", "D0–D9 / P64 untouched."]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
