"""Render D6_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d6_d_only_midphase_motion.paths import OUT


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D6_REPORT.md"
    lines = []
    lines.append("# D6 — Mid-Phase Motion Imitation and Expert-State Restart Diagnostics")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append("Fixed ρ=0.45 / M111 / 160-ctx / architecture. No RL/DAgger.")
    lines.append("")

    lines.append("## Part 0 — D5 class A clarification")
    lines.append("")
    c = master.get("d5_clarification") or {}
    ca = c.get("class_A_reconcile") or {}
    lines.append(ca.get("actual_operational_meaning") or "")
    lines.append("")
    lines.append(ca.get("why_zero_suppressed_final_NEW") or "")
    lines.append("")
    lines.append("See `D5_CLASSIFICATION_CLARIFICATION.json`.")
    lines.append("")

    lines.append("## Part 1 — Expert-state restarts")
    lines.append("")
    rst = master.get("restart_summary") or {}
    lines.append(f"Overall (H=160): `{rst.get('overall')}`")
    lines.append(f"By phase: `{rst.get('by_phase')}`")
    lines.append("")

    lines.append("## Part 2 — Supervision gaps")
    lines.append("")
    gaps = master.get("supervision_gaps") or {}
    lines.append(f"Sustained window frac: {gaps.get('sustained_window_frac')}")
    lines.append(f"Open-loop: `{gaps.get('openloop_d4_A_seed20_val')}`")
    lines.append(f"Proceed to mid-phase SFT: **{master.get('proceed_to_train')}**")
    lines.append("")

    if master.get("stopped"):
        lines.append("## Stopped before training")
        lines.append("")
        lines.append(master.get("stop_reason") or "")
    else:
        lines.append("## Part 3–5 — Training and evaluation")
        lines.append("")
        lines.append(f"Sampling: `{master.get('sampling_spec')}`")
        lines.append(f"Selected seed: **{(master.get('seed_selection') or {}).get('selected_seed')}**")
        lines.append("")
        lines.append(f"Open-loop val: see `openloop/`")
        lines.append(f"Closed-loop val: `{master.get('val_cl_summary')}`")
        lines.append("")

    lines.append("## Answers")
    lines.append("")
    ans = master.get("answers") or {}
    for k in ("q1", "q2", "q3", "q4", "q5", "q6"):
        lines.append(f"**{k.upper()}.** {ans.get(k)}")
        lines.append("")

    lines.append("## Limitations")
    lines.append("")
    for x in master.get("limitations") or []:
        lines.append(f"- {x}")
    lines.append("")
    lines.append("Artifacts under `results/experiments/d6_d_only_midphase_motion/`.")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
