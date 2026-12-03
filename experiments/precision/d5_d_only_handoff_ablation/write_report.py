"""Render D5_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d5_d_only_handoff_ablation.paths import OUT


def _tbl(headers, rows) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(lines)


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D5_REPORT.md"
    lines: list[str] = []
    lines.append("# D5 — HANDOFF Causal Ablation and Supervision Audit")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append("No new training. Frozen D4 ρ=0.45 checkpoints only. Val ICs for diagnosis.")
    lines.append("")

    lines.append("## Step 1 — HANDOFF supervision")
    lines.append("")
    audit = master.get("supervision_audit") or {}
    code = audit.get("code_lifecycle") or {}
    corp = audit.get("corpus_labels") or {}
    lines.append(f"- Representation: MOTION_K={code.get('representation', {}).get('MOTION_K')}, "
                 f"HANDOFF={code.get('representation', {}).get('HANDOFF')}, "
                 f"LOGIT_K={code.get('representation', {}).get('LOGIT_K')}")
    lines.append(f"- In CE loss: **yes** (residual MSE excludes HANDOFF)")
    lines.append(f"- Critical bug: **{audit.get('critical_bug')}**")
    lines.append(f"- Train positive HANDOFF targets: "
                 f"{(corp.get('by_split') or {}).get('train', {}).get('n_positive_HANDOFF_targets')}")
    lines.append(f"- Nonterminal/multi HANDOFF: "
                 f"{(corp.get('by_split') or {}).get('train', {}).get('nonterminal_or_multi')}")
    lines.append(f"- Chunk vs episode: `{corp.get('chunk_end_vs_episode_end')}`")
    lines.append("")
    lines.append(audit.get("q1_draft") or "")
    lines.append("")
    lines.append("Logit diagnostics: `HANDOFF_LOGIT_DIAGNOSTICS.json`.")
    lines.append("")

    lines.append("## Steps 2–4 — Inference ablation (val)")
    lines.append("")
    summ = master.get("ablation_summary") or {}
    rows = []
    for arm, st in summ.items():
        rows.append(
            [
                arm,
                st.get("n"),
                st.get("autonomous_SUCCESS_NEW"),
                st.get("diagnostic_final_SUCCESS_NEW"),
                st.get("ever_diagnostic_ready"),
                st.get("mean_first_HANDOFF_t"),
                st.get("mean_steps"),
                st.get("n_policy_handoff"),
                st.get("n_budget"),
            ]
        )
    lines.append(
        _tbl(
            [
                "arm",
                "n",
                "auto_NEW",
                "diag_final_NEW",
                "ever_ready",
                "mean_first_H_t",
                "mean_steps",
                "n_handoff_stop",
                "n_budget",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "Diagnostic readiness uses non-mutating capture/restore probes; "
        "never counted as autonomous HANDOFF success for the suppressed arm."
    )
    lines.append("")

    lines.append("## Step 5 — Counterfactual classes")
    lines.append("")
    cls = master.get("classification") or {}
    lines.append(f"Pairs: {cls.get('n_pairs')}")
    lines.append(f"Counts: `{cls.get('class_counts')}`")
    lines.append(f"By seed: `{cls.get('by_seed')}`")
    lines.append(f"By family: `{cls.get('by_family')}`")
    lines.append(f"Suppressed reachability: `{cls.get('suppressed_reachability_counts')}`")
    lines.append("")

    lines.append("## Step 6 — Window / position")
    lines.append("")
    lines.append(
        "Corpus: HANDOFF labels only at true episode ends (never fabricated at non-final chunk ends). "
        "Expert-state FP absolute-time and window-position stats are in logit diagnostics. "
        "Positional correlation is reported; not treated as proven causal without a controlled intervention."
    )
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
    lines.append("Artifacts under `results/experiments/d5_d_only_handoff_ablation/`. D0–D4 untouched.")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
