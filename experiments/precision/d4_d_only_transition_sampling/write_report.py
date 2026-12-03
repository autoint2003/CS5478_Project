"""Render D4_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d4_d_only_transition_sampling.paths import OUT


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
    path = OUT / "D4_REPORT.md"
    lines: list[str] = []
    lines.append("# D4 — Diagnose and Improve D-Only M111 SFT")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append("## Objective")
    lines.append("")
    lines.append(
        "Single-factor test: whether transition-aware window sampling at fixed ρ=0.45 "
        "reduces the D3 encoded-Oracle → Transformer gap. No RL, no architecture/context/codebook change."
    )
    lines.append("")

    lines.append("## Part 1 — D3 termination-path audit")
    lines.append("")
    code = (master.get("termination_audit") or {}).get("code_path") or {}
    lines.append(f"- Actor can emit HANDOFF: **{code.get('actor_can_emit_HANDOFF')}** (token {code.get('HANDOFF_token_index')})")
    lines.append(f"- HANDOFF masked at D3 inference: **{code.get('HANDOFF_masked_at_D3_inference')}**")
    lines.append(f"- D3 uses raw argmax: **{code.get('D3_policy_uses_raw_argmax')}**")
    lines.append(f"- External SUCCESS_NEW after stop: **{code.get('external_SUCCESS_NEW_after_stop')}**")
    lines.append(f"- Comparison invalid: **{code.get('comparison_invalid')}**")
    lines.append("")
    lines.append(code.get("rationale") or "")
    lines.append("")
    ts = (master.get("termination_audit") or {}).get("test_seed20") or {}
    lines.append(ts.get("q1_summary") or "")
    lines.append("")
    lines.append("See `D3_TERMINATION_PATH_AUDIT.json`.")
    lines.append("")

    lines.append("## Part 2 — Supervision imbalance")
    lines.append("")
    imb = master.get("imbalance") or {}
    corp = imb.get("corpus") or {}
    ol = imb.get("openloop_d3_B_seed20_val") or {}
    lines.append(
        f"- Train windows: {corp.get('window_stats')}; near-step frac={corp.get('near_frac')}"
    )
    lines.append(
        f"- Open-loop (D3 B seed20 val): near wL∞={ol.get('near_transition_mean_wlinf')} "
        f"vs steady={ol.get('steady_mean_wlinf')} (ratio={ol.get('near_over_steady_ratio')})"
    )
    lines.append(
        f"- Rare vs common token acc: {ol.get('rare_token_mean_acc')} vs {ol.get('common_token_mean_acc')}"
    )
    lines.append(f"- Proceed to transition SFT: **{imb.get('proceed_to_transition_sft')}**")
    lines.append("")
    lines.append(imb.get("decision_note") or "")
    lines.append("")

    lines.append("## Part 3 — Training")
    lines.append("")
    lines.append(
        f"Sampling spec: `{master.get('sampling_spec')}` — loss unchanged; weights affect draw probability only."
    )
    lines.append("")
    for seed, s in (master.get("train") or {}).items():
        a = (s.get("A") or {}).get("best") or s.get("A") or {}
        b = (s.get("B") or {}).get("best") or s.get("B") or {}
        lines.append(
            f"- seed {seed}: A_uniform best val_acc={a.get('val_token_acc')} | "
            f"B_transition best val_acc={b.get('val_token_acc')}"
        )
    sel = master.get("seed_selection") or {}
    lines.append("")
    lines.append(f"Selected seed (val only): **{sel.get('selected_seed')}** ({sel.get('criterion')})")
    lines.append("")

    lines.append("## Part 4 — Validation results")
    lines.append("")
    val = master.get("val_summary") or {}
    arms = val.get("arms") or {}
    rows = []
    for arm, st in arms.items():
        rows.append(
            [
                arm,
                f"{st.get('success_new')}/{st.get('n')}",
                st.get("rate"),
                st.get("mean_steps"),
                st.get("premature_handoff"),
                st.get("n_contact_loss"),
            ]
        )
    lines.append(
        _tbl(
            ["arm", "SUCCESS_NEW", "rate", "mean_steps", "premature_handoff", "n_contact_loss"],
            rows,
        )
    )
    lines.append("")
    lines.append("Open-loop val (per seed): see `openloop/seed_*_val.json`.")
    lines.append("")

    hist = master.get("historical_d3_test_panel") or {}
    if hist:
        lines.append("## Historical D3 test panel (not used for selection)")
        lines.append("")
        lines.append(
            "The original 14-condition D3 test set is a **historical benchmark** only. "
            "No new donor-disjoint panel was required for the primary D4 claim (val-based)."
        )
        lines.append("")
        harms = (hist.get("arms") or {})
        hrows = []
        for arm, st in harms.items():
            hrows.append([arm, f"{st.get('success_new')}/{st.get('n')}", st.get("rate")])
        if hrows:
            lines.append(_tbl(["arm", "SUCCESS_NEW", "rate"], hrows))
        lines.append("")

    lines.append("## Part 6 — Failure attribution")
    lines.append("")
    lines.append("```")
    lines.append(str(master.get("failure_attribution")))
    lines.append("```")
    lines.append("")

    lines.append("## Answers")
    lines.append("")
    ans = master.get("answers") or {}
    for k in ("q1", "q2", "q3", "q4", "q5"):
        lines.append(f"**{k.upper()}.** {ans.get(k)}")
        lines.append("")

    lines.append("## Limitations")
    lines.append("")
    for x in master.get("limitations") or []:
        lines.append(f"- {x}")
    lines.append("")
    lines.append("Artifacts under `results/experiments/d4_d_only_transition_sampling/`. D0–D3 untouched.")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
