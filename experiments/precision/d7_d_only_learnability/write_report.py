"""Render D7_REPORT.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d7_d_only_learnability.paths import OUT


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D7_REPORT.md"
    lines: list[str] = []
    lines.append("# D7 — D-Only Transformer Supervised Learnability Audit")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append(
        "Fixed: M111 / ρ=0.45 / 160-ctx / 2-layer 4-head d=64 Transformer. "
        "No RL, DAgger, sampling intervention, architecture, or codebook changes. "
        "Train-only diagnostics; not optimized for held-out SUCCESS_NEW."
    )
    lines.append("")

    # Part 1
    lines.append("## Part 1 — Supervision and optimization audit")
    lines.append("")
    align = (master.get("audit") or {}).get("alignment") or {}
    cov = (master.get("audit") or {}).get("coverage") or {}
    lines.append(align.get("summary") or "")
    lines.append("")
    lines.append("| # | Check | Verdict |")
    lines.append("|---|---|---|")
    for it in align.get("items") or []:
        lines.append(f"| {it.get('id')} | {it.get('name')} | **{it.get('verdict')}** |")
    lines.append("")
    lines.append(
        f"Corpus: {cov.get('n_train_trajectories')} trajs → {cov.get('n_unique_windows')} windows, "
        f"{cov.get('n_unique_timesteps')} unique timesteps "
        f"(overlap steps={cov.get('overlap_steps')}). {cov.get('note_765')}"
    )
    lines.append("")
    lines.append(f"Window algorithm: {cov.get('algorithm')}")
    lines.append("")
    lines.append(f"Phase steps: `{cov.get('phase_steps')}`")
    lines.append(
        f"Motion tokens present: {cov.get('n_unique_motion_tokens')}/111; "
        f"unused={cov.get('n_unused_motion_tokens')}; HANDOFF steps={cov.get('handoff_steps')}."
    )
    lines.append("")
    lines.append("Artifacts: `SUPERVISION_ALIGNMENT_AUDIT.json`, `TRAINING_COVERAGE_STATS.json`.")
    lines.append("")

    # Part 2
    lines.append("## Part 2 — Fixed-minibatch overfitting")
    lines.append("")
    ov = master.get("overfit") or {}
    fin = ov.get("final_metrics") or {}
    gate = ov.get("gate") or {}
    lines.append(
        f"n_windows={ov.get('n_samples')}, updates={ov.get('n_updates')}, "
        f"lr={ov.get('lr')}, gate_passed=**{gate.get('passed')}**."
    )
    lines.append("")
    lines.append("| Metric | Final |")
    lines.append("|---|---:|")
    for k in (
        "token_acc",
        "resid_mse",
        "mean_wlinf_vs_encoded",
        "mean_wlinf_vs_raw",
        "mean_mae_vs_encoded",
        "dir_acc_vz_wx",
        "handoff_fp_rate",
    ):
        lines.append(f"| {k} | {fin.get(k)} |")
    lines.append("")
    lines.append(f"Per-phase token acc: `{fin.get('per_phase_token_acc')}`")
    lines.append(f"Per-phase wL∞ enc: `{fin.get('per_phase_wlinf_enc')}`")
    lines.append("")
    lines.append("Curves: `FIXED_MINIBATCH_OVERFIT.json` / `overfit/`.")
    lines.append("")

    if master.get("stopped_after_overfit"):
        lines.append("## Stopped after Part 2")
        lines.append("")
        lines.append(master.get("stop_reason") or "")
        lines.append("")
    else:
        # Part 3
        lines.append("## Part 3 — Full-trajectory memorization")
        lines.append("")
        mem = master.get("memorize") or {}
        mf = mem.get("final_metrics") or {}
        panel = master.get("memorize_panel") or {}
        lines.append(f"Trajectories: `{panel.get('traj_ids')}`")
        lines.append(
            f"n_windows={mem.get('n_samples')}, updates={mem.get('n_updates')}, "
            f"families=`{panel.get('families')}`."
        )
        lines.append("")
        lines.append("| Metric | Final |")
        lines.append("|---|---:|")
        for k in (
            "token_acc",
            "resid_mse",
            "mean_wlinf_vs_encoded",
            "mean_wlinf_vs_raw",
            "dir_acc_vz_wx",
            "handoff_fp_rate",
        ):
            lines.append(f"| {k} | {mf.get(k)} |")
        lines.append("")
        lines.append(f"Per-phase token acc: `{mf.get('per_phase_token_acc')}`")
        lines.append(f"Per-phase wL∞ enc: `{mf.get('per_phase_wlinf_enc')}`")
        lines.append("")
        lines.append("Artifact: `FULL_TRAJ_MEMORIZATION.json`.")
        lines.append("")

        # Part 4
        lines.append("## Part 4 — In-sample expert-state restarts")
        lines.append("")
        lines.append(
            "Same training trajectories only. HANDOFF-suppressed motion diagnostics are not "
            "autonomous SUCCESS_NEW. Oracle comparison uses encoded recon with correct FSM."
        )
        lines.append("")
        rst = master.get("insample_restart") or {}
        lines.append(f"Summary: `{rst}`")
        lines.append("")
        lines.append("Artifacts: `INSAMPLE_RESTART_SUMMARY.json`, `restart/`.")
        lines.append("")

    # Part 5
    lines.append("## Part 5 — Failure-mode classification")
    lines.append("")
    fm = master.get("failure_mode") or {}
    lines.append(f"**Primary:** `{fm.get('primary')}`")
    lines.append("")
    lines.append(f"Modes: `{fm.get('modes')}`")
    lines.append("")
    for n in fm.get("notes") or []:
        lines.append(f"- {n}")
    lines.append("")
    obs = master.get("observability") or {}
    if obs:
        lines.append(
            f"Observability scan: conflict_histories={obs.get('n_conflict_histories')}/"
            f"{obs.get('n_unique_histories')} "
            f"(token_disagreements={obs.get('n_token_disagreements')}, "
            f"phase_disagreements={obs.get('n_phase_disagreements')})."
        )
        lines.append("")
        lines.append(obs.get("caveat") or "")
        lines.append("")

    # Part 6
    lines.append("## Part 6 — Recommended next step")
    lines.append("")
    lines.append(f"**({fm.get('recommended_next_step')})** {fm.get('recommended_next_text')}")
    lines.append("")

    # Answers
    lines.append("## Answers")
    lines.append("")
    ans = master.get("answers") or {}
    for k in ("q1", "q2", "q3", "q4", "q5", "q6"):
        lines.append(f"**{k.upper()}.** {ans.get(k)}")
        lines.append("")

    lines.append("## Provenance")
    lines.append("")
    lines.append(f"`{(master.get('provenance') or {})}`")
    lines.append("")
    lines.append("Limitations:")
    for x in master.get("limitations") or []:
        lines.append(f"- {x}")
    lines.append("")
    lines.append("Artifacts under `results/experiments/d7_d_only_learnability/`. D0–D6 / P64 untouched.")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
