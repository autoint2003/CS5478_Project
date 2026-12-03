"""Markdown report for D0 required outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from collections import Counter

from experiments.precision.d0_m111_oracle_expressivity.paths import OUT


def _pct(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * float(x):.1f}%"


def _f(x: float | None, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.{nd}f}"


def write_report(
    master: dict[str, Any],
    phase_tbl: list[dict],
    paired_rows: list[dict],
    prim: list[dict],
    trunc_rows: list[dict],
    panel: list,
) -> Path:
    e1 = master.get("exp1") or {}
    e2 = master.get("exp2") or {}
    e3 = master.get("exp3") or {}
    near = master.get("exp1_near_transition") or {}

    # Expressivity verdict (observed only)
    outside = e1.get("frac_outside_all_balls")
    max_w = e1.get("max_wlinf")
    both = e2.get("both_success")
    raw_s = e2.get("raw_success_new")
    enc_s = e2.get("enc_success_new")
    frac80 = e3.get("frac_success_gt_80")

    lines = [
        "# D0 — Precision Oracle vs Frozen M111 Action Representation",
        "",
        f"Generated: `{master.get('generated')}`",
        "",
        "## 1. Provenance",
        "",
        "Pinned reference controller: production `run_precision` with",
        "`PrecisionConfig(use_explicit_fsm=True, use_support_transfer_dx=True,",
        "use_verified_lateral_fallback=False, allow_mid_precision_reconfigure=False,",
        "use_goal_driven_slip=True, evaluate_handoff=True, force_precision=False)`.",
        "",
        "Pinned action representation: frozen M111 codebook",
        "`SELECTED_skill_aware_hybrid_meta.json` / `..._prototypes.npy`, ρ=0.35.",
        "",
        "See `PROVENANCE.json` for module SHA-16 fingerprints. Oracle source,",
        "codebook, P47T/P64 checkpoints, and sealed evaluation panels were not modified.",
        "",
        "## 2. D conditions",
        "",
        f"- Panel size: **{master.get('n_ics')}** (seed={master.get('seed')})",
        f"- Families: `{dict(Counter(d.family for d in panel))}`",
        "- Excluded: the four P64 held-out D ICs listed in `IC_PANEL.json`.",
        "- Each IC is a stored P1 capture+ref; the Oracle is re-executed live",
        "  with the pinned production controller (not open-loop replay of stored tapes).",
        "",
        "| traj_id | family | source | stored_n_actions |",
        "|---|---|---|---|",
    ]
    for d in panel:
        lines.append(
            f"| `{d.traj_id}` | {d.family} | {d.source} | {d.n_stored_actions} |"
        )

    lines += [
        "",
        "## 3. Experiment 1 — Raw-action reconstruction",
        "",
        "At every Oracle `step_legal` call, the continuous 7-D action is encoded",
        "with the frozen M111 codebook and decoded offline. The executed physics",
        "uses the raw action (Exp1 does not alter the closed loop).",
        "",
        f"- Actions measured: **{e1.get('n_actions')}**",
        f"- Mean / max weighted L∞: **{_f(e1.get('mean_wlinf'))}** / **{_f(e1.get('max_wlinf'))}**",
        f"- Mean / max unweighted L∞: **{_f(e1.get('mean_linf'))}** / **{_f(e1.get('max_linf'))}**",
        f"- Fraction outside every residual ball: **{_pct(outside)}** "
        f"({e1.get('n_outside_all_balls')} actions)",
        f"- Any-dim residual saturation fraction: **{_pct(e1.get('any_saturation_frac'))}**",
        "",
        "### Per-dimension MAE / max |error|",
        "",
        "| dim | MAE | max |e| | sat frac |",
        "|---|---|---|---|",
    ]
    mae = e1.get("mae_per_dim") or {}
    mx = e1.get("max_abs_per_dim") or {}
    sat = e1.get("residual_saturation_frac_per_dim") or {}
    for d in ("vx", "vy", "vz", "wx", "wy", "wz", "grip"):
        lines.append(
            f"| {d} | {_f(mae.get(d))} | {_f(mx.get(d))} | {_pct(sat.get(d))} |"
        )

    lines += [
        "",
        f"Near-transition (±{near.get('window')} steps) mean wL∞: "
        f"**{_f(near.get('mean_wlinf_near'))}** vs far **{_f(near.get('mean_wlinf_far'))}**.",
        "",
        "### 4. Per-phase error table",
        "",
        "| phase | n | mean wL∞ | max wL∞ | frac outside |",
        "|---|---|---|---|---|",
    ]
    for r in phase_tbl:
        lines.append(
            f"| `{r['phase']}` | {r['n']} | {_f(r['mean_wlinf'])} | {_f(r['max_wlinf'])} | {_pct(r['frac_outside'])} |"
        )

    lines += [
        "",
        "## 5. Experiment 2 — Paired closed-loop",
        "",
        "Same Oracle FSM for both arms. Arm B encodes→decodes the Oracle action",
        "before every `step_legal`, so the FSM observes the environment produced",
        "by reconstructed actions. Same IC, same `PrecisionConfig`, same success",
        "predicates. No P64 80-step / R3F truncation.",
        "",
    ]
    if e2.get("skipped"):
        lines.append("_Paired closed-loop was skipped._")
    else:
        lines += [
            f"- Raw SUCCESS_NEW: **{e2.get('raw_success_new')}/{e2.get('n')}**",
            f"- M111-encoded SUCCESS_NEW: **{e2.get('enc_success_new')}/{e2.get('n')}**",
            f"- Both / raw-only / enc-only / both-fail: "
            f"**{e2.get('both_success')}** / **{e2.get('raw_only')}** / "
            f"**{e2.get('enc_only')}** / **{e2.get('both_fail')}**",
            f"- Exact coarse phase-sequence match rate: **{_pct(e2.get('frac_seq_exact'))}**",
            f"- Mean LCS/max phase-sequence: **{_f(e2.get('mean_seq_lcs_over_max'), 3)}**",
            f"- Mean |Δ steps|: **{_f(e2.get('mean_abs_delta_steps'), 1)}**",
            "",
            "| traj | fam | raw NEW | enc NEW | raw steps | enc steps | seq exact | LCS |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in paired_rows:
            lines.append(
                f"| `{r['traj_id']}` | {r['family']} | {r['raw_SUCCESS_NEW']} | {r['enc_SUCCESS_NEW']} | "
                f"{r['raw_n_actions']} | {r['enc_n_actions']} | {r['seq_exact']} | {_f(r['seq_lcs_over_max'], 2)} |"
            )

    lines += [
        "",
        "## 6. FSM transition comparison",
        "",
        "See `EXP2_PAIRED.csv` columns `raw_phase_seq` / `enc_phase_seq` and",
        "`EXP2_PHASE_SEQUENCES.json`. Exact match rate and LCS are reported above.",
        "",
        "## 7. Experiment 3 — Horizon / protocol mismatch",
        "",
        "Measured on the **raw** production Oracle (complete budget, no R3F).",
        "",
        f"- Trajectories: {e3.get('n_traj')} (success {e3.get('n_success')})",
        f"- Fraction with >80 steps: **{_pct(e3.get('frac_gt_80'))}** "
        f"(among successes **{_pct(e3.get('frac_success_gt_80'))}**)",
        f"- Fraction with >160 steps: **{_pct(e3.get('frac_gt_160'))}** "
        f"(among successes **{_pct(e3.get('frac_success_gt_160'))}**)",
        f"- Success step count p50 / max: **{_f(e3.get('success_n_actions_p50'), 0)}** / "
        f"**{_f(e3.get('success_n_actions_max'), 0)}**",
        "",
        "### Primitive duration distribution",
        "",
        "| phase | n_runs | mean steps | p90 | max | mean s | frac>80 | frac>160 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in prim:
        lines.append(
            f"| `{r['phase']}` | {r['n_runs']} | {_f(r['mean_steps'],1)} | {_f(r['p90_steps'],1)} | "
            f"{_f(r['max_steps'],0)} | {_f(r['mean_s'],2)} | {_pct(r['frac_runs_gt_80'])} | {_pct(r['frac_runs_gt_160'])} |"
        )

    n_succ_trunc80 = sum(1 for r in trunc_rows if r["success_new"] and r["would_truncate_at_80"])
    n_succ = sum(1 for r in trunc_rows if r["success_new"])
    lines += [
        "",
        f"Successful Oracle trajectories that would be truncated at step 80: "
        f"**{n_succ_trunc80}/{n_succ}**.",
        "",
        "## 8. Conclusion",
        "",
        "### Observed experimental results",
        "",
    ]

    # Build a careful conclusion from numbers
    if outside is not None and max_w is not None:
        lines.append(
            f"- Offline reconstruction on live Oracle actions: mean wL∞={_f(e1.get('mean_wlinf'))}, "
            f"max wL∞={_f(max_w)}, outside-all-balls={_pct(outside)}, "
            f"saturation={_pct(e1.get('any_saturation_frac'))}."
        )
    if not e2.get("skipped") and raw_s is not None:
        lines.append(
            f"- Paired closed-loop SUCCESS_NEW: raw {raw_s}/{e2.get('n')}, "
            f"M111-encoded {enc_s}/{e2.get('n')}, both {both}."
        )
        lines.append(
            f"- Coarse FSM sequence exact match {_pct(e2.get('frac_seq_exact'))}."
        )
    if frac80 is not None:
        lines.append(
            f"- Among successful raw Oracles, {_pct(frac80)} need more than 80 steps "
            "(P64 episode cap) and "
            f"{_pct(e3.get('frac_success_gt_160'))} need more than 160 steps."
        )

    # Verdict
    lines += ["", "### Is M111 expressivity sufficient?", ""]
    verdict_bits = []
    if outside is not None and outside < 0.01 and (max_w is None or max_w < 0.35):
        verdict_bits.append(
            "Offline encode/decode stays inside residual balls for essentially all "
            "measured Oracle actions on this panel."
        )
    elif outside is not None and outside > 0.05:
        verdict_bits.append(
            "A non-trivial fraction of Oracle actions fall outside every M111 residual ball."
        )
    if not e2.get("skipped") and raw_s is not None and enc_s is not None:
        if raw_s == enc_s and both == raw_s and e2.get("frac_seq_exact", 0) >= 0.8:
            verdict_bits.append(
                "On this development panel, M111-encoded closed-loop matched raw Oracle "
                "task success and largely matched coarse FSM sequences."
            )
        elif enc_s < raw_s:
            verdict_bits.append(
                "M111-encoded closed-loop lost task successes relative to the raw Oracle "
                "on this panel — expressivity or accumulate reconstruction error is not "
                "sufficient for full fidelity under live feedback."
            )
        else:
            verdict_bits.append(
                "Paired success counts differ from a perfect match; see EXP2_PAIRED.csv."
            )
    if frac80 is not None and frac80 > 0.5:
        verdict_bits.append(
            "Separately, the P64 80-step protocol truncates the majority of successful "
            "Oracle trajectories — that is a protocol limit, not an M111 codebook limit."
        )

    if verdict_bits:
        for b in verdict_bits:
            lines.append(f"- {b}")
    else:
        lines.append("- Insufficient runs to state a verdict.")

    lines += [
        "",
        "### Implementation limitations",
        "",
        "- Phase labels are inferred from the Python call stack around `step_legal`;",
        "  they are diagnostic, not the Oracle's internal enum log.",
        "- Stage-1 / final 12 s handoff probes still run inside `run_precision`;",
        "  their internal steps are included when they call `step_legal`.",
        "- Panel is a stratified development set, not the sealed P64 held-out panel.",
        "",
        "### Hypotheses requiring further tests",
        "",
        "- Whether residual-ball violations concentrate on rare high-rate wrist commands.",
        "- Whether closed-loop divergence compounds after first reconstruction error",
        "  even when per-step wL∞ is small.",
        "- Whether historical P34 stored tapes match today's Oracle bitwise",
        "  (this experiment re-runs the pinned current controller).",
        "",
        "## Artifacts",
        "",
        "- `PROVENANCE.json`, `IC_PANEL.json`, `D0_MASTER.json`",
        "- `EXP1_RECONSTRUCTION.json`, `EXP1_PER_PHASE.csv`, `EXP1_RAW_TRAJ.csv`",
        "- `EXP2_PAIRED.csv`, `EXP2_SUMMARY.json`, `EXP2_PHASE_SEQUENCES.json`",
        "- `EXP3_HORIZON.json`, `EXP3_PRIMITIVE_DURATIONS.csv`, `EXP3_TRUNCATION.csv`",
        "- `trajectories/*`",
        "",
    ]

    path = OUT / "D0_REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
