"""Render D1_REPORT.md from collected artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d1_m111_fidelity_attribution.paths import OUT


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(lines)


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D1_REPORT.md"
    gen = master.get("generated") or datetime.now(timezone.utc).isoformat()

    divergences = master.get("part1_divergences") or []
    channel = master.get("part2_channel") or []
    phase = master.get("part3_phase") or []
    thresh = master.get("part4_threshold") or {}
    rho = master.get("part5_rho") or {}
    robust = master.get("part6_robustness") or {}
    answers = master.get("answers") or {}

    lines: list[str] = []
    lines.append("# D1 — Causal Attribution of M111 Oracle Fidelity Loss")
    lines.append("")
    lines.append(f"Generated: `{gen}`")
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append(
        "Pinned controller: production `run_precision` / `PrecisionConfig` "
        "(explicit FSM, support-transfer DX, no silent lateral fallback). "
        "Pinned codebook: frozen `c03_M111_rho0.35` prototypes; ρ overrides in "
        "Part 5 are in-memory diagnostic budgets only. "
        "Parent panel: D0 development ICs (`IC_PANEL.json`). "
        "Oracle source, on-disk M111 codebook, P47T/P64 checkpoints, and the "
        "sealed P64 held-out panel were not modified. No Transformer was trained."
    )
    lines.append("")
    lines.append("See `PROVENANCE.json`.")
    lines.append("")

    lines.append("## Part 1 — First-divergence (raw-only failures)")
    lines.append("")
    if not divergences:
        lines.append("_No divergence records._")
    else:
        rows = []
        for d in divergences:
            fae = d.get("first_action_recon_error_enc_arm") or {}
            fpd = d.get("first_physical_divergence") or {}
            fcv = d.get("first_contact_velocity_divergence") or {}
            fsm = d.get("first_fsm_transition_divergence") or {}
            irrev = d.get("first_irreversible_failure") or {}
            rows.append(
                [
                    d.get("traj_id", "")[:40],
                    d.get("family"),
                    f"t={fae.get('t')} {fae.get('channel')}={fae.get('magnitude')}",
                    f"t={fpd.get('t')}" if fpd else "—",
                    f"t={fcv.get('t')}" if fcv else "—",
                    (
                        f"t={fsm.get('t') or fsm.get('raw_t')}"
                        if fsm
                        else "none"
                    ),
                    f"{irrev.get('kind')}@{irrev.get('t')}",
                ]
            )
        lines.append(
            _md_table(
                [
                    "traj",
                    "fam",
                    "1st action err",
                    "1st phys Δ",
                    "1st contact/v",
                    "1st FSM Δ",
                    "irreversible",
                ],
                rows,
            )
        )
        lines.append("")
        for d in divergences:
            lines.append(f"### `{d.get('traj_id')}`")
            lines.append("")
            hints = d.get("narrative_hints") or []
            if hints:
                for h in hints:
                    lines.append(f"- {h}")
            else:
                lines.append("- (no narrative hints)")
            pre = (d.get("error_relative_to_dz") or {}).get("before_dz") or {}
            dur = (d.get("error_relative_to_dz") or {}).get("during_dz") or {}
            lines.append(
                f"- Pre-DZ recon: n={pre.get('n')} mean_wL∞={pre.get('mean_wlinf')} "
                f"frac_outside={pre.get('frac_outside')}"
            )
            lines.append(
                f"- During-DZ recon: n={dur.get('n')} mean_wL∞={dur.get('mean_wlinf')} "
                f"frac_outside={dur.get('frac_outside')}"
            )
            lines.append("")

    lines.append("## Part 2 — Channel interventions")
    lines.append("")
    lines.append(
        "Online interventions: Oracle FSM unchanged; selected channels/actions "
        "bypass M111 reconstruction before `step_legal`. Live environment feedback."
    )
    lines.append("")
    if channel:
        # Pivot SUCCESS_NEW by traj × policy
        policies = []
        for r in channel:
            if r["policy"] not in policies:
                policies.append(r["policy"])
        trajs = []
        for r in channel:
            if r["traj_id"] not in trajs:
                trajs.append(r["traj_id"])
        header = ["traj", "fam"] + policies
        rows = []
        for tid in trajs:
            fam = next(r["family"] for r in channel if r["traj_id"] == tid)
            row = [tid[:36], fam]
            for p in policies:
                hit = next((r for r in channel if r["traj_id"] == tid and r["policy"] == p), None)
                row.append("—" if hit is None else int(hit["SUCCESS_NEW"]))
            rows.append(row)
        lines.append(_md_table(header, rows))
        lines.append("")
        lines.append("Contact-loss events (same pivot):")
        lines.append("")
        header2 = ["traj"] + policies
        rows2 = []
        for tid in trajs:
            row = [tid[:36]]
            for p in policies:
                hit = next((r for r in channel if r["traj_id"] == tid and r["policy"] == p), None)
                row.append("—" if hit is None else hit.get("contact_loss_events"))
            rows2.append(row)
        lines.append(_md_table(header2, rows2))
    else:
        lines.append("_No channel intervention rows._")
    lines.append("")

    lines.append("## Part 3 — Phase interventions")
    lines.append("")
    if phase:
        policies = []
        for r in phase:
            if r["policy"] not in policies:
                policies.append(r["policy"])
        trajs = []
        for r in phase:
            if r["traj_id"] not in trajs:
                trajs.append(r["traj_id"])
        header = ["traj"] + policies
        rows = []
        for tid in trajs:
            row = [tid[:36]]
            for p in policies:
                hit = next((r for r in phase if r["traj_id"] == tid and r["policy"] == p), None)
                row.append("—" if hit is None else int(hit["SUCCESS_NEW"]))
            rows.append(row)
        lines.append(_md_table(header, rows))
    else:
        lines.append("_No phase intervention rows._")
    lines.append("")

    lines.append("## Part 4 — DTHETA threshold sensitivity")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(thresh, indent=2)[:4000])
    lines.append("```")
    lines.append("")

    lines.append("## Part 5 — Residual radius diagnostic")
    lines.append("")
    lines.append(
        "**Note:** Larger diagnostic ρ does **not** establish that the existing "
        "neural actor can predict those larger residuals. Prototypes remain fixed."
    )
    lines.append("")
    recon = rho.get("reconstruction") or {}
    for rk, rv in recon.items():
        lines.append(
            f"- `{rk}`: n={rv.get('n')} mean_wL∞={rv.get('mean_wlinf')} "
            f"max_wL∞={rv.get('max_wlinf')} frac_outside={rv.get('frac_outside_all_balls')}"
        )
    lines.append("")
    cl = rho.get("closed_loop") or []
    if cl:
        rhos = []
        for r in cl:
            if r["policy"] not in rhos:
                rhos.append(r["policy"])
        trajs = []
        for r in cl:
            if r["traj_id"] not in trajs:
                trajs.append(r["traj_id"])
        header = ["traj"] + rhos
        rows = []
        for tid in trajs:
            row = [tid[:36]]
            for p in rhos:
                hit = next((r for r in cl if r["traj_id"] == tid and r["policy"] == p), None)
                row.append("—" if hit is None else int(hit["SUCCESS_NEW"]))
            rows.append(row)
        lines.append(_md_table(header, rows))
    lines.append("")

    lines.append("## Part 6 — Robustness (extra development ICs)")
    lines.append("")
    lines.append(
        f"Extra ICs: **{robust.get('n_ics', 0)}** "
        f"(families={robust.get('by_family')}). "
        "Interventions selected from Parts 2–3 on the original failures only."
    )
    lines.append("")
    rb = robust.get("rows") or []
    if rb:
        lines.append(
            _md_table(
                ["traj", "fam", "policy", "NEW", "contact_loss", "theta", "e_pos"],
                [
                    [
                        r["traj_id"][:36],
                        r.get("family"),
                        r["policy"],
                        r["SUCCESS_NEW"],
                        r.get("contact_loss_events"),
                        None if r.get("dtheta_deg") is None else f"{r['dtheta_deg']:.3f}",
                        None if r.get("e_pos_mm") is None else f"{r['e_pos_mm']:.3f}",
                    ]
                    for r in rb
                ],
            )
        )
    lines.append("")

    lines.append("## Answers")
    lines.append("")
    lines.append(
        f"1. **Causal action errors:** {answers.get('q1_causal_errors', 'TBD')}"
    )
    lines.append("")
    lines.append(
        f"2. **Local vs accumulated:** {answers.get('q2_local_vs_accumulated', 'TBD')}"
    )
    lines.append("")
    lines.append(
        f"3. **Larger ρ with fixed prototypes:** {answers.get('q3_rho', 'TBD')}"
    )
    lines.append("")
    lines.append(
        f"4. **ρ=0.35 adequate for D-only imitation?:** {answers.get('q4_imitation', 'TBD')}"
    )
    lines.append("")

    lines.append("## Separation of claims")
    lines.append("")
    lines.append("### Observed experimental results")
    for x in answers.get("observed") or []:
        lines.append(f"- {x}")
    lines.append("")
    lines.append("### Implementation limitations")
    for x in answers.get("limitations") or []:
        lines.append(f"- {x}")
    lines.append("")
    lines.append("### Hypotheses requiring further tests")
    for x in answers.get("hypotheses") or []:
        lines.append(f"- {x}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
