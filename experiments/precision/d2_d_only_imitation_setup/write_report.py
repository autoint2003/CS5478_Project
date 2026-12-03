"""Render D2_REPORT.md."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d2_d_only_imitation_setup.paths import OUT


def _tbl(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(lines)


def write_report(master: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "D2_REPORT.md"
    p1 = master.get("part1") or {}
    summary = p1.get("summary") or {}
    arms = summary.get("arms") or {}
    data = master.get("dataset") or {}
    audit = master.get("audit") or {}
    protocol = master.get("protocol") or {}
    sft = master.get("sft_spec") or {}
    ready = master.get("readiness") or {}

    lines: list[str] = []
    lines.append("# D2 — Controlled D-Only Transformer Imitation Setup")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append(
        "Pinned production `run_precision` / `PrecisionConfig` (explicit FSM, support-transfer DX). "
        "Frozen M111 prototypes from `SELECTED_skill_aware_hybrid_*`. "
        "No Oracle/codebook/P47T-P64 checkpoint edits. **No SFT or PPO was run.** "
        "See `PROVENANCE.json`."
    )
    lines.append("")

    lines.append("## Part 1 — Residual-radius comparison (development panel)")
    lines.append("")
    n = summary.get("n_ics")
    lines.append(
        f"Panel: **{n}** ICs = 12 D0 + 8 D1 robustness (not the sealed P64 set). "
        f"{summary.get('reporting_note')}"
    )
    lines.append("")
    rows = []
    for arm, st in arms.items():
        rows.append(
            [
                arm,
                f"{st.get('success_new')}/{st.get('n')}",
                st.get("n_contact_loss"),
                st.get("n_primitive_failed"),
                st.get("n_handoff_fail"),
            ]
        )
    lines.append(
        _tbl(
            ["arm", "SUCCESS_NEW", "n_contact_loss", "n_primitive_failed", "n_handoff_fail"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        f"Regressions vs raw: `{json.dumps(summary.get('regressions_vs_raw'))}`  "
    )
    lines.append(
        f"Recoveries vs ρ=0.35: `{json.dumps(summary.get('recoveries_vs_035'))}`  "
    )
    lines.append(
        f"New failures vs ρ=0.35: `{json.dumps(summary.get('new_failures_vs_035'))}`"
    )
    lines.append("")
    recon = summary.get("reconstruction") or {}
    for k, v in recon.items():
        lines.append(
            f"- `{k}`: n={v.get('n')} mean_wL∞={v.get('mean_wlinf')} "
            f"frac_outside={v.get('frac_outside_all_balls')}"
        )
    lines.append("")
    lines.append(
        f"**Provisional rho (dev only):** `{summary.get('provisional_rho')}` — "
        f"{summary.get('provisional_reason')}"
    )
    lines.append("")

    lines.append("## Part 2 — Pinned D-only Oracle dataset")
    lines.append("")
    lines.append(
        f"Recorded SUCCESS_NEW episodes: **{data.get('n_raw_success')}** "
        f"(skipped={data.get('n_skipped')}). "
        "ICs from P33/P34 D Precision generation pools; D0/D1 diagnostic ICs and "
        "P64 held-out excluded. Donor-disjoint train/val/test."
    )
    lines.append("")
    sm = data.get("split_manifest") or {}
    lines.append(
        _tbl(
            ["split", "n", "families", "n_donors"],
            [
                [
                    split,
                    (sm.get(split) or {}).get("n"),
                    (sm.get(split) or {}).get("by_family"),
                    len((sm.get(split) or {}).get("donors") or []),
                ]
                for split in ("train", "val", "test")
            ],
        )
    )
    lines.append("")
    lines.append("FSM/phase labels stored for diagnostics only — **not** policy inputs.")
    lines.append("")

    lines.append("## Part 3 — Raw-action re-encoding")
    lines.append("")
    est = data.get("encode_stats") or {}
    for k, v in est.items():
        lines.append(
            f"- `{k}`: traj={v.get('n_traj')} steps={v.get('n_motion_steps')} "
            f"mean_wL∞={v.get('mean_wlinf')} frac_outside={v.get('frac_outside_all_balls')} "
            f"unique_tokens={v.get('n_unique_tokens')}"
        )
    lines.append("")
    lines.append(
        f"Manifests: `{json.dumps(data.get('manifests'))}`"
    )
    lines.append("")

    lines.append("## Part 4 — Model compatibility audit")
    lines.append("")
    lines.append(
        f"Independent ρ training supported: **{audit.get('compatible_independent_training')}**."
    )
    lines.append("")
    for c in audit.get("required_changes_for_rho_045") or []:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("Architecture left unchanged (39-D obs, 7-D prev, 111 prototypes, 160 context, 2-layer, token+residual).")
    lines.append("")

    lines.append("## Part 5 — Evaluation protocol")
    lines.append("")
    lines.append(
        f"Protocol `{protocol.get('name')}` rejects P64 max_steps=80 / R3F-as-sole-terminal. "
        f"Context remains {((protocol.get('horizon') or {}).get('policy_context_T'))}. "
        "Physical success, behavioral imitation, and transition fidelity are reported separately. "
        "Details in `PART5_EVAL_PROTOCOL.json`."
    )
    lines.append("")

    lines.append("## Part 6 — Proposed SFT experiment (not run)")
    lines.append("")
    lines.append(
        f"Status: `{sft.get('status')}`. Model A ρ=0.35 vs Model B ρ="
        f"{((sft.get('models') or {}).get('B') or {}).get('rho')} with identical raw "
        "trajectories/splits/obs/optimization budget and independent checkpoints."
    )
    lines.append("")
    lines.append(f"Caveat: {sft.get('critical_caveat')}")
    lines.append("")

    lines.append("## Readiness decision")
    lines.append("")
    lines.append(
        f"**Is the D-only dataset and evaluation protocol ready for a controlled "
        f"ρ=0.35 vs ρ={summary.get('provisional_rho')} comparison?** "
        f"**{ready.get('verdict')}**"
    )
    lines.append("")
    for x in ready.get("reasons") or []:
        lines.append(f"- {x}")
    lines.append("")

    lines.append("## Limitations / unknowns")
    lines.append("")
    for x in ready.get("limitations") or []:
        lines.append(f"- {x}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
