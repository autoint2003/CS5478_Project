"""Render D3_REPORT.md."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.precision.d3_d_only_m111_sft.paths import OUT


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
    path = OUT / "D3_REPORT.md"
    lines: list[str] = []
    lines.append("# D3 — D-Only M111 Transformer Imitation Learning")
    lines.append("")
    lines.append(f"Generated: `{master.get('generated') or datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append(
        "Uses D2 donor-disjoint D-only manifests and frozen M111 prototypes. "
        "Trains from scratch (no P47T/P64 warm-start). Asserts live `res_cap` "
        "per model. No PPO/GRPO. Sealed P64 panel untouched. See `PROVENANCE.json`."
    )
    lines.append("")
    step0 = master.get("step0") or {}
    lines.append(f"Step0 validation ok: **{step0.get('ok')}**")
    lines.append("")

    lines.append("## Training")
    lines.append("")
    for seed, s in (master.get("train") or {}).items():
        lines.append(
            f"- seed {seed}: A best val_acc="
            f"{((s.get('A') or {}).get('best') or {}).get('val_token_acc')} "
            f"res_cap={((s.get('A') or {}).get('live_res_cap'))}; "
            f"B best val_acc={((s.get('B') or {}).get('best') or {}).get('val_token_acc')} "
            f"res_cap={((s.get('B') or {}).get('live_res_cap'))}"
        )
    lines.append("")
    sel = master.get("seed_selection") or {}
    lines.append(
        f"Selected seed (frozen before test): **{sel.get('selected_seed')}** "
        f"({sel.get('criterion')})"
    )
    lines.append("")

    lines.append("## Open-loop imitation (val)")
    lines.append("")
    for seed, ol in (master.get("openloop_val") or {}).items():
        a, b = ol.get("A") or {}, ol.get("B") or {}
        lines.append(
            f"- seed {seed}: A tok_acc={a.get('token_acc')} wL∞_raw={a.get('mean_wlinf_vs_raw')} "
            f"wL∞_enc={a.get('mean_wlinf_vs_encoded')} | "
            f"B tok_acc={b.get('token_acc')} wL∞_raw={b.get('mean_wlinf_vs_raw')} "
            f"wL∞_enc={b.get('mean_wlinf_vs_encoded')} "
            f"(repr-only={b.get('representation_only_mean_wlinf')})"
        )
    lines.append("")

    lines.append("## Closed-loop validation")
    lines.append("")
    val = master.get("val_summary") or {}
    arms = val.get("arms") or {}
    lines.append(
        _tbl(
            ["arm", "SUCCESS_NEW", "rate", "mean_steps", "n_contact_loss"],
            [
                [
                    k,
                    f"{v.get('success_new')}/{v.get('n')}",
                    v.get("rate"),
                    v.get("mean_steps"),
                    v.get("n_contact_loss"),
                ]
                for k, v in arms.items()
            ],
        )
    )
    lines.append("")

    lines.append("## Closed-loop test (frozen)")
    lines.append("")
    test = master.get("test_summary") or {}
    tarms = test.get("arms") or {}
    lines.append(
        _tbl(
            ["arm", "SUCCESS_NEW", "rate", "mean_steps", "mean_theta", "mean_e_pos"],
            [
                [
                    k,
                    f"{v.get('success_new')}/{v.get('n')}",
                    v.get("rate"),
                    v.get("mean_steps"),
                    v.get("mean_dtheta"),
                    v.get("mean_e_pos"),
                ]
                for k, v in tarms.items()
            ],
        )
    )
    lines.append("")
    lines.append("Per-family (test Transformer arms):")
    lines.append("")
    for arm in ("transformer_rho_0.35", "transformer_rho_0.45"):
        fam = (tarms.get(arm) or {}).get("by_family") or {}
        lines.append(f"- `{arm}`: `{json.dumps(fam)}`")
    lines.append("")

    ans = master.get("answers") or {}
    lines.append("## Answers")
    lines.append("")
    for q in ("q1", "q2", "q3", "q4", "q5", "q6"):
        lines.append(f"**{q.upper()}.** {ans.get(q, 'TBD')}")
        lines.append("")

    lines.append("## Limitations")
    lines.append("")
    for x in master.get("limitations") or []:
        lines.append(f"- {x}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
