"""Seed selection, paired stats, and answer synthesis for D3."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from experiments.precision.d3_d_only_m111_sft.io_util import write_json
from experiments.precision.d3_d_only_m111_sft.paths import OUT


def select_seed(val_tf_by_seed: dict[int, list[dict]], openloop_by_seed: dict[int, dict]) -> dict[str, Any]:
    """Freeze seed by joint val SUCCESS_NEW (A+B), tiebreak lower open-loop wL∞ vs encoded."""
    scores = []
    for seed, rows in val_tf_by_seed.items():
        a = [r for r in rows if "0.35" in str(r.get("model"))]
        b = [r for r in rows if "0.45" in str(r.get("model"))]
        sa = sum(int(r["SUCCESS_NEW"]) for r in a)
        sb = sum(int(r["SUCCESS_NEW"]) for r in b)
        ol = openloop_by_seed.get(seed) or {}
        mae_tie = float(
            (
                (ol.get("A") or {}).get("mean_wlinf_vs_encoded")
                or 9
            )
            + ((ol.get("B") or {}).get("mean_wlinf_vs_encoded") or 9)
        )
        scores.append(
            {
                "seed": seed,
                "val_success_A": sa,
                "val_success_B": sb,
                "val_success_sum": sa + sb,
                "n_val_A": len(a),
                "n_val_B": len(b),
                "openloop_tiebreak_wlinf_sum": mae_tie,
            }
        )
    scores.sort(key=lambda s: (-s["val_success_sum"], s["openloop_tiebreak_wlinf_sum"], s["seed"]))
    chosen = scores[0]["seed"] if scores else None
    payload = {"ranking": scores, "selected_seed": chosen, "criterion": "max(val_SUCCESS_A+B), then min openloop wLinf vs encoded"}
    write_json(OUT / "SEED_SELECTION.json", payload)
    return payload


def summarize_closedloop(rows: list[dict], *, label: str) -> dict[str, Any]:
    by_arm: dict[str, list] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    arms = {}
    for arm, rs in by_arm.items():
        n = len(rs)
        succ = [int(r["SUCCESS_NEW"]) for r in rs]
        arms[arm] = {
            "n": n,
            "success_new": int(sum(succ)),
            "rate": float(np.mean(succ)) if n else None,
            "mean_steps": float(np.mean([r.get("n_actions") or 0 for r in rs])) if n else None,
            "mean_dtheta": float(np.nanmean([r.get("dtheta_deg") for r in rs if r.get("dtheta_deg") is not None]))
            if n
            else None,
            "mean_e_pos": float(np.nanmean([r.get("e_pos_mm") for r in rs if r.get("e_pos_mm") is not None]))
            if n
            else None,
            "n_contact_loss": int(sum(1 for r in rs if (r.get("contact_loss_events") or 0) > 0)),
            "by_family": {},
        }
        fams = defaultdict(list)
        for r in rs:
            fams[r.get("family") or "?"].append(int(r["SUCCESS_NEW"]))
        arms[arm]["by_family"] = {f: {"n": len(v), "success": int(sum(v))} for f, v in fams.items()}
    return {"label": label, "arms": arms}


def paired_ic_table(rows: list[dict]) -> list[dict]:
    by_traj: dict[str, dict] = defaultdict(dict)
    for r in rows:
        by_traj[r["traj_id"]][r["arm"]] = r
    out = []
    for tid, m in by_traj.items():
        row = {"traj_id": tid, "family": next(iter(m.values())).get("family")}
        for arm, r in m.items():
            row[f"{arm}_NEW"] = r.get("SUCCESS_NEW")
            row[f"{arm}_steps"] = r.get("n_actions")
            row[f"{arm}_theta"] = r.get("dtheta_deg")
            row[f"{arm}_epos"] = r.get("e_pos_mm")
            row[f"{arm}_status"] = r.get("status")
        out.append(row)
    return out


def synthesize_answers(master: dict[str, Any]) -> dict[str, Any]:
    test = master.get("test_summary") or {}
    arms = (test.get("arms") or {})
    a = arms.get("transformer_rho_0.35") or {}
    b = arms.get("transformer_rho_0.45") or {}
    e35 = arms.get("encoded_rho_0.35") or {}
    e45 = arms.get("encoded_rho_0.45") or {}
    raw = arms.get("raw_oracle") or {}

    q1 = (
        f"On the frozen test set (n={b.get('n') or a.get('n')}), "
        f"Transformer ρ=0.45 SUCCESS_NEW={b.get('success_new')}/{b.get('n')} "
        f"vs ρ=0.35 {a.get('success_new')}/{a.get('n')}. "
        + (
            "ρ=0.45 improves closed-loop success."
            if (b.get("success_new") or 0) > (a.get("success_new") or 0)
            else (
                "No improvement for ρ=0.45 over ρ=0.35 on this small test set."
                if (b.get("success_new") or 0) == (a.get("success_new") or 0)
                else "ρ=0.45 is worse than ρ=0.35 on this test set."
            )
        )
    )
    q2 = (
        f"Encoded-Oracle upper bounds: ρ=0.35 {e35.get('success_new')}/{e35.get('n')}, "
        f"ρ=0.45 {e45.get('success_new')}/{e45.get('n')}; raw Oracle {raw.get('success_new')}/{raw.get('n')}. "
        f"Transformer gaps vs matching encoded Oracle: "
        f"Δ0.35={(e35.get('success_new') or 0)-(a.get('success_new') or 0)}, "
        f"Δ0.45={(e45.get('success_new') or 0)-(b.get('success_new') or 0)} successes."
    )
    q3 = master.get("behavioral_note") or (
        "See behavioral tables: compare phase_seq on Oracle arms vs physical proxies on Transformer "
        "(contact retention, theta reduction, axial travel). Do not treat inferred policy phases as FSM truth."
    )
    q4 = master.get("failure_note") or (
        "Inspect per-IC failure statuses and open-loop near-transition errors; classify as prediction vs shift vs representation."
    )
    q5 = (
        "Context remains 160. If failures concentrate on episodes with expert length ≫160 and open-loop "
        "expert-state prediction is strong, history truncation is implicated; otherwise ordinary prediction "
        "or distribution shift dominate. D3 does not lengthen context."
    )
    q6 = master.get("next_experiment") or (
        "Strongest single-factor next step: if encoded–Transformer gap ≫ representation gap, improve "
        "imitation (data/coverage/loss) at fixed ρ=0.45; if representation still limits, reconsider residual "
        "budget alone; if long-horizon val failures persist with good open-loop scores, ablate context length next."
    )
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6}
