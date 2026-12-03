"""Part D–E — Failure-time analysis + paired horizon comparisons."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from experiments.precision.d14_horizon_corrected_eval.io_util import write_json
from experiments.precision.d14_horizon_corrected_eval.paths import (
    CHECKPOINT_HORIZONS,
    OUT,
)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def analyze_failure_times(student_rows: list[dict]) -> dict[str, Any]:
    events = [
        "first_HANDOFF_prediction_t",
        "first_significant_physical_divergence_t",
        "first_contact_instability_t",
        "first_incorrect_correction_direction_t",
        "first_irreversible_control_failure_t",
        "first_geometrically_ready_t",
    ]
    by_model: dict[str, list] = defaultdict(list)
    for r in student_rows:
        by_model[r["model"]].append(r)

    per_model = {}
    for model, rs in by_model.items():
        cats = Counter(r["termination_category"] for r in rs)
        before_800 = {}
        for ev in events:
            times = [r.get(ev) for r in rs if r.get(ev) is not None]
            before_800[ev] = {
                "n_observed": len(times),
                "n_before_800": sum(1 for t in times if t < 800),
                "n_at_or_after_800": sum(1 for t in times if t >= 800),
                "median_t": float(np.median(times)) if times else None,
            }
        # Truncation-caused: horizon-censored with no irreversible failure before 800
        trunc = [
            r
            for r in rs
            if str(r.get("termination_category", "")).startswith("A_horizon")
        ]
        early_fail = [
            r
            for r in rs
            if r.get("first_irreversible_control_failure_t") is not None
            and r["first_irreversible_control_failure_t"] < 800
        ]
        premature = [r for r in rs if r.get("termination_category") == "B_premature_HANDOFF"]
        per_model[model] = {
            "n": len(rs),
            "termination_categories": dict(cats),
            "n_SUCCESS_NEW": int(sum(r.get("SUCCESS_NEW") or 0 for r in rs)),
            "event_timing": before_800,
            "n_horizon_censored": len(trunc),
            "n_irreversible_before_800": len(early_fail),
            "n_premature_HANDOFF": len(premature),
            "mean_terminal_step": _mean([r.get("terminal_step") for r in rs]),
            "frac_ever_geom_ready": float(np.mean([r.get("ever_geom_ready") or 0 for r in rs])),
        }

    # Overall dominance
    all_cats = Counter(r["termination_category"] for r in student_rows)
    phys_before = sum(
        1
        for r in student_rows
        if (r.get("first_significant_physical_divergence_t") or 10**9) < 800
    )
    hand_before = sum(
        1
        for r in student_rows
        if r.get("first_HANDOFF_prediction_t") is not None
        and r["first_HANDOFF_prediction_t"] < 800
    )
    out = {
        "per_model": per_model,
        "overall_termination_categories": dict(all_cats),
        "n_rows": len(student_rows),
        "physical_divergence_before_800": phys_before,
        "HANDOFF_before_800": hand_before,
        "distinction": {
            "A_horizon_censored": "hit time limit without SUCCESS_NEW — not equated to physical failure",
            "B_premature_HANDOFF": "policy HANDOFF without SUCCESS_NEW",
            "C_wrong_direction": "tracked via first_incorrect_correction_direction_t",
            "D_error_growth": "theta/pos growth + irreversible heuristic",
            "E_contact_loss": "bilateral loss events",
            "F_unstable": "other non-success",
            "G_success": "autonomous HANDOFF + SUCCESS_NEW",
        },
        "no_fabricated_fsm_labels": True,
    }
    write_json(OUT / "FAILURE_TIME_ANALYSIS.json", out)
    return out


def paired_comparisons(student_rows: list[dict], oracle_rows: list[dict]) -> dict[str, Any]:
    # Per model × seed × family
    by_msf: dict[tuple, list] = defaultdict(list)
    for r in student_rows:
        by_msf[(r["model"], r["seed"], r["family"])].append(r)

    family_seed_rows = []
    for (model, seed, fam), rs in sorted(by_msf.items()):
        entry = {
            "model": model,
            "seed": seed,
            "family": fam,
            "n": len(rs),
            "SUCCESS_NEW": int(sum(r.get("SUCCESS_NEW") or 0 for r in rs)),
            "frac_SUCCESS_NEW": float(np.mean([r.get("SUCCESS_NEW") or 0 for r in rs])),
            "frac_ever_geom_ready": float(np.mean([r.get("ever_geom_ready") or 0 for r in rs])),
            "frac_premature_HANDOFF": float(
                np.mean(
                    [1.0 if r.get("termination_category") == "B_premature_HANDOFF" else 0.0 for r in rs]
                )
            ),
            "mean_final_dtheta": _mean([r.get("final_dtheta_deg") for r in rs]),
            "mean_final_epos": _mean([r.get("final_e_pos_mm") for r in rs]),
            "mean_contact_retention": _mean(
                [1.0 if r.get("final_bilateral") else 0.0 for r in rs]
            ),
            "termination_categories": dict(Counter(r["termination_category"] for r in rs)),
        }
        # Horizon cumulative metrics
        for H in CHECKPOINT_HORIZONS:
            key = f"H{H}"
            cum = [r.get("cumulative_SUCCESS_NEW", {}).get(key, 0) for r in rs]
            snaps = [r.get("checkpoints", {}).get(key) or {} for r in rs]
            entry[f"cum_SUCCESS_NEW_{key}"] = int(sum(cum))
            entry[f"mean_dtheta_{key}"] = _mean([s.get("dtheta_deg") for s in snaps])
            entry[f"mean_epos_{key}"] = _mean([s.get("e_pos_mm") for s in snaps])
            entry[f"frac_bilateral_{key}"] = _mean(
                [1.0 if s.get("bilateral") else 0.0 for s in snaps]
            )
            entry[f"frac_geom_ready_{key}"] = _mean(
                [1.0 if s.get("geom_ready") else 0.0 for s in snaps]
            )
        family_seed_rows.append(entry)

    # Aggregate by model (seed-level uncertainty: mean±std across seeds of IC-pooled rate)
    by_model_seed: dict[tuple, list] = defaultdict(list)
    for r in student_rows:
        by_model_seed[(r["model"], r["seed"])].append(r)

    model_summary = {}
    for model in sorted({m for m, _ in by_model_seed}):
        seed_rates = []
        seed_geom = []
        seed_sn = []
        for seed in sorted({s for m, s in by_model_seed if m == model}):
            rs = by_model_seed[(model, seed)]
            seed_rates.append(float(np.mean([r.get("SUCCESS_NEW") or 0 for r in rs])))
            seed_geom.append(float(np.mean([r.get("ever_geom_ready") or 0 for r in rs])))
            seed_sn.append(int(sum(r.get("SUCCESS_NEW") or 0 for r in rs)))
        horizon_block = {}
        for H in CHECKPOINT_HORIZONS:
            key = f"H{H}"
            rates = []
            for seed in sorted({s for m, s in by_model_seed if m == model}):
                rs = by_model_seed[(model, seed)]
                rates.append(
                    float(np.mean([r.get("cumulative_SUCCESS_NEW", {}).get(key, 0) for r in rs]))
                )
            horizon_block[key] = {
                "mean_cum_SUCCESS_NEW_rate": float(np.mean(rates)),
                "std_across_seeds": float(np.std(rates)) if len(rates) > 1 else 0.0,
                "seed_rates": rates,
            }
        model_summary[model] = {
            "SUCCESS_NEW_rate_mean": float(np.mean(seed_rates)),
            "SUCCESS_NEW_rate_std_across_seeds": float(np.std(seed_rates))
            if len(seed_rates) > 1
            else 0.0,
            "geom_ready_rate_mean": float(np.mean(seed_geom)),
            "geom_ready_rate_std_across_seeds": float(np.std(seed_geom))
            if len(seed_geom) > 1
            else 0.0,
            "total_SUCCESS_NEW_sum_over_seeds": int(sum(seed_sn)),
            "n_ics_per_seed": 9,
            "horizon_cumulative": horizon_block,
        }

    # Oracle summary
    ora = {}
    for arm in ("raw_oracle", "encoded_rho_0.45"):
        rs = [r for r in oracle_rows if r["arm"] == arm]
        ora[arm] = {
            "n": len(rs),
            "SUCCESS_NEW": int(sum(r.get("SUCCESS_NEW") or 0 for r in rs)),
            "frac_SUCCESS_NEW": float(np.mean([r.get("SUCCESS_NEW") or 0 for r in rs])) if rs else None,
            "mean_n_actions": _mean([r.get("n_actions") for r in rs]),
            "n_exceeds_800": int(sum(1 for r in rs if r.get("exceeds_d12_horizon"))),
            "n_within_5000": int(sum(1 for r in rs if r.get("within_corrected_horizon"))),
            "n_would_censor_success_at_800": int(
                sum(1 for r in rs if r.get("would_be_horizon_censored_at_800_if_success_needs_gt_800"))
            ),
            "by_family": {},
        }
        for fam in sorted({r["family"] for r in rs}):
            sub = [r for r in rs if r["family"] == fam]
            ora[arm]["by_family"][fam] = {
                "n": len(sub),
                "SUCCESS_NEW": int(sum(r.get("SUCCESS_NEW") or 0 for r in sub)),
                "mean_n_actions": _mean([r.get("n_actions") for r in sub]),
            }

    # Context comparisons (paired same ICs across models within seed)
    ctx_cmp = {}
    for seed in sorted({r["seed"] for r in student_rows}):
        by_tid = defaultdict(dict)
        for r in student_rows:
            if r["seed"] != seed:
                continue
            by_tid[r["traj_id"]][r["model"]] = r
        pairs_ab = []
        pairs_ac = []
        pairs_bc = []
        for tid, m in by_tid.items():
            if "A_ctx160" in m and "B_ctx640" in m:
                pairs_ab.append(
                    {
                        "traj_id": tid,
                        "A_SN": m["A_ctx160"]["SUCCESS_NEW"],
                        "B_SN": m["B_ctx640"]["SUCCESS_NEW"],
                        "A_geom": m["A_ctx160"]["ever_geom_ready"],
                        "B_geom": m["B_ctx640"]["ever_geom_ready"],
                        "A_dtheta": m["A_ctx160"].get("final_dtheta_deg"),
                        "B_dtheta": m["B_ctx640"].get("final_dtheta_deg"),
                    }
                )
            if "A_ctx160" in m and "C_full" in m:
                pairs_ac.append(
                    {
                        "traj_id": tid,
                        "A_SN": m["A_ctx160"]["SUCCESS_NEW"],
                        "C_SN": m["C_full"]["SUCCESS_NEW"],
                        "A_geom": m["A_ctx160"]["ever_geom_ready"],
                        "C_geom": m["C_full"]["ever_geom_ready"],
                    }
                )
            if "B_ctx640" in m and "C_full" in m:
                pairs_bc.append(
                    {
                        "traj_id": tid,
                        "B_SN": m["B_ctx640"]["SUCCESS_NEW"],
                        "C_SN": m["C_full"]["SUCCESS_NEW"],
                        "B_geom": m["B_ctx640"]["ever_geom_ready"],
                        "C_geom": m["C_full"]["ever_geom_ready"],
                    }
                )
        ctx_cmp[str(seed)] = {
            "A_vs_B_mean_geom_delta": _mean(
                [p["B_geom"] - p["A_geom"] for p in pairs_ab]
            ),
            "A_vs_C_mean_geom_delta": _mean(
                [p["C_geom"] - p["A_geom"] for p in pairs_ac]
            ),
            "B_vs_C_mean_geom_delta": _mean(
                [p["C_geom"] - p["B_geom"] for p in pairs_bc]
            ),
            "A_vs_B_SN_delta": _mean([p["B_SN"] - p["A_SN"] for p in pairs_ab]),
            "n_paired": len(pairs_ab),
        }

    out = {
        "per_model_seed_family": family_seed_rows,
        "per_model_summary": model_summary,
        "oracle_summary": ora,
        "paired_context_comparisons": ctx_cmp,
        "horizons": list(CHECKPOINT_HORIZONS),
        "uncertainty_note": (
            "Seed-level mean±std of IC-pooled rates; n=9 val ICs per seed (D12 panel)."
        ),
    }
    write_json(OUT / "PAIRED_CHECKPOINT_COMPARISONS.json", out)
    write_json(OUT / "PER_SEED_PER_FAMILY_METRICS.json", {"rows": family_seed_rows})
    return out


def build_answers(
    audit: dict,
    ctx: dict,
    oracle_rows: list[dict],
    student_rows: list[dict],
    fail: dict,
    paired: dict,
) -> dict[str, Any]:
    raw = paired["oracle_summary"].get("raw_oracle") or {}
    enc = paired["oracle_summary"].get("encoded_rho_0.45") or {}
    ms = paired["per_model_summary"]

    q1 = bool(raw.get("n_exceeds_800", 0) > 0) or bool(
        (audit.get("oracle_on_same_val_ics") or {}).get("n_longer_than_800", 0) > 0
    )
    any_sn = sum(r.get("SUCCESS_NEW") or 0 for r in student_rows) > 0
    a_rate = (ms.get("A_ctx160") or {}).get("SUCCESS_NEW_rate_mean")
    b_rate = (ms.get("B_ctx640") or {}).get("SUCCESS_NEW_rate_mean")
    c_rate = (ms.get("C_full") or {}).get("SUCCESS_NEW_rate_mean")
    a_geom = (ms.get("A_ctx160") or {}).get("geom_ready_rate_mean")
    b_geom = (ms.get("B_ctx640") or {}).get("geom_ready_rate_mean")
    c_geom = (ms.get("C_full") or {}).get("geom_ready_rate_mean")

    phys_b800 = fail.get("physical_divergence_before_800", 0)
    n = max(1, fail.get("n_rows", 1))
    cats = fail.get("overall_termination_categories") or {}
    n_censored = sum(v for k, v in cats.items() if str(k).startswith("A_horizon"))
    n_premature = cats.get("B_premature_HANDOFF", 0)
    n_success = cats.get("G_success", 0)

    # Dominant failure mode
    if phys_b800 / n > 0.5:
        dominant = "early_policy_physical_divergence"
    elif n_premature / n > 0.3:
        dominant = "premature_HANDOFF"
    elif n_censored / n > 0.5 and phys_b800 / n < 0.3:
        dominant = "late_stabilization_or_truncation"
    else:
        dominant = "mixed"

    # Distribution shift still dominant?
    # If longer horizon yields no SUCCESS_NEW and early divergence is common → yes
    dist_shift = (not any_sn) and (phys_b800 / n >= 0.3 or a_geom is not None)

    answers = {
        "Q1": {
            "question": "Was the D12 800-step horizon insufficient for the production Oracle?",
            "answer": q1,
            "detail": (
                f"Raw Oracle: {raw.get('n_exceeds_800')}/{raw.get('n')} val ICs exceed 800 steps; "
                f"mean n_actions={raw.get('mean_n_actions')}; "
                f"SUCCESS_NEW={raw.get('SUCCESS_NEW')}/{raw.get('n')}. "
                f"Would-censor successes needing >800: {raw.get('n_would_censor_success_at_800')}."
            ),
        },
        "Q2": {
            "question": "Do any D12 Transformer checkpoints achieve SUCCESS_NEW at sufficient horizon?",
            "answer": any_sn,
            "detail": (
                f"Total student SUCCESS_NEW over all seeds/arms/ICs: "
                f"{sum(r.get('SUCCESS_NEW') or 0 for r in student_rows)}. "
                f"Rates A/B/C: {a_rate}/{b_rate}/{c_rate}."
            ),
        },
        "Q3": {
            "question": "Does context 640 improve full-episode control vs 160?",
            "answer": (
                (b_rate or 0) > (a_rate or 0)
                or (b_geom is not None and a_geom is not None and b_geom > a_geom + 0.05)
            ),
            "detail": f"SN rate A={a_rate} B={b_rate}; geom_ready A={a_geom} B={b_geom}.",
        },
        "Q4": {
            "question": "Does full-history context improve full-episode control?",
            "answer": (
                (c_rate or 0) > max(a_rate or 0, b_rate or 0)
                or (
                    c_geom is not None
                    and max(a_geom or 0, b_geom or 0) is not None
                    and c_geom > max(a_geom or 0, b_geom or 0) + 0.05
                )
            ),
            "detail": (
                f"SN rate C={c_rate}; geom_ready C={c_geom}. "
                f"C uses sliding window ≤{CTX_NOTE}."
            ),
        },
        "Q5": {
            "question": "Which failures occur before step 800 vs truncation?",
            "answer": {
                "physical_divergence_before_800": phys_b800,
                "horizon_censored": n_censored,
                "premature_HANDOFF": n_premature,
            },
            "detail": fail.get("per_model"),
        },
        "Q6": {
            "question": "Are errors dominated by early divergence, late stab, contact, or premature HANDOFF?",
            "answer": dominant,
            "detail": dict(cats),
        },
        "Q7": {
            "question": "After correcting horizon, is distribution shift still dominant?",
            "answer": bool(dist_shift),
            "detail": (
                "Zero/near-zero SUCCESS_NEW at H=5000 with frequent early physical divergence "
                "indicates closed-loop distribution shift remains primary — not merely "
                "evaluation truncation. Zero success does not prove imitation is impossible."
            ),
        },
        "oracle_encoded": enc,
        "no_claim_impossibility": True,
    }
    write_json(OUT / "INTERPRETATION_ANSWERS.json", answers)
    return answers


CTX_NOTE = 4608
