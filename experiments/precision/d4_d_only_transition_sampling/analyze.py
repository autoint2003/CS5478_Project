"""Seed selection, summaries, failure attribution for D4."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from experiments.precision.d4_d_only_transition_sampling.io_util import write_json
from experiments.precision.d4_d_only_transition_sampling.paths import OUT
from models.m111_checkpoint import HANDOFF


def summarize_rows(rows: list[dict], label: str) -> dict[str, Any]:
    by_arm: dict[str, list] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    arms = {}
    for arm, rs in by_arm.items():
        succ = [int(r["SUCCESS_NEW"]) for r in rs]
        arms[arm] = {
            "n": len(rs),
            "success_new": int(sum(succ)),
            "rate": float(np.mean(succ)) if rs else None,
            "mean_steps": float(np.mean([r.get("n_actions") or 0 for r in rs])),
            "mean_dtheta": float(
                np.nanmean([r.get("dtheta_deg") for r in rs if r.get("dtheta_deg") is not None])
            ),
            "n_contact_loss": int(sum(1 for r in rs if (r.get("contact_loss_events") or 0) > 0)),
            "status_counts": dict(Counter(r.get("status") for r in rs)),
            "premature_handoff": int(
                sum(
                    1
                    for r in rs
                    if r.get("status") == "policy_handoff" and not r.get("SUCCESS_NEW")
                )
            ),
            "by_family": {},
        }
        fams = defaultdict(list)
        for r in rs:
            fams[r.get("family") or "?"].append(int(r["SUCCESS_NEW"]))
        arms[arm]["by_family"] = {f: {"n": len(v), "success": int(sum(v))} for f, v in fams.items()}
    return {"label": label, "arms": arms}


def select_seed(tf_by_seed: dict[int, list[dict]], openloop_by_seed: dict[int, dict]) -> dict:
    scores = []
    for seed, rows in tf_by_seed.items():
        a = [r for r in rows if r.get("model") == "A_uniform"]
        b = [r for r in rows if r.get("model") == "B_transition"]
        sa = sum(int(r["SUCCESS_NEW"]) for r in a)
        sb = sum(int(r["SUCCESS_NEW"]) for r in b)
        ol = openloop_by_seed.get(seed) or {}
        # Prefer B improvement; tiebreak by B val success then openloop near-trans error
        near_b = (ol.get("B") or {}).get("near_transition_wlinf") or 9.0
        scores.append(
            {
                "seed": seed,
                "val_success_A": sa,
                "val_success_B": sb,
                "val_delta_B_minus_A": sb - sa,
                "near_wlinf_B": near_b,
            }
        )
    # Select by max B success, then max delta, then lower near error
    scores.sort(key=lambda s: (-s["val_success_B"], -s["val_delta_B_minus_A"], s["near_wlinf_B"], s["seed"]))
    payload = {
        "ranking": scores,
        "selected_seed": scores[0]["seed"] if scores else None,
        "criterion": "max val SUCCESS_NEW(B), then max(B-A), then min near-transition openloop wLinf(B)",
    }
    write_json(OUT / "SEED_SELECTION.json", payload)
    return payload


def attribute_failures(rows: list[dict], openloop: dict | None = None) -> dict[str, Any]:
    """Taxonomy A–F for Transformer arms."""
    out = {}
    for model in ("A_uniform", "B_transition"):
        rs = [r for r in rows if r.get("model") == model]
        fails = [r for r in rs if not r.get("SUCCESS_NEW")]
        codes = Counter()
        details = []
        for r in fails:
            status = r.get("status")
            th = r.get("dtheta_deg")
            ep = r.get("e_pos_mm")
            hist = r.get("token_hist") or {}
            hand = int(hist.get(str(HANDOFF), hist.get(HANDOFF, 0)) or 0) > 0
            # Heuristic attribution (no observability witness → avoid D claims)
            if status == "policy_handoff" and hand:
                if ep is not None and float(ep) > 11 and (th is None or float(th) <= 10):
                    code = "C_or_A_early_HANDOFF_incomplete_pose"
                elif th is not None and float(th) > 10:
                    code = "A_or_B_handoff_with_large_theta"
                else:
                    code = "E_external_reject_after_policy_HANDOFF"
            elif status == "budget":
                code = "B_closed_loop_drift_or_A_no_HANDOFF"
            else:
                code = "unknown"
            # Representation residual rarely dominant at rho=0.45 given encoded Oracle
            codes[code] += 1
            details.append({"traj_id": r["traj_id"], "family": r.get("family"), "code": code, "status": status})
        out[model] = {
            "n_fail": len(fails),
            "code_counts": dict(codes),
            "details": details,
            "notes": {
                "D_observability": "Not claimed without indistinguishable-history witness.",
                "F_representation": "Encoded Oracle still strong at rho=0.45; not primary Transformer gap.",
            },
        }
    if openloop:
        out["openloop_hint"] = {
            "A_near": (openloop.get("A") or {}).get("near_transition_wlinf"),
            "B_near": (openloop.get("B") or {}).get("near_transition_wlinf"),
            "A_rare_recall": (openloop.get("A") or {}).get("rare_token_recall"),
            "B_rare_recall": (openloop.get("B") or {}).get("rare_token_recall"),
        }
    return out


def synthesize_answers(master: dict[str, Any]) -> dict[str, str]:
    term = master.get("termination_audit") or {}
    imb = master.get("imbalance") or {}
    val = (master.get("val_summary") or {}).get("arms") or {}
    a = val.get("d4_A_uniform") or {}
    b = val.get("d4_B_transition") or {}
    enc = val.get("encoded_rho_0.45") or {}
    q1 = (term.get("test_seed20") or {}).get("q1_summary") or (
        (term.get("code_path") or {}).get("rationale")
    )
    ol = (imb.get("openloop_d3_B_seed20_val") or {})
    q2 = (
        f"Near-transition wL∞={ol.get('near_transition_mean_wlinf')} vs steady={ol.get('steady_mean_wlinf')} "
        f"(ratio={ol.get('near_over_steady_ratio')}); rare-token mean acc={ol.get('rare_token_mean_acc')} "
        f"vs common={ol.get('common_token_mean_acc')}."
    )
    q3 = (
        f"Val closed-loop SUCCESS_NEW: A_uniform={a.get('success_new')}/{a.get('n')}, "
        f"B_transition={b.get('success_new')}/{b.get('n')}, encoded_045={enc.get('success_new')}/{enc.get('n')}."
    )
    ranking = (master.get("seed_selection") or {}).get("ranking") or []
    improved = sum(1 for s in ranking if s.get("val_delta_B_minus_A", 0) > 0)
    q4 = f"Seeds with B>A on val SUCCESS: {improved}/{len(ranking)}. See per-family tables in report."
    attr = master.get("failure_attribution") or {}
    q5 = f"Dominant codes after intervention: { {k: (v or {}).get('code_counts') for k, v in attr.items() if k.endswith('uniform') or k.endswith('transition')} }"
    return {"q1": str(q1), "q2": q2, "q3": q3, "q4": q4, "q5": q5}
