"""Part 0 — Clarify D5 class A vs readiness / SUCCESS_NEW distinctions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.precision.d6_d_only_midphase_motion.io_util import write_json
from experiments.precision.d6_d_only_midphase_motion.paths import D5_OUT, OUT


def clarify_class_a() -> dict[str, Any]:
    cls = json.loads((D5_OUT / "FAILURE_CLASSIFICATION.json").read_text(encoding="utf-8"))
    summ = json.loads((D5_OUT / "ABLATION_SUMMARY.json").read_text(encoding="utf-8"))
    a_pairs = [p for p in cls["pairs"] if p["class"] == "A_premature_HANDOFF_only"]

    clarification = {
        "definitions": {
            "geometric_readiness": (
                "Working pose gates: e_theta<=10 deg AND e_pos<=12 mm AND bilateral. "
                "D5 field: ever_geom_ready / first_ready_t."
            ),
            "stable_geometric_readiness": (
                "Geometric readiness held for a streak (D5: ~25 consecutive steps). "
                "Field: first_ready_stable_t / reachability handoff_ready_stable."
            ),
            "successful_nominal_handoff_probe": (
                "Non-mutating evaluate_handoff_from_state → SUCCESS_NEW=True at a probe time. "
                "D5: ever_diagnostic_ready / periodic probes. NOT autonomous completion."
            ),
            "autonomous_policy_completion": (
                "Policy emits HANDOFF (or runs under normal protocol) and final SUCCESS_NEW holds. "
                "D5: autonomous_SUCCESS_NEW. Suppressed-HANDOFF arms NEVER count as autonomous."
            ),
        },
        "aggregate_d5": {
            "normal_autonomous_SUCCESS_NEW": (summ.get("normal") or {}).get("autonomous_SUCCESS_NEW"),
            "suppressed_final_diagnostic_SUCCESS_NEW": (summ.get("handoff_suppressed") or {}).get(
                "diagnostic_final_SUCCESS_NEW"
            ),
            "suppressed_ever_diagnostic_SUCCESS_NEW": (summ.get("handoff_suppressed") or {}).get(
                "ever_diagnostic_ready"
            ),
            "suppressed_ever_geom_ready": (summ.get("handoff_suppressed") or {}).get("ever_geom_ready"),
            "class_counts": cls.get("class_counts"),
        },
        "class_A_reconcile": {
            "n": len(a_pairs),
            "d5_label": "A_premature_HANDOFF_only",
            "actual_operational_meaning": (
                "Normal arm stopped via premature HANDOFF with incomplete pose; "
                "under HANDOFF-suppressed continuation, a sparse full SUCCESS_NEW probe "
                "fired at least once (ever_full_NEW=1) AND reachability tagged "
                "handoff_ready_stable. Final diagnostic SUCCESS_NEW at budget end was "
                "still 0 for ALL class-A cases (supp_diag_NEW=0)."
            ),
            "NOT_meaning": (
                "Does NOT mean suppression produced durable autonomous completion. "
                "Does NOT equate geometric readiness with SUCCESS_NEW. "
                "Does NOT mean final-state SUCCESS_NEW under suppression."
            ),
            "why_zero_suppressed_final_NEW": (
                "Class A used ever_diagnostic_ready (transient probe hit), not "
                "diagnostic_final_SUCCESS_NEW. All 4 A cases lost readiness by episode end "
                "(budget), so final NEW remains 0/54 overall and 0/4 within A."
            ),
            "cases": a_pairs,
        },
        "recommendation_for_d6": (
            "Treat class A as evidence that premature HANDOFF sometimes interrupts a "
            "trajectory that can briefly enter a handoff-ready regime — but motion/"
            "stability after that point still fails to hold SUCCESS_NEW to the end. "
            "Primary D6 question remains mid-phase motion competence from expert states."
        ),
    }
    write_json(OUT / "D5_CLASSIFICATION_CLARIFICATION.json", clarification)
    return clarification
