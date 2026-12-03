"""Part C5 — mandatory go/no-go before any SFT."""

from __future__ import annotations

from typing import Any

from experiments.precision.d10_targeted_perturbation.io_util import write_json
from experiments.precision.d10_targeted_perturbation.paths import OUT


def decide_gate(
    *,
    equivalence: dict,
    coverage: dict,
    targeted_bank: dict,
    m111: dict,
    pilot_rows: list[dict],
) -> dict[str, Any]:
    reasons = []
    checks = {}

    checks["equivalence"] = bool(equivalence.get("all_pass"))
    if not checks["equivalence"]:
        reasons.append("Zero-perturbation equivalence failed")

    phys_imp = coverage.get("phys_improvement_d9_to_targeted")
    unc_red = coverage.get("uncovered_reduction")
    tgt_phys = (coverage.get("physical") or {}).get("targeted") or {}
    d9_phys = (coverage.get("physical") or {}).get("d9") or {}
    # Meaningful coverage: reduce mean NN or uncovered trajs by ≥15% relative, or absolute NN drop ≥0.03
    meaningful = False
    if phys_imp is not None and phys_imp >= 0.03:
        meaningful = True
    if unc_red is not None and unc_red >= 1:
        meaningful = True
    if d9_phys.get("mean_traj_median_nn") and tgt_phys.get("mean_traj_median_nn"):
        rel = 1.0 - float(tgt_phys["mean_traj_median_nn"]) / max(
            1e-9, float(d9_phys["mean_traj_median_nn"])
        )
        if rel >= 0.15:
            meaningful = True
    checks["new_learner_relevant_states"] = meaningful
    if not meaningful:
        reasons.append(
            "Targeted perturbations did not meaningfully improve learner-state coverage vs D9"
        )

    n_succ = int(targeted_bank.get("n_success") or 0)
    n = int(targeted_bank.get("n") or 0)
    n_app = int(targeted_bank.get("n_with_apply") or 0)
    recover_frac = n_succ / max(1, n_app if n_app else n)
    checks["oracle_recover_frac"] = recover_frac
    checks["oracle_recover_ok"] = recover_frac >= 0.4 and n_app >= max(2, n // 3)
    if not checks["oracle_recover_ok"]:
        reasons.append(
            f"Oracle recoverability insufficient (success/applied={recover_frac:.2f}, n_applied={n_app})"
        )

    # Distinct from D9: at least some episodes with apply and different exit errors
    distinct = 0
    for r in pilot_rows:
        if r.get("arm") != "targeted":
            continue
        if (r.get("n_applied") or 0) > 0 and r.get("meaningful_vs_clean"):
            distinct += 1
    checks["distinct_states"] = distinct >= max(2, n // 4)
    if not checks["distinct_states"]:
        reasons.append("Too few targeted episodes with meaningful physical deviation vs clean")

    frac_out = m111.get("frac_outside_all_balls")
    mean_w = m111.get("mean_wlinf")
    checks["m111_ok"] = (frac_out is not None and frac_out <= 0.15) and (
        mean_w is not None and mean_w <= 0.35
    )
    if not checks["m111_ok"]:
        reasons.append(
            f"M111 rho=0.45 expressivity weak (frac_outside={frac_out}, mean_wlinf={mean_w})"
        )

    # Supervision validity assumed if equivalence + episodes have steps
    checks["valid_supervision"] = all(int(r.get("n_steps") or 0) > 10 for r in targeted_bank.get("rows") or [])
    if not checks["valid_supervision"]:
        reasons.append("Some targeted episodes too short for supervision")

    proceed = all(
        [
            checks["equivalence"],
            checks["new_learner_relevant_states"],
            checks["oracle_recover_ok"],
            checks["distinct_states"],
            checks["m111_ok"],
            checks["valid_supervision"],
        ]
    )
    gate = {
        "proceed_to_sft": proceed,
        "stop": not proceed,
        "checks": checks,
        "reasons": reasons,
        "phys_improvement_d9_to_targeted": phys_imp,
        "uncovered_reduction": unc_red,
    }
    write_json(OUT / "GO_NO_GO.json", gate)
    return gate
