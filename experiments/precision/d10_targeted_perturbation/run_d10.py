"""D10 driver — Parts A–C mandatory; Part D only if GO_NO_GO passes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d10_targeted_perturbation.coverage import compare_coverage  # noqa: E402
from experiments.precision.d10_targeted_perturbation.equivalence import (  # noqa: E402
    run_zero_perturbation_equivalence,
)
from experiments.precision.d10_targeted_perturbation.gates import decide_gate  # noqa: E402
from experiments.precision.d10_targeted_perturbation.io_util import write_json  # noqa: E402
from experiments.precision.d10_targeted_perturbation.learner_rollouts import (  # noqa: E402
    collect_learner_deviations,
)
from experiments.precision.d10_targeted_perturbation.m111_audit import audit_m111_bank  # noqa: E402
from experiments.precision.d10_targeted_perturbation.oracle_states import collect_oracle_bank  # noqa: E402
from experiments.precision.d10_targeted_perturbation.paths import (  # noqa: E402
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
)
from experiments.precision.d10_targeted_perturbation.targeted import (  # noqa: E402
    d9_spec_for_family,
    design_targeted_protocol,
    spec_fn_factory,
)
from experiments.precision.d10_targeted_perturbation.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    payload = {
        "generated_utc": utc(),
        "experiment": "D10_targeted_perturbation",
        "manifest": str(MANIFEST_045).replace("\\", "/"),
        "manifest_sha16": sha16(MANIFEST_045),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "d2_out": str(D2_OUT).replace("\\", "/"),
        "rho": RHO,
        "constraints": {
            "ran_ppo": False,
            "ran_grpo": False,
            "ran_dagger": False,
            "changed_architecture": False,
            "changed_codebook": False,
            "changed_rho": False,
            "oracle_fsm_reset": False,
            "used_val_or_sealed_for_design": False,
            "trained_before_gate": False,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def synthesize_answers(master: dict) -> dict[str, str]:
    audit = master.get("learner_audit") or {}
    cov = master.get("coverage") or {}
    gate = master.get("gate") or {}
    m111 = master.get("m111") or {}
    rec = master.get("recoverability") or {}
    phys = cov.get("physical") or {}
    hist = cov.get("temporal_history") or {}

    q1 = (
        f"Train-donor learner events (norm arms): {audit.get('event_counts_norm_only')}; "
        f"by family {audit.get('event_counts_by_family')}. "
        f"Uncovered vs clean expert: n_uncovered="
        f"{(phys.get('clean') or {}).get('n_uncovered_traj')}, "
        f"vs D9={(phys.get('d9') or {}).get('n_uncovered_traj')}."
    )
    q2 = (
        "Yes for physical induction — D9 xfrc wrapper keeps production FSM alive "
        f"(equivalence all_pass={ (master.get('equivalence') or {}).get('all_pass') }). "
        "Targeted pulses can shift pose/contact; they do not reproduce learner action histories."
    )
    imp = cov.get("phys_improvement_d9_to_targeted")
    q3 = (
        f"Physical coverage Δ(mean traj median NN) D9→targeted={imp}; "
        f"uncovered_reduction={cov.get('uncovered_reduction')}. "
        f"Gate new_states={ (gate.get('checks') or {}).get('new_learner_relevant_states') }."
    )
    th_d9 = (hist.get("d9") or {}).get("mean_min_action_hist_l2")
    th_t = (hist.get("targeted") or {}).get("mean_min_action_hist_l2")
    q4 = (
        f"Action-history mean min L2: D9={th_d9}, targeted={th_t}; "
        f"frac_unsupported targeted={(hist.get('targeted') or {}).get('frac_unsupported')}. "
        "Physical similarity does not imply action-history coverage."
    )
    q5 = (
        f"Oracle recoverability: {rec}; "
        f"M111 frac_outside={m111.get('frac_outside_all_balls')} "
        f"mean_wlinf={m111.get('mean_wlinf')}."
    )
    if gate.get("proceed_to_sft") and master.get("train"):
        q6 = f"SFT executed: {master.get('train')}"
    elif gate.get("proceed_to_sft"):
        q6 = "Gates passed but SFT not run in this invocation."
    else:
        q6 = "Not evaluated — coverage/recoverability gate STOP before training."
    if gate.get("stop"):
        q7 = (
            "Yes — evidence favors needing state-consistent / learner-state expert queries "
            "(stateful Oracle refactor or propose/commit API) for valid on-policy supervision; "
            "exogenous xfrc alone does not reproduce learner-induced deviation manifolds "
            f"(reasons: {gate.get('reasons')})."
        )
    else:
        q7 = (
            "Not required solely by this gate; still monitor whether SFT gains transfer. "
            "D8 API gap remains relevant if coverage stays expert-manifold-local."
        )
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6, "q7": q7}


def _pilot_meaningfulness(clean_bank, d9_bank, tgt_bank) -> list[dict]:
    """Compare exit errors / apply across arms on matched ICs."""
    c = {r["traj_id"]: r for r in clean_bank["rows"]}
    d = {r["traj_id"]: r for r in d9_bank["rows"]}
    t = {r["traj_id"]: r for r in tgt_bank["rows"]}
    rows = []
    for tid, tr in t.items():
        cr = c.get(tid) or {}
        dr = d.get(tid) or {}
        de_pos = None
        de_th = None
        if cr.get("exit_e_pos_mm") is not None and tr.get("exit_e_pos_mm") is not None:
            de_pos = abs(float(tr["exit_e_pos_mm"]) - float(cr["exit_e_pos_mm"]))
        if cr.get("exit_dtheta_deg") is not None and tr.get("exit_dtheta_deg") is not None:
            de_th = abs(float(tr["exit_dtheta_deg"]) - float(cr["exit_dtheta_deg"]))
        # also compare path length / n_applied as proxies for mid-episode deviation
        meaningful = bool(
            (tr.get("n_applied") or 0) > 0
            and (
                (de_pos is not None and de_pos > 0.05)
                or (de_th is not None and de_th > 0.05)
                or abs(int(tr.get("n_steps") or 0) - int(cr.get("n_steps") or 0)) > 20
            )
        )
        rows.append(
            {
                "traj_id": tid,
                "family": tr.get("family"),
                "arm": "targeted",
                "n_applied": tr.get("n_applied"),
                "success_new": tr.get("success_new"),
                "d9_applied": dr.get("n_applied"),
                "d9_success": dr.get("success_new"),
                "clean_success": cr.get("success_new"),
                "delta_exit_e_pos_mm": de_pos,
                "delta_exit_dtheta_deg": de_th,
                "meaningful_vs_clean": meaningful,
            }
        )
    write_json(OUT / "PILOT_COMPARISON.json", {"rows": rows})
    return rows


def run(*, skip_learner: bool = False, force_train: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = write_provenance()

    print("=== D10 Part B3: zero-perturbation equivalence ===", flush=True)
    equivalence = run_zero_perturbation_equivalence()
    if not equivalence.get("all_pass"):
        master = {
            "generated": utc(),
            "provenance": prov,
            "equivalence": equivalence,
            "gate": {
                "proceed_to_sft": False,
                "stop": True,
                "reasons": ["Equivalence failed"],
                "checks": {"equivalence": False},
            },
        }
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "D10_MASTER.json", master)
        write_report(master)
        print("*** D10 STOP: equivalence ***", flush=True)
        return master

    if skip_learner and (OUT / "LEARNER_ROLLOUT_ROWS.json").is_file():
        print("=== D10 reuse learner rollouts ===", flush=True)
        lr = json.loads((OUT / "LEARNER_ROLLOUT_ROWS.json").read_text(encoding="utf-8"))
        audit = json.loads((OUT / "LEARNER_DEVIATION_AUDIT.json").read_text(encoding="utf-8"))
        panel = json.loads((OUT / "TRAIN_PANEL.json").read_text(encoding="utf-8"))["trajectories"]
        learner = {"panel": panel, "rows": lr["rows"], "audit": audit}
    else:
        print("=== D10 Part A: learner deviations (train donors) ===", flush=True)
        learner = collect_learner_deviations()

    print("=== D10 Part B: design targeted protocol ===", flush=True)
    designed = design_targeted_protocol(learner["audit"])
    specs = designed["specs"]

    print("=== D10 Part B: Oracle banks clean / d9 / targeted ===", flush=True)
    clean_bank = collect_oracle_bank(learner["panel"], label="clean", spec_fn=None)
    d9_bank = collect_oracle_bank(
        learner["panel"], label="d9", spec_fn=lambda fam, row: d9_spec_for_family(fam)
    )
    tgt_fn = spec_fn_factory(specs)
    targeted_bank = collect_oracle_bank(learner["panel"], label="targeted", spec_fn=tgt_fn)

    # Retry ICs with zero apply using time-based fallback
    retry_panel = [
        r
        for r in learner["panel"]
        if next((x for x in targeted_bank["rows"] if x["traj_id"] == r["traj_id"]), {}).get("n_applied", 0)
        == 0
    ]
    if retry_panel:
        print(f"=== D10 fallback time-trigger retry n={len(retry_panel)} ===", flush=True)
        fb = collect_oracle_bank(
            retry_panel, label="targeted_fallback", spec_fn=spec_fn_factory(specs, use_fallback_start=True)
        )
        # merge: replace zero-apply rows
        by = {r["traj_id"]: r for r in targeted_bank["rows"]}
        for r in fb["rows"]:
            if (r.get("n_applied") or 0) > 0:
                by[r["traj_id"]] = {**r, "label": "targeted"}
        targeted_bank["rows"] = list(by.values())
        targeted_bank["n"] = len(targeted_bank["rows"])
        targeted_bank["n_success"] = sum(1 for r in targeted_bank["rows"] if r["success_new"])
        targeted_bank["n_with_apply"] = sum(
            1 for r in targeted_bank["rows"] if (r.get("n_applied") or 0) > 0
        )
        write_json(OUT / "ORACLE_BANK_TARGETED.json", targeted_bank)

    pilot_rows = _pilot_meaningfulness(clean_bank, d9_bank, targeted_bank)
    recoverability = {
        "n": targeted_bank["n"],
        "n_success": targeted_bank["n_success"],
        "n_with_apply": targeted_bank["n_with_apply"],
        "n_meaningful_vs_clean": sum(1 for r in pilot_rows if r.get("meaningful_vs_clean")),
        "n_failed": targeted_bank["n"] - targeted_bank["n_success"],
    }
    write_json(OUT / "ORACLE_RECOVERABILITY.json", recoverability)

    print("=== D10 Part C: coverage comparison ===", flush=True)
    coverage = compare_coverage(
        learner["rows"],
        {"clean": clean_bank, "d9": d9_bank, "targeted": targeted_bank},
    )
    print("=== D10 Part C: M111 audit ===", flush=True)
    m111 = audit_m111_bank(targeted_bank)

    gate = decide_gate(
        equivalence=equivalence,
        coverage=coverage,
        targeted_bank=targeted_bank,
        m111=m111,
        pilot_rows=pilot_rows,
    )

    coverage_summary = {
        "phys_improvement_d9_to_targeted": coverage.get("phys_improvement_d9_to_targeted"),
        "uncovered_reduction": coverage.get("uncovered_reduction"),
        "clean_mean_nn": (coverage.get("physical") or {}).get("clean", {}).get("mean_traj_median_nn"),
        "d9_mean_nn": (coverage.get("physical") or {}).get("d9", {}).get("mean_traj_median_nn"),
        "targeted_mean_nn": (coverage.get("physical") or {}).get("targeted", {}).get(
            "mean_traj_median_nn"
        ),
    }

    master = {
        "generated": utc(),
        "provenance": prov,
        "equivalence": equivalence,
        "learner_audit": learner["audit"],
        "targeted_protocol_meta": designed["meta"],
        "recoverability": recoverability,
        "coverage": coverage,
        "coverage_summary": coverage_summary,
        "m111": m111,
        "gate": gate,
        "parts_a_c_complete": True,
        "train": None,
    }
    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D10_MASTER.json", master)
    write_report(master)

    if gate.get("stop") and not force_train:
        print("\n*** D10 STOP before training (gate) ***\n", flush=True)
        print("reasons:", gate.get("reasons"), flush=True)
    elif force_train or gate.get("proceed_to_sft"):
        print(
            "*** Gate GO — Part D SFT not auto-implemented in this scaffold; "
            "set up matched SFT separately if desired. ***",
            flush=True,
        )
        # Explicitly do not train unless a future Part D module exists.
        master["train"] = {"status": "skipped_scaffold", "note": "Implement matched SFT only after GO"}
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "D10_MASTER.json", master)
        write_report(master)

    print("D10 →", OUT, flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D10 targeted perturbation coverage gates")
    ap.add_argument("--skip-learner", action="store_true")
    ap.add_argument("--force-train", action="store_true", help="Ignored unless gate GO; SFT scaffold only")
    args = ap.parse_args()
    run(skip_learner=args.skip_learner, force_train=args.force_train)


if __name__ == "__main__":
    main()
