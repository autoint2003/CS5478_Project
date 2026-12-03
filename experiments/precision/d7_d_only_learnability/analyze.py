"""Failure-mode classification and Q1–Q6 answers."""

from __future__ import annotations

from typing import Any


def classify_failure_mode(master: dict[str, Any]) -> dict[str, Any]:
    overfit = master.get("overfit") or {}
    gate = (overfit.get("gate") or {})
    mem = master.get("memorize") or {}
    restart = master.get("insample_restart") or {}
    obs = master.get("observability") or {}
    audit = master.get("audit") or {}

    of_acc = float(((overfit.get("final_metrics") or {}).get("token_acc")) or 0)
    of_resid = float(((overfit.get("final_metrics") or {}).get("resid_mse")) or 9)
    of_w = (overfit.get("final_metrics") or {}).get("mean_wlinf_vs_encoded")

    mem_final = mem.get("final_metrics") or {}
    mem_acc = float(mem_final.get("token_acc") or 0)
    mem_w = mem_final.get("mean_wlinf_vs_encoded")

    supp = restart.get("tf_suppressed_H160") or {}
    useful = float(supp.get("frac_useful_local") or 0)

    modes = {
        "A_optimization_failure": False,
        "B_trajectory_fitting_failure": False,
        "C_closed_loop_robustness_failure": False,
        "D_generalization_failure": False,
        "E_temporal_observability_limitation": False,
    }
    notes = []

    # Encoded wL∞ floor under tanh residual is typically ~0.05–0.12 even at perfect tokens;
    # do not require wlinf < 0.08 to declare strong teacher-forced fit.
    strong_tf = mem_acc >= 0.95 or (gate.get("passed") and of_acc >= 0.95 and mem_acc >= 0.90)

    if not gate.get("passed", False) and of_acc < 0.9:
        modes["A_optimization_failure"] = True
        notes.append("Fixed minibatch did not reach token-acc/resid gates.")
    elif gate.get("passed") and mem_acc < 0.85 and mem.get("n_updates"):
        modes["B_trajectory_fitting_failure"] = True
        notes.append("Windows fit but full-trajectory memorization token-acc remains low.")
    elif strong_tf and useful < 0.5:
        modes["C_closed_loop_robustness_failure"] = True
        notes.append(
            "In-sample teacher-forced prediction is strong (near-perfect token acc), but "
            "expert-state restarts show weak useful local control — closed-loop compounding / "
            "distribution shift under the model's own actions."
        )
    elif strong_tf and useful >= 0.5:
        modes["D_generalization_failure"] = True
        notes.append(
            "In-sample fit and local control adequate; D6 showed no val SUCCESS gains — generalization."
        )

    # Observability suggestive
    conflict_rate = float(obs.get("conflict_rate_among_histories") or 0)
    if conflict_rate > 0.01 or int(obs.get("n_phase_disagreements") or 0) > 0:
        modes["E_temporal_observability_limitation"] = True
        notes.append(
            "Suggestive: quantized short histories collide across phases/tokens; FSM not in inputs."
        )

    # Primary mode
    primary = "undetermined"
    for key in (
        "A_optimization_failure",
        "B_trajectory_fitting_failure",
        "C_closed_loop_robustness_failure",
        "D_generalization_failure",
    ):
        if modes[key]:
            primary = key
            break
    if primary == "undetermined" and modes["E_temporal_observability_limitation"]:
        primary = "E_temporal_observability_limitation"

    # Decision
    if modes["A_optimization_failure"]:
        next_step = 1
        next_text = (
            "Fix implementation or optimization problems — even fixed minibatches cannot be fitted."
        )
    elif modes["B_trajectory_fitting_failure"]:
        next_step = 2
        next_text = (
            "Test model capacity or temporal representation — small windows fit but complete "
            "trajectories do not (chunk PE / context reset are first suspects)."
        )
    elif modes["C_closed_loop_robustness_failure"]:
        next_step = 4
        next_text = (
            "Design state-consistent DAgger with Oracle hidden FSM accounted for — do not query "
            "a freshly initialized Oracle on arbitrary learner states as valid labels."
        )
    elif modes["D_generalization_failure"]:
        next_step = 3
        next_text = (
            "Expand diverse Oracle training coverage — in-sample control works but validation "
            "generalization is weak (D6)."
        )
    else:
        next_step = 2
        next_text = (
            "Reassess capacity/temporal representation with longer budgets; evidence incomplete."
        )

    # Audit caveat
    align = (audit.get("alignment") or {})
    if align.get("blocks_fitting_encoded_targets"):
        next_step = 1
        next_text = "Alignment audit found ISSUE items — fix before capacity claims."

    return {
        "modes": modes,
        "primary": primary,
        "notes": notes,
        "recommended_next_step": next_step,
        "recommended_next_text": next_text,
        "diagnostics": {
            "overfit_token_acc": of_acc,
            "overfit_resid_mse": of_resid,
            "overfit_wlinf_enc": of_w,
            "memorize_token_acc": mem_acc,
            "memorize_wlinf_enc": mem_w,
            "restart_useful_local_H160": useful,
            "observability_conflict_rate": conflict_rate,
        },
    }


def synthesize_answers(master: dict[str, Any]) -> dict[str, str]:
    overfit = master.get("overfit") or {}
    mem = master.get("memorize") or {}
    restart = master.get("insample_restart") or {}
    fm = master.get("failure_mode") or {}
    of = overfit.get("final_metrics") or {}
    mf = mem.get("final_metrics") or {}
    supp = restart.get("tf_suppressed_H160") or {}

    q1 = (
        f"Fixed-minibatch overfit: token_acc={of.get('token_acc')}, resid_mse={of.get('resid_mse')}, "
        f"wlinf_vs_encoded={of.get('mean_wlinf_vs_encoded')}, gate_passed={((overfit.get('gate') or {}).get('passed'))}."
    )
    if master.get("memorize") is None and not ((overfit.get("gate") or {}).get("passed")):
        q2 = "Skipped — Part2 gate failed (trajectory memorization not run)."
    else:
        q2 = (
            f"Full-traj memorize: token_acc={mf.get('token_acc')}, resid_mse={mf.get('resid_mse')}, "
            f"wlinf_vs_encoded={mf.get('mean_wlinf_vs_encoded')}, updates={mem.get('n_updates')}."
        )
    q3 = (
        f"In-sample restart (suppressed H=160): useful_local={supp.get('frac_useful_local')}, "
        f"theta_improved={supp.get('frac_theta_improved')}, epos_improved={supp.get('frac_epos_improved')}, "
        f"contact_loss={supp.get('frac_contact_loss')}."
    )
    # Q4: compare train memorize vs D6 val weakness
    q4 = (
        "If memorize token_acc is high but D6 val CL stays ~1/27, failures are mainly on unseen "
        "closed-loop states (distribution shift). If memorize/restart already weak on train trajs, "
        "failures are already present on training trajectories."
    )
    if mf.get("token_acc") and float(mf["token_acc"]) >= 0.9 and float(supp.get("frac_useful_local") or 0) < 0.5:
        q4 = (
            "Teacher-forced fit on train trajs is strong, but in-sample restarts still weak → "
            "failures already on training trajectories under closed-loop compounding (not only unseen ICs)."
        )
    elif mf.get("token_acc") and float(mf["token_acc"]) >= 0.9 and float(supp.get("frac_useful_local") or 0) >= 0.5:
        q4 = (
            "In-sample prediction and local control are adequate; residual weakness is primarily "
            "held-out / validation generalization (consistent with D6)."
        )
    elif of.get("token_acc") and float(of["token_acc"]) < 0.9:
        q4 = "Failures begin at optimization/fitting of supervised targets — before held-out generalization."

    q5 = (
        f"Primary mode={fm.get('primary')}; modes={fm.get('modes')}; "
        f"notes={fm.get('notes')}."
    )
    q6 = f"Next step ({fm.get('recommended_next_step')}): {fm.get('recommended_next_text')}"
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6}
