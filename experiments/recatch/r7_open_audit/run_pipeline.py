"""R7 pipeline: audit → open sweep → regression → go/no-go → train → matched eval."""

from __future__ import annotations

import json
import time

from experiments.recatch.r7_open_audit.audit import run_audit
from experiments.recatch.r7_open_audit.evaluate import evaluate
from experiments.recatch.r7_open_audit.opening_diag import run_diagnostic
from experiments.recatch.r7_open_audit.paths import (
    MAIN_STEPS,
    PROBE_STEPS,
    R7_OUT,
    SMOKE_STEPS,
)
from experiments.recatch.r7_open_audit.tests_regression import run_all
from experiments.recatch.r7_open_audit.train import train


def go_no_go(diag: dict) -> dict:
    sel = diag["selection"]
    phys = diag["phys_dev"]["by_condition"]
    legal18 = phys["legal_tau18"]
    raw2 = phys["raw_tau2"]
    legal2 = phys["legal_tau2"]
    # Meaningful improvement: legal+18 success >> raw historical, and faster than legal+2
    go = bool(
        (legal18["success_before_ground_rate"] or 0) >= 0.8
        and (legal18["success_before_ground_rate"] or 0) >= (raw2["success_before_ground_rate"] or 0) + 0.3
    )
    speedup = None
    if legal2["mean_t_to_need"] and legal18["mean_t_to_need"]:
        speedup = float(legal2["mean_t_to_need"] - legal18["mean_t_to_need"])
    decision = {
        "go": go,
        "chosen_map": sel["map_name"],
        "chosen_tau_open": sel["chosen_tau_open"],
        "legal18_success": legal18["success_before_ground_rate"],
        "raw2_success": raw2["success_before_ground_rate"],
        "legal2_success": legal2["success_before_ground_rate"],
        "t_need_speedup_vs_legal2_s": speedup,
        "physical_model_changed": False,
        "reason": (
            "symmetric ±18 within XML ±50; illegal-qpos legalization is software restore fix, "
            "not pre-open; historical +2 is software-only"
            if go else
            "insufficient opening improvement — do not train"
        ),
    }
    (R7_OUT / "gono.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps(decision, indent=1), flush=True)
    return decision


def main():
    R7_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    audit = run_audit()
    diag = run_diagnostic()
    reg = run_all()
    decision = go_no_go(diag)
    train_out = None
    eval_out = None
    if decision["go"] and reg["all_ok"]:
        # 5k smoke
        train(total_steps=SMOKE_STEPS)
        # 40k probe
        train(total_steps=PROBE_STEPS, resume=R7_OUT / "checkpoints" / "r7_seed20_last.pt")
        # extend to 100k if phys capture improves at 40k
        meta = json.loads((R7_OUT / "train_seed20.json").read_text())
        curve = meta.get("curve") or []
        phys_at_40 = 0.0
        for row in curve:
            if int(row.get("step") or 0) >= PROBE_STEPS:
                phys_at_40 = float((row.get("phys_dev") or {}).get("capture") or 0.0)
        open_at_40 = 0.0
        for row in curve:
            if int(row.get("step") or 0) >= PROBE_STEPS:
                open_at_40 = float((row.get("openable_dev") or {}).get("capture") or 0.0)
        extend = phys_at_40 > 0.0 or open_at_40 >= 0.5
        if extend:
            train(total_steps=MAIN_STEPS, resume=R7_OUT / "checkpoints" / "r7_seed20_last.pt")
        train_out = json.loads((R7_OUT / "train_seed20.json").read_text())
        # Mid-eval without full survival first for speed, then final with survival
        eval_out = evaluate(survival=True)
    summary = {
        "wall_s": time.time() - t0,
        "audit_cause": audit.get("cause_primary"),
        "gono": decision,
        "regression": reg,
        "selection": diag.get("selection"),
        "train_best": None if train_out is None else train_out.get("best"),
        "eval": None if eval_out is None else {
            "R6": eval_out.get("R6"),
            "R7": eval_out.get("R7"),
            "paired": eval_out.get("paired_R6_R7_capture"),
        },
    }
    (R7_OUT / "r7_results.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return summary


if __name__ == "__main__":
    main()
