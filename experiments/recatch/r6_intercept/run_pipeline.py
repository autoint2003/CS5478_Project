"""R6 pipeline: audit → tests → generate → curriculum → analytic diag → train → eval → finalize."""

from __future__ import annotations

import json

from experiments.recatch.r6_intercept.analytic_diag import run_diagnostic
from experiments.recatch.r6_intercept.audit import write_audit
from experiments.recatch.r6_intercept.curriculum import build_curriculum
from experiments.recatch.r6_intercept.evaluate import evaluate
from experiments.recatch.r6_intercept.finalize import finalize
from experiments.recatch.r6_intercept.generate import generate_physical
from experiments.recatch.r6_intercept.paths import MAIN_STEPS, PROBE_STEPS, R6_OUT, SMOKE_STEPS
from experiments.recatch.r6_intercept.tests_regression import main as run_tests
from experiments.recatch.r6_intercept.train import train


def main():
    R6_OUT.mkdir(parents=True, exist_ok=True)
    write_audit()
    try:
        run_tests()
    except SystemExit as e:
        if int(getattr(e, "code", 1) or 1) != 0:
            print(json.dumps({"stopped": True, "reason": "regression_failed"}), flush=True)
            raise

    generate_physical()
    build_curriculum()
    diag = run_diagnostic(n=16)
    if diag.get("n_capture_states", 0) == 0:
        print(json.dumps({"warn": "no_capture_states_for_analytic_diag_default_c2"}), flush=True)

    print(json.dumps({"stage": "smoke", "steps": SMOKE_STEPS}), flush=True)
    train(total_steps=SMOKE_STEPS)
    print(json.dumps({"stage": "probe", "steps": PROBE_STEPS}), flush=True)
    train(total_steps=PROBE_STEPS, resume=R6_OUT / "checkpoints" / "r6_seed20_last.pt")
    print(json.dumps({"stage": "main", "steps": MAIN_STEPS}), flush=True)
    train(total_steps=MAIN_STEPS, resume=R6_OUT / "checkpoints" / "r6_seed20_last.pt")

    # Extension gate: only if openable capture improved vs step 0 and not stagnating
    tr = json.loads((R6_OUT / "train_seed20.json").read_text())
    curve = tr.get("curve") or []
    extend = False
    if len(curve) >= 2:
        c0 = (curve[0].get("openable_dev") or {}).get("capture") or 0.0
        c1 = (curve[-1].get("openable_dev") or {}).get("capture") or 0.0
        r1 = (curve[-1].get("openable_dev") or {}).get("recoverable") or 0.0
        extend = (c1 >= c0 + 0.05) and (c1 >= 0.15 or r1 >= 0.08)
    print(json.dumps({"extension_justified": extend}), flush=True)
    if extend:
        from experiments.recatch.r6_intercept.paths import EXT_STEPS
        train(total_steps=EXT_STEPS, resume=R6_OUT / "checkpoints" / "r6_seed20_last.pt")

    evaluate(fresh=False)
    # Fresh panel if openable_dev shows meaningful capture
    tr = json.loads((R6_OUT / "train_seed20.json").read_text())
    last = (tr.get("curve") or [{}])[-1]
    if ((last.get("openable_dev") or {}).get("capture") or 0) >= 0.15:
        evaluate(fresh=True)
    finalize()
    print(json.dumps({"r6_done": True}), flush=True)


if __name__ == "__main__":
    main()
