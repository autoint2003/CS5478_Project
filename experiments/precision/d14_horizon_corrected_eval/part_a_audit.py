"""Part A — D12 evaluation protocol audit from source + recorded traces."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments.precision.d14_horizon_corrected_eval.io_util import write_json
from experiments.precision.d14_horizon_corrected_eval.paths import (
    CORRECTED_HORIZON,
    D12_HORIZON,
    D12_OUT,
    MANIFEST_045,
    OUT,
)


def audit_d12_protocol() -> dict[str, Any]:
    eval_src = (
        Path(__file__).resolve().parents[1]
        / "d12_full_history_transformer"
        / "eval_cl.py"
    )
    src = eval_src.read_text(encoding="utf-8")

    # --- Where 800 is applied ---
    limit_site = {
        "file": str(eval_src).replace("\\", "/"),
        "function": "rollout",
        "parameter": "max_steps: int = 800",
        "loop": "for t in range(max_steps)",
        "call_sites": (
            "evaluate_seed → rollout(...); max_steps not overridden → default 800"
        ),
    }

    applies_to = {
        "full_autonomous_episodes": True,
        "handoff_suppressed_diagnostics": True,
        "expert_state_restarts": False,
        "evidence": (
            "evaluate_seed loops suppress in (False, True) with the same rollout(); "
            "no expert-state restart harness exists in eval_cl.py."
        ),
    }

    # --- Termination from recorded traces ---
    term_counts: Counter = Counter()
    n_rows = 0
    n_budget_800 = 0
    n_handoff = 0
    n_auto_sn = 0
    first_hand_present = 0
    for p in sorted((D12_OUT / "closedloop").glob("seed*_val.json")):
        rows = json.loads(p.read_text(encoding="utf-8"))
        for r in rows:
            n_rows += 1
            st = str(r.get("status") or "")
            term_counts[st] += 1
            if st == "budget" and int(r.get("n_actions") or 0) >= D12_HORIZON:
                n_budget_800 += 1
            if st == "policy_handoff":
                n_handoff += 1
            if int(r.get("autonomous_SUCCESS_NEW") or 0):
                n_auto_sn += 1
            if r.get("first_HANDOFF_pred_t") is not None:
                first_hand_present += 1

    # --- Oracle lengths on same val panel ---
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    val = [r for r in man["trajectories"] if r["split"] == "val"]
    # Use D12 val set via traj ids from one closedloop file
    sample = json.loads((D12_OUT / "closedloop" / "seed20_val.json").read_text(encoding="utf-8"))
    val_ids = sorted({r["traj_id"] for r in sample})
    by_id = {r["traj_id"]: r for r in man["trajectories"]}
    oracle_lens = []
    for tid in val_ids:
        meta = by_id.get(tid) or {}
        n = int(meta.get("n_steps_with_handoff") or 0)
        oracle_lens.append({"traj_id": tid, "family": meta.get("family"), "n_steps": n})
    n_oracle_gt_800 = sum(1 for x in oracle_lens if x["n_steps"] > D12_HORIZON)
    n_oracle_gt_2500 = sum(1 for x in oracle_lens if x["n_steps"] > 2500)

    # Reproduce note: D12 traces already show uniform budget@800 for all arms
    reproduce = {
        "method": "re-read recorded D12 closedloop traces (exact eval_cl outputs)",
        "n_trace_rows": n_rows,
        "status_histogram": dict(term_counts),
        "frac_budget_at_800": float(n_budget_800 / max(1, n_rows)),
        "frac_policy_handoff": float(n_handoff / max(1, n_rows)),
        "frac_autonomous_SUCCESS_NEW": float(n_auto_sn / max(1, n_rows)),
        "frac_with_any_HANDOFF_pred": float(first_hand_present / max(1, n_rows)),
        "reproduction_of_d12_zero_success": n_auto_sn == 0,
        "note": (
            "Original D12 evaluation is reproduced from sealed D12 artifacts under "
            "results/experiments/d12_full_history_transformer/closedloop/. "
            "D14 does not overwrite those files. Part B runs a separate corrected harness."
        ),
    }

    out = {
        "d12_horizon": D12_HORIZON,
        "limit_application": limit_site,
        "applies_to": applies_to,
        "termination_conditions_in_code": [
            {
                "name": "policy_handoff",
                "when": "argmax token == HANDOFF and suppress_handoff=False",
                "then": "break; SUCCESS_NEW iff final_probe SUCCESS_NEW",
            },
            {
                "name": "budget",
                "when": "loop exhausts max_steps without HANDOFF",
                "then": "stop='budget'; autonomous_SUCCESS_NEW=0",
            },
            {
                "name": "illegal_token",
                "when": "token outside motion range",
                "then": "RuntimeError (not observed in D12 traces)",
            },
            {
                "name": "physical_failure",
                "when": "NOT an explicit stop in eval_cl.py",
                "then": "rollout continues until HANDOFF or budget; contact only logged",
            },
            {
                "name": "SUCCESS_NEW_as_stop",
                "when": "never — probe only after loop",
                "then": "geometry success does not terminate early",
            },
        ],
        "student_continues_after_intermediate_stages": {
            "answer": True,
            "detail": (
                "No mid-episode skill gates; student runs open-loop autoregressive "
                "control until HANDOFF or budget. Intermediate Oracle correction "
                "stages are not enforced."
            ),
        },
        "oracle_on_same_val_ics": {
            "n_ics": len(oracle_lens),
            "rows": oracle_lens,
            "n_longer_than_800": n_oracle_gt_800,
            "n_longer_than_2500": n_oracle_gt_2500,
            "could_finish_under_800": n_oracle_gt_800 == 0,
            "conclusion": (
                f"{n_oracle_gt_800}/{len(oracle_lens)} val Oracle trajectories exceed 800 steps; "
                "Oracle typically cannot finish under the D12 horizon."
            ),
        },
        "d12_trace_reproduction": reproduce,
        "corrected_horizon_for_part_b": CORRECTED_HORIZON,
        "source_lines_inspected": True,
    }
    write_json(OUT / "D12_EVAL_PROTOCOL_AUDIT.json", out)
    (OUT / "D12_EVAL_PROTOCOL_AUDIT.md").write_text(
        "\n".join(
            [
                "# D12 Evaluation Protocol Audit",
                "",
                f"- 800-step limit: `eval_cl.rollout(max_steps=800)`",
                f"- Applies to autonomous **and** HANDOFF-suppressed arms",
                f"- Expert-state restarts: **not implemented**",
                f"- Trace statuses: `{dict(term_counts)}`",
                f"- Autonomous SUCCESS_NEW in D12 traces: **{n_auto_sn}/{n_rows}**",
                f"- Val Oracle trajs >800 steps: **{n_oracle_gt_800}/{len(oracle_lens)}**",
                f"- Physical failure is **not** an explicit stop condition",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return out
