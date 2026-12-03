"""Seed selection, summaries, answers for D6."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np  # noqa: F401 — used in synthesize_answers

from experiments.precision.d6_d_only_midphase_motion.io_util import write_json
from experiments.precision.d6_d_only_midphase_motion.paths import OUT


def summarize_cl(rows: list[dict]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    out = {}
    for arm, rs in by.items():
        out[arm] = {
            "n": len(rs),
            "autonomous_SUCCESS_NEW": int(sum(int(r.get("autonomous_SUCCESS_NEW") or 0) for r in rs)),
            "diagnostic_final_SUCCESS_NEW": int(
                sum(int(r.get("diagnostic_final_SUCCESS_NEW") or 0) for r in rs)
            ),
            "ever_geom_ready": int(sum(int(r.get("ever_geom_ready") or 0) for r in rs)),
            "ever_diagnostic_ready": int(sum(int(r.get("ever_diagnostic_ready") or 0) for r in rs)),
            "mean_steps": float(np.mean([r.get("n_actions") or 0 for r in rs])),
            "by_family": {},
        }
        fams = defaultdict(list)
        for r in rs:
            fams[r.get("family") or "?"].append(int(r.get("autonomous_SUCCESS_NEW") or 0))
        out[arm]["by_family"] = {f: {"n": len(v), "success": int(sum(v))} for f, v in fams.items()}
    return out


def select_seed(tf_by_seed: dict[int, list], openloop: dict[int, dict], restart: dict) -> dict:
    scores = []
    for seed, rows in tf_by_seed.items():
        a = [r for r in rows if r.get("model") == "A_uniform" and "norm" in r.get("arm", "")]
        b = [r for r in rows if r.get("model") == "B_midphase" and "norm" in r.get("arm", "")]
        sa = sum(int(r.get("autonomous_SUCCESS_NEW") or 0) for r in a)
        sb = sum(int(r.get("autonomous_SUCCESS_NEW") or 0) for r in b)
        ol = openloop.get(seed) or {}
        mid_b = (ol.get("B") or {}).get("midphase_wlinf") or 9.0
        scores.append(
            {
                "seed": seed,
                "val_auto_A": sa,
                "val_auto_B": sb,
                "delta": sb - sa,
                "midphase_wlinf_B": mid_b,
            }
        )
    scores.sort(key=lambda s: (-s["val_auto_B"], -s["delta"], s["midphase_wlinf_B"], s["seed"]))
    payload = {
        "ranking": scores,
        "selected_seed": scores[0]["seed"] if scores else None,
        "criterion": "max val autonomous SUCCESS_NEW(B), then max(B-A), then min midphase openloop wLinf(B)",
    }
    write_json(OUT / "SEED_SELECTION.json", payload)
    return payload


def synthesize_answers(master: dict[str, Any]) -> dict[str, str]:
    rst = master.get("restart_summary") or {}
    overall = rst.get("overall") or {}
    by_ph = rst.get("by_phase") or {}
    hard = sorted(by_ph.items(), key=lambda kv: (kv[1] or {}).get("frac_useful_local", 1.0))
    hard_s = ", ".join(f"{k}:{v.get('frac_useful_local')}" for k, v in hard[:4])

    ol = master.get("openloop_val") or {}
    # average midphase improvement
    deltas = []
    for s, v in ol.items():
        a = (v.get("A") or {}).get("midphase_wlinf")
        b = (v.get("B") or {}).get("midphase_wlinf")
        if a is not None and b is not None:
            deltas.append(a - b)
    cl = master.get("val_cl_summary") or {}
    a_auto = (cl.get("d6_A_uniform_norm") or {}).get("autonomous_SUCCESS_NEW")
    b_auto = (cl.get("d6_B_midphase_norm") or {}).get("autonomous_SUCCESS_NEW")
    a_n = (cl.get("d6_A_uniform_norm") or {}).get("n")
    b_n = (cl.get("d6_B_midphase_norm") or {}).get("n")

    q1 = (
        f"Expert-state restart (horizon 160): useful_local_control frac="
        f"{overall.get('frac_useful_local')}; theta_improved="
        f"{overall.get('frac_theta_improved')}; epos_improved="
        f"{overall.get('frac_epos_improved')}."
    )
    q2 = f"Hardest phases by useful_local_control: {hard_s}"
    q3 = (
        f"Mean midphase wLinf reduction (A-B) across seeds: "
        f"{float(np.mean(deltas)) if deltas else None}."
    )
    q4 = (
        f"Restart/short-horizon transfer: see RESTART_SUMMARY and suppressed geom-ready; "
        f"useful_local={overall.get('frac_useful_local')}."
    )
    q5 = f"Frozen-val autonomous SUCCESS_NEW: A={a_auto}/{a_n}, B={b_auto}/{b_n}."
    # bottleneck
    if (b_auto or 0) <= (a_auto or 0) and (overall.get("frac_useful_local") or 0) < 0.5:
        q6 = (
            "Remaining bottleneck is primarily closed-loop distribution shift plus weak "
            "sustained local control from expert mid-states (model competence on mid-phase "
            "motion), not HANDOFF labeling bugs."
        )
    elif (overall.get("frac_useful_local") or 0) >= 0.5 and (b_auto or 0) <= (a_auto or 0):
        q6 = (
            "Local control from expert states is partially competent; remaining bottleneck "
            "is predominantly closed-loop distribution shift / phase-transition inference "
            "rather than raw mid-phase capacity alone."
        )
    else:
        q6 = (
            "See paired metrics; if B improves auto SUCCESS across seeds, mid-phase sampling "
            "helps; otherwise shift/transition inference remains dominant."
        )
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6}
