"""Detach-state contrast (A vs C) and post-contact summaries."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from experiments.recatch.r5_predetach.paths import R5_OUT
from experiments.recatch.r5_predetach.state import feat_delta


def _rate(rows: list[dict], key: str) -> float | None:
    if not rows:
        return None
    return float(np.mean([bool(r.get(key)) for r in rows]))


def _mean_feat(feats: list[dict], key: str) -> float | None:
    vals = [f[key] for f in feats if f is not None and f.get(key) is not None]
    if not vals:
        return None
    return float(np.mean(np.asarray(vals, float)))


def summarize_arms(arm_a: list[dict], arm_b: list[dict], arm_c: list[dict], arm_d: list[dict]) -> dict:
    R5_OUT.mkdir(parents=True, exist_ok=True)
    a_ok = [r for r in arm_a if r.get("produced_confirmed_detach")]
    c_ok = [r for r in arm_c if r.get("activation_ok")]
    deltas = []
    for ra, rc in zip(arm_a, arm_c):
        if ra.get("ic_id") != rc.get("ic_id"):
            continue
        fa, fc = ra.get("detach_feat"), rc.get("detach_feat")
        if fa and fc:
            d = feat_delta(fa, fc)
            d["ic_id"] = ra["ic_id"]
            d["A_surv"] = ra.get("survival_12s")
            d["C_surv"] = rc.get("survival_12s")
            deltas.append(d)

    # Aggregate delta means (C − A): positive ⇒ nominal detach worse on that metric when "worse" means larger dist/v
    delta_keys = (
        "dist_capture", "t_ground", "reach_vreq", "opening_m", "obj_z",
        "lat", "ax", "v_rel_norm", "w_rel_norm", "v_hand_norm",
    )
    delta_mean = {}
    for k in delta_keys:
        vals = [d[k] for d in deltas if d.get(k) is not None]
        delta_mean[k] = float(np.mean(vals)) if vals else None

    a_feats = [r.get("detach_feat") for r in a_ok]
    c_feats = [r.get("detach_feat") for r in c_ok]

    b_checked = [r for r in arm_b if (r.get("restore_equivalence") or {}).get("checked")]
    b_eq_ok = [
        r for r in b_checked
        if all((r.get("restore_equivalence") or {}).get(k, False)
               for k in ("obs0_match", "act_match", "nobs_match", "reward_match", "term_match"))
    ]
    b_label = [r for r in arm_b if not r.get("skipped")]
    b_label_match = [
        r for r in b_label
        if all((r.get("label_match_A") or {}).values())
    ]

    # Arm D: rates by activation label
    delay_rates: dict[str, dict[str, Any]] = {}
    for row in arm_d:
        for d in row.get("delays") or []:
            lab = d["activation"]
            bucket = delay_rates.setdefault(lab, {
                "n": 0, "n_ok": 0,
                "airborne": 0, "stable": 0, "survival": 0, "retention": 0,
            })
            bucket["n"] += 1
            if d.get("activation_ok"):
                bucket["n_ok"] += 1
            bucket["airborne"] += int(bool(d.get("airborne_recatch")))
            bucket["stable"] += int(bool(d.get("stable_recatch")))
            bucket["survival"] += int(bool(d.get("survival_12s")))
            bucket["retention"] += int(bool(d.get("retention_no_detach")))
    for lab, b in delay_rates.items():
        n = max(b["n"], 1)
        b["airborne_rate"] = b["airborne"] / n
        b["stable_rate"] = b["stable"] / n
        b["survival_rate"] = b["survival"] / n
        b["retention_rate"] = b["retention"] / n

    # Post-contact from A / C rollouts (detail blob or env info fields)
    def _contact_stats(rows: list[dict], tag: str) -> dict:
        vrels = []
        opens = []
        n_contact = 0
        for r in rows:
            fc = r.get("first_contact_detail")
            v = None
            o = None
            if fc:
                v = fc.get("v_rel")
                o = fc.get("opening")
                n_contact += 1
            elif r.get("t_first_contact") is not None or r.get("v_rel_at_contact") is not None:
                n_contact += 1
                v = r.get("v_rel_at_contact")
            if v is not None:
                vrels.append(float(v))
            if o is not None:
                opens.append(float(o))
        return {
            "arm": tag,
            "n_with_contact": n_contact,
            "n": len(rows),
            "v_rel_mean": float(np.mean(vrels)) if vrels else None,
            "opening_at_contact_mean": float(np.mean(opens)) if opens else None,
        }

    out = {
        "n_donors": len(arm_a),
        "arm_A": {
            "airborne_rate": _rate(arm_a, "airborne_recatch"),
            "stable_rate": _rate(arm_a, "stable_recatch"),
            "survival_rate": _rate(arm_a, "survival_12s"),
            "retention_rate": _rate(arm_a, "retention_no_detach"),
            "produced_confirmed_detach_rate": _rate(arm_a, "produced_confirmed_detach"),
            "detach_opening_mean": _mean_feat(a_feats, "opening_m"),
            "detach_dist_mean": _mean_feat(a_feats, "dist_capture"),
            "detach_t_ground_mean": _mean_feat(a_feats, "t_ground"),
            "detach_v_rel_mean": _mean_feat(
                [{"v_rel_norm": float(np.linalg.norm(f["v_rel"]))} for f in a_feats if f and f.get("v_rel") is not None],
                "v_rel_norm",
            ),
            "post_contact": _contact_stats(arm_a, "A"),
        },
        "arm_B": {
            "n_continued": len(b_label),
            "n_skipped": sum(1 for r in arm_b if r.get("skipped")),
            "restore_checked": len(b_checked),
            "restore_full_match": len(b_eq_ok),
            "label_match_A_rate": (len(b_label_match) / len(b_label)) if b_label else None,
            "airborne_rate": _rate(b_label, "airborne_recatch"),
            "stable_rate": _rate(b_label, "stable_recatch"),
            "survival_rate": _rate(b_label, "survival_12s"),
        },
        "arm_C": {
            "activation_ok_rate": _rate(arm_c, "activation_ok"),
            "airborne_rate": _rate(arm_c, "airborne_recatch"),
            "stable_rate": _rate(arm_c, "stable_recatch"),
            "survival_rate": _rate(arm_c, "survival_12s"),
            "retention_rate": _rate(arm_c, "retention_no_detach"),
            "detach_opening_mean": _mean_feat(c_feats, "opening_m"),
            "detach_dist_mean": _mean_feat(c_feats, "dist_capture"),
            "detach_t_ground_mean": _mean_feat(c_feats, "t_ground"),
            "detach_v_rel_mean": _mean_feat(
                [{"v_rel_norm": float(np.linalg.norm(f["v_rel"]))} for f in c_feats if f and f.get("v_rel") is not None],
                "v_rel_norm",
            ),
            "post_contact": _contact_stats(arm_c, "C"),
        },
        "detach_delta_C_minus_A_mean": delta_mean,
        "n_paired_detach_feats": len(deltas),
        "arm_D_by_activation": delay_rates,
    }
    (R5_OUT / "analyze.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return out
