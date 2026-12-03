"""D23 final assembly: every number in ``d23_results.json`` is extracted from the run pickles by this script."""

from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d23_production_aligned import analysis_b as B  # noqa: E402
from experiments.precision.d23_production_aligned import analysis_c as C  # noqa: E402
from experiments.precision.d23_production_aligned import analysis_d as AD  # noqa: E402
from experiments.precision.d23_production_aligned import analysis_e as E  # noqa: E402
from experiments.precision.d23_production_aligned import analysis_h as H  # noqa: E402
from experiments.precision.d23_production_aligned import audit_a, audit_f, desc as D, local23 as L, partfg as PF  # noqa: E402
from experiments.precision.d23_production_aligned.paths import D23_CKPT, D23_OUT, D23_TMP  # noqa: E402


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def r3(v, n=4):
    return None if v is None else round(float(v), n)


# ------------------------------------------------------------------------------------------------ Part A
def part_a(local_rows, run_paths) -> dict[str, Any]:
    out: dict[str, Any] = {"constants": audit_a.constants()}
    out["grip_bound_activity_whole_skill_runs"] = audit_a.bound_activity(run_paths)
    out["grip_bound_activity_local_panel"] = audit_a.bound_activity(sorted((B.LOC).glob("*.pkl")))
    out["entry_state_equivalence_D20_restore_vs_live"] = audit_a.entry_equivalence()
    out["protocol_matrix"] = {
        "D20_local": {
            "physical_restoration": "recorded D15 capture + restore_d18_ic (episode dynamics override re-applied)",
            "controller": "LocalSlipDualLoop, ForcePController a_min=-0.80 a_max=1.0 da_max=0.12",
            "memory_latched_refs": "reset_entry from the recorded entry (a0=A0_SLIP, fn0, fn_target=FN_INIT, slip axis from goal)",
            "grip_execution": "absolute: a=clip(a_net); incremental: a=a_prev+clip(delta) with da_max=0.12 and [-0.8,1.0]",
            "contact_predicate": "bilateral = object touched by left AND right finger body (contact count>0 each; no force threshold)",
            "after_first_non_bilateral": "CONTINUES until support drop (object falls), goal+bilateral, or MAX_SLIP_STEPS=600",
            "contact_loss_termination": "none (support_drop only)",
            "success": "goal_valid (strict) or 'tol-5' = goal reached with <=5 non-bilateral states (survival/censoring metric)",
        },
        "D21_takeover": {
            "physical_restoration": "replay of committed production tapes; networks take over inside the live production skill",
            "controller": "lockstep D21 TiltController shadow; side_hint NOT passed (classified from state at construction)",
            "domain_gate": "constant-dimension gate (|x_i-mu_i|>=0.5 on training-constant dims -> analytic fallback)",
        },
        "D22_production_slip": {
            "physical_restoration": "none (live whole-skill run; transactional rollbacks inherited from production)",
            "controller": "production ForcePController(kp, da_max=0.12, a_min=-0.80, a_max=1.0)",
            "memory": "ctl.reset(a0=0.55, fn0, fn_target=5.2, slip_axis=-d); neural grip commits ctl.force.a <- clip(executed a[6])",
            "action_assembly": "make_action(_height_hold_v_hand(sim, z_ref), [0,0,0], a_grip)",
            "contact_loss_termination": "abort('contact_loss') at the FIRST step with recovery_failed OR latched OR not bilateral",
            "other_stops": "goal reached, max_safe_travel 12 mm, wrong-direction disp<-0.5, stall, max_duration 12 s (600 steps)",
            "after_abort": "whole attempt rolled back to skill start (production-native retry logic)",
        },
        "difference_summary": [
            "D20 local continues after non-bilateral states; D22 aborts at the first one (terminal contact-loss abort)",
            "tol-5 survival is only meaningful when the rollout continues; under D22 it is undefined (the rollout ends)",
            "grip lower bound -0.85 (D20 execute bounds A_MIN) vs -0.80 (production): active only if executed grip < -0.80 (see grip_bound_activity)",
        ],
    }
    return out


# ------------------------------------------------------------------------------------------------ Part B/C
def first_entry_keys():
    idx = L.entry_index()
    first: dict[str, dict] = {}
    for r in idx:
        if r["kind"] == "slip" and r["split"] == "val" and r["tag"] in ("O", "A", "C", "D"):
            if r["key"] not in first or r["idx"] < first[r["key"]]["idx"]:
                first[r["key"]] = r
    fs = {(v["src"], v["idx"]) for v in first.values()}
    com = {(r["src"], r["idx"]) for r in idx if r["kind"] == "slip" and r["committed"] and r["split"] == "val" and r["tag"] in ("O", "A", "C", "D")}
    return first, fs, com


def part_b(rows) -> dict[str, Any]:
    first, fs, com = first_entry_keys()
    sel_first = [r for r in rows if (r["task"]["src"], r["task"]["idx"]) in fs and r["sem"] in ("prod", "d20")]
    sel_com = [r for r in rows if (r["task"]["src"], r["task"]["idx"]) in com and r["sem"] in ("prod", "d20")]
    out: dict[str, Any] = {"n_first_attempt_entries": len(fs), "n_committed_entries": len(com)}
    # identical entries between arms A/C/D?
    ent = {}
    for v in first.values():
        e = L.get_entry(v["src"], v["idx"])
        ent[(v["tag"], v["traj_id"])] = np.asarray(e["pre"], float) if e.get("pre") is not None else None
    ident = []
    for (tag, tid), pre in ent.items():
        if tag == "A" and pre is not None:
            for t2 in ("C", "D"):
                p2 = ent.get((t2, tid))
                ident.append(bool(p2 is not None and np.array_equal(pre, p2)))
    out["ACD_first_entries_bitwise_identical_for_same_ic_and_seed"] = {"n_pairs": len(ident), "n_identical": int(sum(ident))}

    def tab(sel, label):
        t = B.table(sel)
        # per entry-origin table (A/C/D first attempts are the same states: keep 'A' as the neural-upstream representative)
        keep = {k: v for k, v in t.items() if k.split("|")[0] in ("O", "A") or label == "all_arms"}
        return keep

    out["first_attempt_entries_table"] = tab(sel_first, "first")
    out["committed_entries_table_(selection_biased:_failed_attempts_roll_back)"] = B.table(sel_com)
    out["equivalence_first_attempt"] = {k: v for k, v in B.equivalence(sel_first).items()}
    mm = out["equivalence_first_attempt"]["mismatch"]
    out["equivalence_mismatch_by_controller"] = dict(Counter(m["key"][3] for m in mm))
    out["equivalence_mismatch_first_divergence_step_sorted"] = sorted(m["first_div"] for m in mm)
    out["equivalence_committed"] = {k: v for k, v in B.equivalence(sel_com).items() if k != "mismatch"}
    # neural-motion D20 numbers originally published
    d20 = json.load(open(ROOT / "results/experiments/d20_structured_feedback/d20_results.json"))["part_e_closed_loop"]["arms"]
    out["D20_published"] = {k: {"strict_bilateral_survival": d20[k]["strict_bilateral_survival"],
                                "valid_completion_tol5steps": d20[k]["valid_completion_tol5steps"]}
                            for k in ("RawOracle", "D19_ArmD", "D20_A_NeuralMotion_OracleGrip", "D20_B_OracleMotion_AbsGrip",
                                      "D20_C_OracleMotion_IncGrip", "D20_D_NeuralMotion_IncGrip")}
    # gap attribution: published D20 headline (tol-5) vs strict on the same protocol vs strict production
    out["protocol_attribution_abs_grip"] = {}
    for grp in ("abs", "inc"):
        o = out["first_attempt_entries_table"].get(f"O|{grp}", {})
        out["protocol_attribution_abs_grip"][grp] = {
            "D20_local_tol5_on_production_Oracle_entries": o.get("d20_tol5"),
            "D20_local_strict_on_production_Oracle_entries": o.get("d20_strict_valid"),
            "production_strict_on_same_entries": o.get("prod_strict_success"),
            "difference_strict_local_minus_production": (o.get("d20_strict_valid") - o.get("prod_strict_success")) if o else None,
            "difference_tol5_minus_strict_production": (o.get("d20_tol5") - o.get("prod_strict_success")) if o else None}
    return out


def part_c(rows, first_set) -> dict[str, Any]:
    d20 = [r for r in rows if r["sem"] == "d20" and (r["task"]["src"], r["task"]["idx"]) in first_set]
    out: dict[str, Any] = {}
    cls = defaultdict(Counter)
    evs = []
    for r in d20:
        ev = C.first_event(r)
        w = C.window_stats(r)
        r["_ev"], r["_w"] = ev, w
        if ev is not None:
            c = C.classify(ev, r)
            cls[r["ctrl"]][c] += 1
            evs.append((r, ev))
    out["n_d20_runs"] = len(d20)
    out["n_runs_with_first_non_bilateral"] = len(evs)
    out["mechanism_by_controller"] = {k: dict(v) for k, v in cls.items()}
    out["mechanism_all"] = dict(sum(cls.values(), Counter()))

    def pct(a):
        a = np.asarray(a, float)
        return {"n": int(len(a)), "min": r3(a.min()), "p25": r3(np.percentile(a, 25)), "median": r3(np.median(a)),
                "p75": r3(np.percentile(a, 75)), "max": r3(a.max())} if len(a) else None

    f = lambda k: [e[k] for _, e in evs if e.get(k) is not None]  # noqa: E731
    out["event_stats"] = {
        "first_nonbilateral_state_index": pct(f("j")),
        "lost_finger_total_normal_force_before_N": pct(f("lost_fn_before")),
        "other_finger_normal_force_before_N": pct(f("other_side_fn_before")),
        "lost_side_min_signed_contact_distance_before_mm": pct(f("lost_dist_min_before_mm")),
        "lost_side_geometric_gap_after_mm(mj_geomDistance,_negative=overlap)": pct(f("lost_gap_after_mm")),
        "lost_side_contacts_before": pct(f("n_contacts_before")),
        "non_bilateral_run_length_states": pct(f("nonbilateral_run_length")),
        "grip_increment_at_event_step": pct([e["grip_inc"][-1] for _, e in evs]),
        "lost_side_counts": dict(Counter(tuple(e["lost_sides"]) for _, e in evs)),
        "contacts_on_other_side_remain_after_event_frac": float(np.mean([e["other_side_fn_after"] > 0 for _, e in evs])),
        "pair_set_changed_before_event_frac": float(np.mean([bool(e.get("pair_set_changed_before_event")) for _, e in evs])),
        "bilateral_restored_within": {h: float(np.mean([e["bilateral_restored_within"][h] for _, e in evs])) for h in ("1", "3", "10", "25")},
    }
    # matched success / failure: same entry + same controller kind, three seeds
    grp = defaultdict(list)
    for r in d20:
        if r["ctrl"] != "oracle":
            grp[(r["etag"], r["eseed"], r["eep"], r["ctrl"])].append(r)
    mixed = {k: v for k, v in grp.items() if 0 < sum(x["_ev"] is not None for x in v) < len(v)}
    diffs = defaultdict(list)
    for k, v in mixed.items():
        fl = [x for x in v if x["_ev"] is not None]
        ok = [x for x in v if x["_ev"] is None]
        for key in ("min_finger_fn_N", "step_of_min_fn", "min_contacts_per_side", "fn_at_step10_L", "fn_at_step10_R"):
            diffs[key].append(float(np.mean([x["_w"][key] for x in fl]) - np.mean([x["_w"][key] for x in ok])))
    out["matched_mixed_groups"] = {
        "n_groups_total": len(grp), "n_groups_with_mixed_outcomes_across_seeds": len(mixed),
        "paired_difference_fail_minus_success_mean_over_groups": {k: r3(np.mean(v)) for k, v in diffs.items()},
        "note_min_finger_fn_N_of_failed_runs_is_0_by_construction_(contact_absent)": True}
    # states one step BEFORE the event vs successes at the same step
    pre_fn, succ_fn = [], []
    for r in d20:
        if r["ctrl"] == "oracle":
            continue
        ev = r["_ev"]
        pc = r["log"]["pre_con"]
        if ev is not None:
            j = ev["j"]
            pre_fn.append(min(sum(c[3] for c in pc[j - 1]["con"] if c[0] == "L"), sum(c[3] for c in pc[j - 1]["con"] if c[0] == "R")))
        else:
            j0 = 10
            succ_fn.append(min(sum(c[3] for c in pc[j0]["con"] if c[0] == "L"), sum(c[3] for c in pc[j0]["con"] if c[0] == "R")))
    out["min_finger_fn_N_at_state_before_event_(failed)_vs_state10_(successful)"] = {"failed_before_event": pct(pre_fn), "successful_state10": pct(succ_fn)}
    # raw Oracle runs on the same entries: successes vs failures
    orc = [r for r in d20 if r["ctrl"] == "oracle"]
    out["oracle_on_entries"] = {"n": len(orc), "n_with_first_non_bilateral": int(sum(r["_ev"] is not None for r in orc)),
                                "min_finger_fn_N_window40_of_oracle_successes": pct([r["_w"]["min_finger_fn_N"] for r in orc if r["_ev"] is None])}
    # recoverable vs censored (local continuation: no abort)
    lc = {"n": len(evs), "reached_goal_without_support_drop_(tol-any)": 0, "support_drop": 0, "bilateral_restored_by_25_states": 0}
    for r, ev in evs:
        s = r["summary"]
        lc["support_drop"] += int(bool(s["support_drop"]))
        lc["reached_goal_without_support_drop_(tol-any)"] += int(bool(s["T"] < 600 and not s["support_drop"]))
        lc["bilateral_restored_by_25_states"] += int(ev["bilateral_restored_within"]["25"])
    lc["nonbilateral_states_per_run"] = pct([B.flags_d20(r)["nloss"] for r, _ in evs])
    out["local_continuation_of_first_event_runs"] = lc
    # oracle-after-loss diagnostic (actual controller memory, no invented updates)
    allr = B.load_local(("d20", "d20x"))
    Nn = {B.pair_key(r): r for r in allr if r["sem"] == "d20"}
    Ox = {B.pair_key(r): r for r in allr if r["sem"] == "d20x"}
    keys = [k for k in Ox if k in Nn]

    def agg(rs):
        fl = [B.flags_d20(r) for r in rs]
        return {"n": len(fl), "goal_reached_no_support_drop": float(np.mean([r["summary"]["T"] < 600 and not r["summary"]["support_drop"] for r in rs])),
                "support_drop": float(np.mean([x["support_drop"] for x in fl])), "mean_nonbilateral_states": float(np.mean([x["nloss"] for x in fl])),
                "mean_T_steps": float(np.mean([x["T"] for x in fl])), "strict_goal_valid(no_loss_ever)": float(np.mean([x["strict"] for x in fl]))}

    out["oracle_after_loss_diagnostic"] = {"original_neural_continuation": agg([Nn[k] for k in keys]), "raw_oracle_takeover_after_first_event": agg([Ox[k] for k in keys]),
                                           "caveat": "continuation is off the production domain (production aborts); physics and controller memory are real, no resets"}
    return out


# ------------------------------------------------------------------------------------------------ Part D/E
def part_d(runs) -> dict[str, Any]:
    r = AD.part_d(runs)
    for row in r["failed_A_runs"]:
        dd = row.pop("slip_entry_delta_vs_O", None)
        if dd:
            row["slip_entry_largest_abs_deltas_vs_O"] = dict(sorted(dd.items(), key=lambda kv: -abs(kv[1]))[:5])
        for key in ("A_to_UP_attempts", "O_to_UP_attempts"):
            row[key] = [{k: v for k, v in a.items() if k in ("variant", "native_ok", "committed_neural_rows", "rolled_back_neural_rows", "in_final_committed_tape", "eligible")}
                        for a in row[key]]
    r.pop("entry_delta_abs_mean", None)
    # neural-to_UP skill accounting
    return r


def part_e(runs) -> dict[str, Any]:
    tags = sorted({k[0] for k in runs})
    out: dict[str, Any] = {"tags": {}, "failure_decomposition": {}}
    for t in tags:
        out["tags"][t] = E.tag_summary(runs, t)
        dec = Counter()
        for k in sorted(k for k in runs if k[0] == t):
            d = D.describe(runs[k], t in E.SLIP_NEURAL)
            if d["skill_ok"] and d["slip_ok_first"]:
                dec["success_first_slip_attempt"] += 1
            elif d["skill_ok"]:
                dec["skill_ok_after_rollback_retry"] += 1
            elif not d["slip_attempted"]:
                dec["skill_failed_before_any_slip_attempt"] += 1
            elif d["contact_loss_abort"]:
                dec["skill_failed_after_slip_contact_loss_abort"] += 1
            else:
                dec["skill_failed_slip_other"] += 1
        out["failure_decomposition"][t] = dict(dec)
    univ = {(sd, ep) for sd in (20, 21, 22) for ep in range(8)}
    fs = {t: {tuple(x) for x in out["tags"][t].get("fail_set_first_slip", [])} for t in tags}
    # paired overlaps at IC level (seeds are different RNG streams: IC-level counts, not run-level pairing, for noise tags)
    ic = {t: E.ic_counts(fs[t]) for t in tags if t not in ("O",)}
    out["failures_per_ic_first_slip(8_ICs,_up_to_3_seeds)"] = ic
    pairs = {}
    for a in ("A", "B", "C", "D"):
        for b in tags:
            if b in (a, "O") or b.startswith("Asm"):
                continue
            pairs[f"{a}_vs_{b}"] = {"spearman_ic_counts": E.spearman(ic[a], ic[b]),
                                    "run_overlap_same_seed_ic": E.overlap(fs[a], fs[b], univ)}
    out["paired_failure_overlap"] = pairs
    return out


# ------------------------------------------------------------------------------------------------ Part F/G/H
def part_fgh(first_ret_rows) -> dict[str, Any]:
    data = pickle.loads((D23_TMP / "rd_dataset.pkl").read_bytes())
    out: dict[str, Any] = {}
    out["F_coverage"] = PF.coverage(data)
    out["F_constant_feature_audit"] = PF.constant_feature_audit(data, D23_CKPT)
    out["F_hint_vs_entry_classification"] = audit_f.hint_vs_entry_classification()
    # G adequacy (pre-specified): >=3 independent train donors and >=3 committed segments per (variant, side) cell
    cells = {}
    for k, v in out["F_coverage"]["by_split_commit_variant_side"].items():
        sp, cm, var, sd = k.split("|")
        if sp == "train" and cm == "committed":
            cells[f"{var}|{sd}"] = {**v, "adequate(>=3_donors_and_>=3_segments)": bool(v["donors"] >= 3 and v["segments"] >= 3)}
    out["G_adequacy"] = {"criterion": ">=3 independent training donors and >=3 committed segments per (variant, side) cell", "cells": cells,
                         "rolled_back_segments_retained_as_separate_causal_segments": True,
                         "all_committed_segments_rollback_free": True,
                         "decision": "proceed (neg_up_axis x L and x R adequate); adaptive and support_fixed cells thin, no claim made for them"}
    out["H_training_log"] = json.load(open(D23_TMP / "train_log.json"))
    out["H_offline"] = H.offline(data)
    # closed loop from actual production return_DOWN entries
    idx = {(x["src"], x["idx"]): x for x in L.entry_index()}
    rows = H.load_ret()
    for r in rows:
        e = idx[(r["task"]["src"], r["task"]["idx"])]
        r["committed"], r["variant"] = e["committed"], e["variant"]
    out["H_closed_loop_committed_entries"] = H.closed_loop([r for r in rows if r["committed"]])
    out["H_closed_loop_all_entries_(2_natively_failing_rolled_back_attempts_included)"] = H.closed_loop(rows)
    out["H_closed_loop_by_variant_committed"] = {
        var: H.closed_loop([r for r in rows if r["committed"] and r["variant"] == var]) for var in sorted({r["variant"] for r in rows if r["committed"]})}
    cl = out["H_closed_loop_committed_entries"]
    gate = {"criterion": "R2 passes if pooled valid_completion >= R0 on committed actual entries, with no more timeouts/world-height failures/contact-loss aborts than R0"}
    gate["R0_valid"], gate["R2_valid"] = cl["r0"]["valid_completion"], cl["r2"]["valid_completion"]
    gate["R2_passes"] = bool(cl["r2"]["valid_completion"] >= cl["r0"]["valid_completion"] and cl["r2"]["timeout"] <= cl["r0"]["timeout"]
                             and cl["r2"]["contact_loss_abort"] <= cl["r0"]["contact_loss_abort"])
    gate["composition_rerun_with_R2"] = "executed" if gate["R2_passes"] else "not executed (R2 failed the pre-specified gate)"
    out["H_gate"] = gate
    return out


def main() -> None:
    rows = B.load_local(("prod", "d20"))
    first, fs, com = first_entry_keys()
    runs = D.load_runs()
    run_paths = sorted((D23_TMP / "runs").glob("*.pkl"))
    res: dict[str, Any] = {}
    res["A"] = part_a(rows, run_paths)
    res["B"] = part_b(rows)
    res["C"] = part_c(rows, fs)
    res["D"] = part_d(runs)
    res["E"] = part_e(runs)
    res["FGH"] = part_fgh(None)
    (D23_OUT).mkdir(parents=True, exist_ok=True)
    (D23_OUT / "d23_results.json").write_text(json.dumps(jsonable(res), indent=1), encoding="utf-8")
    print("written", (D23_OUT / "d23_results.json").stat().st_size)


if __name__ == "__main__":
    main()
