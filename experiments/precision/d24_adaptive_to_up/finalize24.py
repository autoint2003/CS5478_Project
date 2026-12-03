"""D24 final aggregation: Parts A-G -> one compact results file + one reproducibility configuration."""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d24_adaptive_to_up import analysis24 as A  # noqa: E402
from experiments.precision.d24_adaptive_to_up import audit24 as AU  # noqa: E402
from experiments.precision.d24_adaptive_to_up import partd24 as PD  # noqa: E402
from experiments.precision.d24_adaptive_to_up.evaluate24 import LAMBDAS, LAMBDAS_EXTRA, PANEL, failed_pairs  # noqa: E402
from experiments.precision.d24_adaptive_to_up.paths import D23_OUT, D24_CKPT, D24_OUT, D24_TMP  # noqa: E402

D23_U1A_FAIL = [(20, 2), (20, 3), (20, 4), (20, 5), (21, 2), (21, 5), (22, 0), (22, 2), (22, 5)]


def conv(o: Any):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def binom_two_sided(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def paired(rows: dict, ref: dict) -> dict[str, Any]:
    ks = sorted(set(rows) & set(ref))
    a = [rows[k]["skill_ok"] for k in ks]
    b = [ref[k]["skill_ok"] for k in ks]
    ok_ok = sum(x and y for x, y in zip(a, b))
    ok_f = sum(x and not y for x, y in zip(a, b))        # ok here, failed in ref
    f_ok = sum((not x) and y for x, y in zip(a, b))      # failed here, ok in ref
    f_f = sum((not x) and (not y) for x, y in zip(a, b))
    return {"n": len(ks), "both_ok": ok_ok, "ok_here_fail_ref": ok_f, "fail_here_ok_ref": f_ok, "both_fail": f_f,
            "mcnemar_exact_p": binom_two_sided(ok_f, f_ok)}


def trajectory_identity(r1: dict, r2: dict) -> dict[str, Any]:
    out = {"same_len": bool(r1["n"] == r2["n"])}
    if out["same_len"]:
        out["max_abs_a_exec"] = float(np.max(np.abs(np.asarray(r1["a_exec"], np.float64) - np.asarray(r2["a_exec"], np.float64)))) if r1["n"] else 0.0
        out["max_abs_pre"] = float(np.max(np.abs(np.asarray(r1["pre"], np.float64) - np.asarray(r2["pre"], np.float64)))) if r1["n"] else 0.0
    return out


def first_loss_stats(rows_runs: dict) -> dict[str, Any]:
    from experiments.precision.d23_production_aligned import desc as D

    s = []
    for r in rows_runs.values():
        d = D.describe(r, False)
        if d.get("first_loss_step") is not None:
            s.append(d["first_loss_step"])
    return {"n": len(s), "median": float(np.median(s)) if s else None, "min": min(s) if s else None, "max": max(s) if s else None}


# ----------------------------------------------------------------------------------------------- Part A
def part_a(runs_by_tag: dict[str, dict]) -> dict[str, Any]:
    segs_o, segs_other = [], []
    for p in sorted(AU.RUNS.glob("O_s0_*.pkl")):
        r = AU.load_run(p)
        if r:
            segs_o += AU.segments(r)
    for tag, runs in runs_by_tag.items():
        if tag.startswith("L") or tag.startswith("P_") or tag.startswith("C"):
            for r in runs.values():
                for s in AU.segments(r):
                    s["tag"] = tag
                    segs_other.append(s)
    out = {"law": AU.__doc__.strip().split("\n\n")[0] if AU.__doc__ else "", "dependencies": AU.dependencies(),
           "verify_clean_committed_raw_oracle_runs": AU.verify(segs_o),
           "n_segments_clean_committed": len(segs_o)}
    # valid separate attempts: every adaptive to_UP attempt of the neural / intervention runs (committed + rolled back),
    # whose production action (a_prod) is the Raw production law evaluated on the live (neural-driven) state.
    if segs_other:
        out["verify_separate_attempts_neural_runs"] = AU.verify(segs_other)
        kinds = defaultdict(int)
        for s in segs_other:
            kinds[s["kind"]] += 1
        out["n_separate_attempt_segments_by_kind"] = dict(kinds)
    return out


# ----------------------------------------------------------------------------------------------- Part B/C
def part_bc(L: dict[float, dict], O: dict) -> dict[str, Any]:
    out: dict[str, Any] = {"lambdas_specified": list(LAMBDAS), "lambdas_supplementary": LAMBDAS_EXTRA, "per_lambda": {}, "identity": {}}
    rows = {lam: A.outcomes(L[lam]) for lam in L}
    ao = A.outcomes(O)
    out["raw_oracle"] = A.aggregate(ao)
    for lam in sorted(L):
        agg = A.aggregate(rows[lam])
        agg["executed_error"] = A.error_stats(L[lam])
        agg["paired_vs_lambda0_oracle"] = paired(rows[lam], ao)
        if 1.0 in rows:
            agg["paired_vs_lambda1"] = paired(rows[lam], rows[1.0])
        agg["first_loss_step_first_slip_attempt"] = first_loss_stats(L[lam])
        out["per_lambda"][str(lam)] = agg
    # identity gates
    if 0.0 in L:
        ident = {}
        for k in sorted(L[0.0]):
            if k[0] in (20, 21, 22):
                ident[f"{k[0]}_{k[1]}"] = trajectory_identity(L[0.0][k], O[(0, k[1])]) if (0, k[1]) in O else None
        mx = [v["max_abs_a_exec"] for v in ident.values() if v and "max_abs_a_exec" in v]
        out["identity"]["lambda0_vs_raw_oracle"] = {
            "n_runs": len(ident), "n_same_length": sum(1 for v in ident.values() if v and v["same_len"]),
            "max_abs_a_exec_diff": float(max(mx)) if mx else None,
            "max_abs_pre_diff": float(max(v["max_abs_pre"] for v in ident.values() if v and "max_abs_pre" in v)),
            "outcomes_match_all": bool(all(rows[0.0][k]["skill_ok"] == ao[(0, k[1])]["skill_ok"] for k in rows[0.0]))}
    if 1.0 in L:
        f1 = sorted(k for k, v in rows[1.0].items() if not v["skill_ok"])
        out["identity"]["lambda1_vs_D23_adaptive_only_neural"] = {
            "lambda1_fail_set": [list(k) for k in f1], "D23_fail_set": [list(k) for k in D23_U1A_FAIL],
            "identical_fail_sets": bool(f1 == sorted(D23_U1A_FAIL)),
            "executed_equals_neural_proposal_max_abs": float(max(
                (np.abs(s["aX"] - s["aN"])[s["neural"]].max() if s["neural"].any() else 0.0)
                for r in L[1.0].values() for s in A.neural_series(r))),
            "D23_first_loss_step": {"median": 10.0, "min": 9, "max": 20},
            "lambda1_first_loss_step": first_loss_stats(L[1.0])}
    # monotonicity of the error-response curve (failure counts of the 24 paired ICs vs lambda)
    lams = sorted(L)
    nf = [int(sum(not v["skill_ok"] for v in rows[lam].values())) for lam in lams]
    out["error_response_curve"] = {"lambda": lams, "n_fail_of_24": nf,
                                   "monotone_nondecreasing": bool(all(b >= a for a, b in zip(nf, nf[1:]))),
                                   "tested_scales_with_strict_completion_gain_vs_lambda1": [
                                       lam for lam, n in zip(lams, nf) if lam < 1.0 and n < nf[lams.index(1.0)]] if 1.0 in lams else None}
    # ICs that flip back and forth
    flip = {}
    for k in sorted(set.intersection(*[set(rows[lam]) for lam in lams])):
        flip[f"{k[0]}_{k[1]}"] = "".join("1" if rows[lam][k]["skill_ok"] else "0" for lam in lams)
    out["per_ic_outcome_string_over_lambdas(1=strict ok)"] = flip
    # relation of per-run executed error to failure at lambda=1 / lambda=0.25 (descriptive)
    rel = {}
    for lam in (0.25, 0.5, 1.0):
        if lam in L:
            per = []
            for k, r in L[lam].items():
                e = A.error_stats({k: r})
                per.append((e.get("rms_all_channels", np.nan), not rows[lam][k]["skill_ok"]))
            per = [(a, b) for a, b in per if np.isfinite(a)]
            if per:
                fails = [a for a, b in per if b]
                oks = [a for a, b in per if not b]
                auc = None
                if fails and oks:
                    auc = float(np.mean([(f > o) + 0.5 * (f == o) for f in fails for o in oks]))
                rel[str(lam)] = {"mean_rms_err_failed": float(np.mean(fails)) if fails else None,
                                 "mean_rms_err_success": float(np.mean(oks)) if oks else None, "auc_error_predicts_failure": auc}
    out["run_level_error_vs_failure"] = rel
    return out


# ----------------------------------------------------------------------------------------------- Part D
def part_d(L: dict[float, dict], O: dict) -> dict[str, Any]:
    pairs = failed_pairs()
    panel: dict[str, dict] = {nm: A.load("P_" + nm) for nm in PANEL}
    prow = {nm: A.outcomes(r) for nm, r in panel.items()}
    out: dict[str, Any] = {"pairs": [list(p) for p in pairs], "interventions": {}}
    # chance baseline for "rescue by any perturbation" on these nine ICs from the lambda sweep
    base = {}
    for lam in sorted(L):
        if 0.0 < lam < 1.0:
            ok = [L[lam] and A.outcomes(L[lam]).get(p, {}).get("skill_ok") for p in pairs]
            base[str(lam)] = int(sum(1 for v in ok if v))
    out["same_nine_ics_success_under_other_lambdas"] = base
    pooled = [v for lam, v in base.items()]
    out["pooled_success_rate_nine_ics_lambda_0.01_to_0.5"] = float(np.sum(pooled) / (9 * len(pooled))) if pooled else None
    for nm in PANEL:
        r = prow[nm]
        succ = [list(p) for p in pairs if r.get(p, {}).get("skill_ok")]
        out["interventions"][nm] = {"spec": PANEL[nm], "n_runs": len(r), "n_strict_ok": len(succ), "n_abort": int(sum(v["abort"] for v in r.values())),
                                    "rescued_pairs": succ,
                                    "error": A.error_stats(panel[nm])}
    # live branch statistics of the neural error in the original failing runs (lambda=1) vs succeeding
    L1 = L.get(1.0, {})
    r1 = A.outcomes(L1) if L1 else {}
    br: dict[str, dict] = {}
    for status in ("failed", "success"):
        sub = {k: r for k, r in L1.items() if (not r1[k]["skill_ok"]) == (status == "failed")}
        br[status] = A.error_stats(sub)
    out["lambda1_error_by_outcome"] = br
    # diagnostics: slip-entry state / contact physics / terminal to_UP state, matched to Raw Oracle on the same IC
    diag_rows = []
    for nm, runs in list(panel.items()) + [("L1.0", {k: v for k, v in L1.items() if k in pairs})]:
        for p in pairs:
            r = runs.get(p)
            if r is None:
                continue
            key = f"P_{nm}_s{p[0]}_val{p[1]}" if nm != "L1.0" else f"L1.0_s{p[0]}_val{p[1]}"
            if nm.startswith("L"):
                key = f"{nm}_s{p[0]}_val{p[1]}"
            ok = A.outcomes({p: r})[p]["skill_ok"]
            st = PD.slip_entry_state(r)
            ref = O.get((0, p[1]))
            st0 = PD.slip_entry_state(ref) if ref is not None else None
            term = PD.terminal_up_state(r)
            con = PD.slip_entry_contacts(key)
            row = {"int": nm, "seed": p[0], "ic": p[1], "strict_ok": bool(ok), "term": term, "contacts": con}
            if st and st0:
                row["entry_delta"] = {k: st[k] - st0[k] for k in st}
            diag_rows.append(row)
    ref_con = {}
    for ep in sorted({p[1] for p in pairs}):
        ref_con[str(ep)] = PD.slip_entry_contacts(f"O_s0_val{ep}")
    out["raw_oracle_slip_entry_contacts"] = ref_con
    out["diagnostic_rows"] = diag_rows
    # summarise: failing vs successful runs among all diagnostic rows (descriptive, correlational)
    feats = defaultdict(lambda: {"ok": [], "fail": []})
    for d in diag_rows:
        grp = "ok" if d["strict_ok"] else "fail"
        for k, v in (d.get("entry_delta") or {}).items():
            feats["slip_entry_delta:" + k][grp].append(abs(v))
        if d.get("term"):
            for k in ("ang_err_deg_at_rot_exit", "hand_ang_vel_norm_at_rot_exit", "v_rel_at_rot_exit_mm_s", "w_rel_exit_norm",
                      "fn_L_exit", "fn_R_exit", "n_rot_rows"):
                if k in d["term"]:
                    feats["terminal:" + k][grp].append(d["term"][k])
        if d.get("contacts"):
            for sd in ("L", "R"):
                for k in ("fn", "dist_min_mm", "gap_mm", "n"):
                    v = d["contacts"][sd][k]
                    if np.isfinite(v):
                        feats[f"entry_contact_{sd}:{k}"][grp].append(v)
    summ = {}
    for k, v in feats.items():
        a, b = np.asarray(v["ok"], float), np.asarray(v["fail"], float)
        if len(a) > 2 and len(b) > 2:
            sp = math.sqrt((np.var(a, ddof=1) * (len(a) - 1) + np.var(b, ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
            summ[k] = {"mean_ok": float(a.mean()), "mean_fail": float(b.mean()), "n_ok": len(a), "n_fail": len(b),
                       "std_diff": float((b.mean() - a.mean()) / sp) if sp > 0 else None}
    out["ok_vs_fail_feature_summary(descriptive_only)"] = summ
    # drop bulky per-row diagnostics from the file but keep a compact version
    out["diagnostic_rows"] = [{"int": d["int"], "seed": d["seed"], "ic": d["ic"], "ok": d["strict_ok"],
                               "entry_delta_norm_mm": (float(np.sqrt(sum(d["entry_delta"][k] ** 2 for k in ("e_x_mm", "e_y_mm", "e_z_mm"))))
                                                       if d.get("entry_delta") else None),
                               "entry_fn_min": (min(d["contacts"]["L"]["fn"], d["contacts"]["R"]["fn"]) if d.get("contacts") else None),
                               "entry_dist_min_mm": (min(d["contacts"]["L"]["dist_min_mm"], d["contacts"]["R"]["dist_min_mm"]) if d.get("contacts") else None)}
                              for d in diag_rows]
    return out


# ----------------------------------------------------------------------------------------------- Part F
def part_f(L: dict[float, dict], O: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rows_O = A.outcomes(O)
    cl = {"Raw_Oracle": (O, True), "T0_frozen_D21": (L.get(1.0, {}), False)}
    for kind, nm in (("t1", "T1"), ("t2", "T2")):
        cl[nm] = (A.load("C" + kind), False)
    skill = {}
    for nm, (runs, is_o) in cl.items():
        if not runs:
            continue
        rows = A.outcomes(runs)
        agg = A.aggregate(rows)
        agg["executed_error"] = A.error_stats(runs) if not is_o else None
        agg["paired_vs_raw_oracle"] = paired(rows, rows_O if is_o else {k: rows_O[(0, k[1])] for k in rows}) if not is_o else None
        # slip-entry state difference vs Raw Oracle (first slip attempt): norm of position/force deltas
        d = []
        if not is_o:
            for k, r in runs.items():
                dd = A.entry_deltas(r, O[(0, k[1])])
                if dd:
                    d.append({"pos_mm": float(np.sqrt(dd["e_x_mm"] ** 2 + dd["e_y_mm"] ** 2 + dd["e_z_mm"] ** 2)),
                              "fn_L": abs(dd["fn_L"]), "fn_R": abs(dd["fn_R"])})
            if d:
                agg["slip_entry_state_difference_vs_oracle"] = {"pos_mm_median": float(np.median([x["pos_mm"] for x in d])),
                                                                "pos_mm_max": float(np.max([x["pos_mm"] for x in d])),
                                                                "fn_abs_median": float(np.median([max(x["fn_L"], x["fn_R"]) for x in d]))}
        skill[nm] = agg
    out["skill_level_only_adaptive_to_up_replaced"] = skill
    if "T0_frozen_D21" in cl and "T1" in cl and cl["T1"][0]:
        r0 = A.outcomes(cl["T0_frozen_D21"][0])
        out["paired_T1_vs_T0"] = paired(A.outcomes(cl["T1"][0]), r0)
        out["paired_T2_vs_T0"] = paired(A.outcomes(cl["T2"][0]), r0) if cl["T2"][0] else None
        out["paired_T2_vs_T1"] = paired(A.outcomes(cl["T2"][0]), A.outcomes(cl["T1"][0])) if cl["T2"][0] else None
    # primitive-level adaptive to_UP execution from live production entries
    prim = defaultdict(list)
    pdir = D24_TMP / "prim"
    for p in sorted(pdir.glob("*.pkl")) if pdir.exists() else []:
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            prim["_errors"].append(p.name)
            continue
        t = r["task"]
        fe = r["final_err"] or {}
        prim[t["ctl"]].append({"ep": t["ep"], "seed": t["seed"], "ok": bool(r["result"].get("ok")), "elapsed_sim_s": r["result"].get("elapsed_sim_s"),
                               "alpha_final_deg": r["result"].get("alpha_final"), "n_rows": r["n_rows"], "n_neural": r["n_neural"],
                               "w_rel_norm": fe.get("w_rel_norm"), "v_rel_norm": fe.get("v_rel_norm"), "fn_L": fe.get("fn_L"), "fn_R": fe.get("fn_R"),
                               "dtheta_deg": fe.get("dtheta_deg")})
    if prim:
        res = {}
        o_by_ep = {r["ep"]: r for r in prim.get("O", [])}
        for ctl, lst in prim.items():
            if ctl == "_errors":
                res[ctl] = lst
                continue
            res[ctl] = {"n": len(lst), "primitive_completion": float(np.mean([r["ok"] for r in lst])),
                        "elapsed_sim_s_mean": float(np.mean([r["elapsed_sim_s"] for r in lst])),
                        "neural_row_coverage": float(sum(r["n_neural"] for r in lst) / max(sum(r["n_rows"] for r in lst), 1)),
                        "alpha_final_deg_mean": float(np.mean([r["alpha_final_deg"] for r in lst])),
                        "terminal_alpha_diff_vs_oracle_abs_mean": float(np.mean([abs(r["alpha_final_deg"] - o_by_ep[r["ep"]]["alpha_final_deg"]) for r in lst if r["ep"] in o_by_ep])),
                        "terminal_w_rel_mean": float(np.mean([r["w_rel_norm"] for r in lst if r["w_rel_norm"] is not None])),
                        "per_episode": lst}
        out["primitive_level_adaptive_to_up"] = res
    return out


def _rank(v):
    o = np.argsort(np.argsort(v))
    return o.astype(float)


def pooled_response(L: dict, nz: dict) -> dict[str, Any]:
    """All perturbed conditions (nonzero executed rotation error): failure fraction vs executed rotation rms error."""
    conds = []
    for lam in sorted(L):
        if lam > 0:
            e = A.error_stats(L[lam])
            a = A.aggregate(A.outcomes(L[lam]))
            conds.append({"cond": f"lambda={lam}", "rms": e["rms_all_channels"], "n": a["n"], "n_fail": a["n_fail"]})
    for tag, kind in (("Ct1", "T1"), ("Ct2", "T2")):
        r = A.load(tag)
        if r:
            e = A.error_stats(r)
            a = A.aggregate(A.outcomes(r))
            conds.append({"cond": kind, "rms": e["rms_all_channels"], "n": a["n"], "n_fail": a["n_fail"]})
    for tag in ("Nad0.0016", "Nad0.005"):
        r = A.load(tag)
        if r:
            a = A.aggregate(A.outcomes(r))
            sg = float(tag[3:])
            conds.append({"cond": tag, "rms": sg, "n": a["n"], "n_fail": a["n_fail"]})
    rms = np.asarray([c["rms"] for c in conds])
    ff = np.asarray([c["n_fail"] / c["n"] for c in conds])
    rho = float(np.corrcoef(_rank(rms), _rank(ff))[0, 1]) if len(conds) > 2 else None
    tot_n, tot_f = sum(c["n"] for c in conds), sum(c["n_fail"] for c in conds)
    # exclude the largest-error condition (full D21) to test for a dose-response among small errors
    small = [c for c in conds if c["rms"] < 3e-4]
    return {"conditions": conds, "spearman_rho_failure_fraction_vs_log_rms_error": rho,
            "pooled_failure_fraction_all_perturbed": tot_f / tot_n, "n_pooled": tot_n,
            "pooled_failure_fraction_rms_below_3e-4": (sum(c["n_fail"] for c in small) / sum(c["n"] for c in small)) if small else None,
            "min_executed_rms_with_failures": float(min((c["rms"] for c in conds if c["n_fail"] > 0), default=np.nan))}


def main() -> None:
    O = A.load("O", "val")
    L = {}
    for lam in list(LAMBDAS) + list(LAMBDAS_EXTRA):
        r = A.load(f"L{lam}")
        if r:
            L[lam] = r
    runs_by_tag = {f"L{lam}": r for lam, r in L.items()}
    for nm in PANEL:
        runs_by_tag["P_" + nm] = A.load("P_" + nm)
    for kind in ("t1", "t2"):
        runs_by_tag["C" + kind] = A.load("C" + kind)
    res: dict[str, Any] = {"D23_corrections": {
        "noise_confound": "D23 Gaussian rotation noise perturbed both to_UP variants although the network only drives the adaptive variant; "
                          "D24 repeats the matched-noise control with noise on the adaptive variant only (tags Nad*).",
        "gate_wording": "the D23 'pre-specified' failure/rescue gate was formulated after the first results; D24 reports counts without a gate.",
        "signed_contact_distance_key": "analysis_c key renamed max_depth_abs_min_mm -> min_abs_contact_distance_mm (metric was a minimum absolute distance)"}}
    res["A"] = part_a(runs_by_tag)
    res["BC"] = part_bc(L, O)
    # matched noise (adaptive variant only), D23 correction
    nz = {}
    for tag in ("Nad0.0016", "Nad0.005"):
        r = A.load(tag)
        if r:
            rows = A.outcomes(r)
            nz[tag] = A.aggregate(rows)
            nz[tag]["paired_vs_lambda0_oracle"] = paired(rows, A.outcomes(O))
            nz[tag]["note"] = "white Gaussian noise (normalised action units) on a[3:6] of Oracle adaptive to_UP rows only"
    res["noise_adaptive_only"] = nz
    res["pooled_perturbation_response"] = pooled_response(L, nz)
    res["D"] = part_d(L, O)
    tr = D24_TMP / "train_res.json"
    if tr.exists():
        res["E"] = json.loads(tr.read_text())
    res["F"] = part_f(L, O)
    # per-run raw metrics (enough to recompute every aggregate without rerunning simulations)
    raw = {}
    for tag, runs in runs_by_tag.items():
        if runs:
            raw[tag] = {f"{k[0]}_{k[1]}": {kk: vv for kk, vv in v.items() if kk != "donor"} for k, v in A.outcomes(runs).items()}
    for tag in ("Nad0.0016", "Nad0.005"):
        r = A.load(tag)
        if r:
            raw[tag] = {f"{k[0]}_{k[1]}": {kk: vv for kk, vv in v.items() if kk != "donor"} for k, v in A.outcomes(r).items()}
    raw["O"] = {f"0_{k[1]}": {kk: vv for kk, vv in v.items() if kk != "donor"} for k, v in A.outcomes(O).items()}
    res["raw_per_run_outcomes"] = raw
    D24_OUT.mkdir(parents=True, exist_ok=True)
    (D24_OUT / "d24_results.json").write_text(json.dumps(res, indent=1, default=conv))
    print("written", (D24_OUT / "d24_results.json").stat().st_size)


if __name__ == "__main__":
    main()
