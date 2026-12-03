"""D23 Part D: causal upstream attribution of Arm A failures (neural to_UP -> slip-entry state -> contact loss)."""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.precision.d23_production_aligned import desc as D
from experiments.precision.d23_production_aligned.engine23 import PIDX

ENTRY_FEATS = ["obj_z", "hand_z", "fn_L", "fn_R", "ft_L", "ft_R", "Fnz_L", "Fnz_R", "e_x_mm", "e_y_mm", "e_z_mm",
               "v_rel_x_mm_s", "v_rel_y_mm_s", "v_along_mm_s", "w_rel_x", "w_rel_y", "w_rel_z", "u_x", "u_y", "u_z",
               "uo_x", "uo_y", "uo_z", "fn_tot"]


def to_up_attempts(r: dict) -> list[dict]:
    """Every to_UP attempt of one run (production-native rollback semantics preserved) with neural-row counts."""
    sub = np.asarray(r["sub"])
    tags = np.asarray(r["tag"])
    ids = np.asarray(r["inv_id"])
    out = []
    committed_ids = set(ids[(ids >= 0) & np.array([s.startswith("dzIn_to_UP") for s in sub])].tolist())
    # ghost blocks (rolled-back attempts)
    gh_rows: dict[int, int] = {}
    gh_neural: dict[int, int] = {}
    for g in r["ghost"]:
        gsub, gtag, gid = np.asarray(g["sub"]), np.asarray(g["tag"]), np.asarray(g["inv_id"])
        m = np.array([s.startswith("dzIn_to_UP") for s in gsub])
        for i in np.unique(gid[m & (gid >= 0)]):
            sel = m & (gid == i)
            gh_rows[int(i)] = gh_rows.get(int(i), 0) + int(sel.sum())
            gh_neural[int(i)] = gh_neural.get(int(i), 0) + int(np.sum([t.startswith("D21:to_UP") for t in gtag[sel]]))
    for iv in r["invs"]:
        if iv["variant"] not in ("to_UP_fixed", "to_UP_adaptive"):
            continue
        i = iv["id"]
        sel = (ids == i) & np.array([s.startswith("dzIn_to_UP") for s in sub])
        out.append({"inv_id": i, "variant": iv["variant"], "native_ok": bool((iv["result"] or {}).get("ok")),
                    "eligible": bool(iv["eligible"]), "committed_rows": int(sel.sum()),
                    "committed_neural_rows": int(np.sum([t.startswith("D21:to_UP") for t in tags[sel]])),
                    "rolled_back_rows": gh_rows.get(i, 0), "rolled_back_neural_rows": gh_neural.get(i, 0),
                    "in_final_committed_tape": i in committed_ids})
    return out


def entry_vec(r: dict) -> np.ndarray | None:
    seg = D.first_slip_attempt(r)
    return seg["pre"][0] if "pre" in seg and len(seg["pre"]) else None


def part_d(runs: dict[tuple, dict]) -> dict[str, Any]:
    out: dict[str, Any] = {"failed_A_runs": []}
    keysA = sorted(k for k in runs if k[0] == "A")
    fails = []
    for k in keysA:
        d = D.describe(runs[k], False)
        if not d["slip_ok_first"]:
            fails.append(k)
    out["n_A_runs"] = len(keysA)
    out["n_A_first_slip_failures"] = len(fails)
    summ = {t: {"n": 0, "slip_ok": 0, "skill_ok": 0} for t in ("A", "U1", "U1f", "U1a", "O")}
    for tag in summ:
        for k in sorted(k for k in runs if k[0] == tag):
            d = D.describe(runs[k], False)
            summ[tag]["n"] += 1
            summ[tag]["slip_ok"] += int(d["slip_ok_first"])
            summ[tag]["skill_ok"] += int(d["skill_ok"])
    out["outcomes_all_runs"] = summ
    # paired interventions on the A failures
    def ok(tag, sd, ep):
        r = runs.get((tag, sd, ep))
        return None if r is None else bool(D.describe(r, False)["slip_ok_first"])

    rows = []
    for (_, sd, ep) in fails:
        ra, ro = runs[("A", sd, ep)], runs[("O", 0, ep)]
        ea, eo = entry_vec(ra), entry_vec(ro)
        row = {"seed": sd, "ic": ep, "A_neural_to_UP_slip_ok": False, "U1_neural_to_UP_only_slip_ok": ok("U1", sd, ep),
               "U1f_neural_on_fixed_only": ok("U1f", sd, ep), "U1a_neural_on_adaptive_only": ok("U1a", sd, ep),
               "O_raw_oracle_to_UP_slip_ok": ok("O", 0, ep)}
        if ea is not None and eo is not None:
            dd = {n: float(ea[PIDX[n]] - eo[PIDX[n]]) for n in ENTRY_FEATS}
            row["slip_entry_delta_vs_O"] = dd
            row["slip_entry_L2_ang_u_obj"] = float(np.linalg.norm([dd["uo_x"], dd["uo_y"], dd["uo_z"]]))
        row["A_to_UP_attempts"] = to_up_attempts(ra)
        row["O_to_UP_attempts"] = to_up_attempts(ro)
        u1 = runs.get(("U1", sd, ep))
        if u1 is not None:
            e1 = entry_vec(u1)
            row["U1_entry_identical_to_A_entry"] = bool(e1 is not None and ea is not None and np.array_equal(e1, ea))
            row["U1_entry_max_abs_diff_to_A"] = float(np.max(np.abs(e1 - ea))) if (e1 is not None and ea is not None) else None
        rows.append(row)
    out["failed_A_runs"] = rows
    # entry-state deviation of failing vs succeeding A runs (relative to the paired raw-Oracle entry)
    dev = {"fail": [], "succ": []}
    for k in keysA:
        ea, eo = entry_vec(runs[k]), entry_vec(runs[("O", 0, k[2])])
        if ea is None or eo is None:
            continue
        dd = np.array([ea[PIDX[n]] - eo[PIDX[n]] for n in ENTRY_FEATS])
        (dev["fail"] if k in fails else dev["succ"]).append(dd)
    out["entry_delta_abs_median"] = {
        grp: {n: float(np.median(np.abs(np.array(v)[:, i]))) for i, n in enumerate(ENTRY_FEATS)} if v else None
        for grp, v in dev.items()}
    out["entry_delta_abs_mean"] = {
        grp: {n: float(np.mean(np.abs(np.array(v)[:, i]))) for i, n in enumerate(ENTRY_FEATS)} if v else None
        for grp, v in dev.items()}
    return out
