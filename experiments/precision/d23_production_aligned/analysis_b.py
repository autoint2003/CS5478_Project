"""D23 Part B analysis: matched slip-entry panel (production-strict vs D20-local semantics)."""

from __future__ import annotations

import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d23_production_aligned.paths import D23_TMP  # noqa: E402

LOC = D23_TMP / "local"


def load_local(prefixes=("prod", "d20")) -> list[dict]:
    out = []
    for p in sorted(LOC.glob("*.pkl")):
        pre = p.name.split("_")[0]
        if pre not in prefixes:
            continue
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            continue
        t = r["task"]
        m = re.search(r"entries/([A-Z])_s(\d+)_val(\d+)\.pkl", t["src"])
        r["etag"], r["eseed"], r["eep"] = m.group(1), int(m.group(2)), int(m.group(3))
        r["sem"] = t["sem"] + ("x" if t.get("oal") else "")
        r["ctrl"] = t["kind"]
        r["cseed"] = int(t.get("seed", 0))
        r["file"] = p.name
        out.append(r)
    return out


def flags_prod(r: dict) -> dict:
    res = r["result"]
    return {"ok": bool(r["ok"]), "abort_loss": res.get("reason") == "contact_loss",
            "first_nonbil": r["first_nonbil"] is not None, "reason": str(res.get("reason")),
            "stop_reason": str(res.get("stop_reason"))}


def flags_d20(r: dict) -> dict:
    s = r["summary"]
    nloss = int(round(s["bil_loss_frac"] * (s["T"] + 1)))
    goal_contact = bool(s["T"] < 600 and not s["support_drop"] and not s["irreversible_loss"])
    return {"strict": bool(s["goal_valid"]), "tol5": bool(goal_contact and nloss <= 5), "any_loss": bool(s["any_bilateral_loss"]),
            "loss_k": s["loss_k"], "support_drop": bool(s["support_drop"]), "mode": s["failure_mode"], "T": int(s["T"]),
            "recovered": bool(s["any_bilateral_loss"] and goal_contact), "nloss": nloss}


def pair_key(r):
    return (r["etag"], r["eseed"], r["eep"], r["ctrl"], r["cseed"])


def table(rows: list[dict]) -> dict[str, Any]:
    by = defaultdict(lambda: {"prod": [], "d20": []})
    for r in rows:
        if r["sem"] not in ("prod", "d20"):
            continue
        grp = "oracle" if r["ctrl"] == "oracle" else r["ctrl"]
        by[(r["etag"], grp)][r["sem"]].append(r)
    out = {}
    for (etag, grp), v in sorted(by.items()):
        P, D = v["prod"], v["d20"]
        row = {"controller_type": "analytic(raw Oracle)" if grp == "oracle" else "neural(D20 motion + " + grp + " grip)"}
        if P:
            fp = [flags_prod(r) for r in P]
            row["prod_n"] = len(fp)
            row["prod_strict_success"] = float(np.mean([f["ok"] for f in fp]))
            row["prod_first_nonbilateral"] = float(np.mean([f["first_nonbil"] for f in fp]))
            row["prod_terminal_contact_loss_abort"] = float(np.mean([f["abort_loss"] for f in fp]))
            row["prod_other_failure"] = float(np.mean([(not f["ok"]) and (not f["abort_loss"]) for f in fp]))
        if D:
            fd = [flags_d20(r) for r in D]
            row["d20_n"] = len(fd)
            row["d20_strict_valid"] = float(np.mean([f["strict"] for f in fd]))
            row["d20_tol5"] = float(np.mean([f["tol5"] for f in fd]))
            row["d20_first_nonbilateral"] = float(np.mean([f["any_loss"] for f in fd]))
            row["d20_demonstrated_recovery"] = float(np.mean([f["recovered"] for f in fd]))
            row["d20_demonstrated_irreversible(support_drop)"] = float(np.mean([f["support_drop"] for f in fd]))
        out[f"{etag}|{grp}"] = row
    return out


def equivalence(rows: list[dict], tol: float = 1e-6) -> dict[str, Any]:
    P = {pair_key(r): r for r in rows if r["sem"] == "prod"}
    D = {pair_key(r): r for r in rows if r["sem"] == "d20"}
    res = {"n_pairs": 0, "n_action_equiv": 0, "max_abs_action_diff": 0.0, "max_abs_objz_diff": 0.0, "n_term_step_equal": 0,
           "n_outcome_equal_when_comparable": 0, "n_outcome_comparable": 0, "mismatch": []}
    for k, p in P.items():
        d = D.get(k)
        if d is None:
            continue
        n = min(len(p["a_exec"]), len(d["acts"]))
        if n == 0:
            continue
        res["n_pairs"] += 1
        diff = float(np.max(np.abs(p["a_exec"][:n].astype(np.float64) - d["acts"][:n].astype(np.float64))))
        res["max_abs_action_diff"] = max(res["max_abs_action_diff"], diff)
        oz = float(np.max(np.abs(p["pre"][:n, 0].astype(np.float64) - d["obj_z"][:n]))) if len(p["pre"]) >= n else float("nan")
        res["max_abs_objz_diff"] = max(res["max_abs_objz_diff"], oz if np.isfinite(oz) else 0.0)
        if diff <= tol:
            res["n_action_equiv"] += 1
        else:
            res["mismatch"].append({"key": list(map(str, k)), "max_diff": diff,
                                    "first_div": int(np.argmax(np.max(np.abs(p["a_exec"][:n] - d["acts"][:n]), axis=1) > tol))})
        # first termination event: production abort step vs D20-local first non-bilateral state (post-step index k+1)
        fp = p["first_nonbil"]
        fd = d["first_prod_abort"]
        if (fp is None) == (fd is None) and (fp is None or fp == fd):
            res["n_term_step_equal"] += 1
        # outcome: production success vs D20 strict valid (both strict)
        res["n_outcome_comparable"] += 1
        res["n_outcome_equal_when_comparable"] += int(bool(p["ok"]) == bool(d["summary"]["goal_valid"]))
    return res
