"""D24 analysis helpers: lambda sweep (Parts B/C), intervention panel (Part D) and closed-loop comparison (Part F)."""

from __future__ import annotations

import pickle
from collections import defaultdict
from typing import Any

import numpy as np

from experiments.precision.d23_production_aligned import desc as D
from experiments.precision.d23_production_aligned.engine23 import PIDX
from experiments.precision.d24_adaptive_to_up.paths import D24_TMP

RUNS = D24_TMP / "runs"
ENTRY_FEATS = ["obj_z", "hand_z", "fn_L", "fn_R", "ft_L", "ft_R", "e_x_mm", "e_y_mm", "e_z_mm", "v_rel_x_mm_s", "v_rel_y_mm_s",
               "v_along_mm_s", "w_rel_x", "w_rel_y", "w_rel_z", "u_x", "u_y", "u_z", "uo_x", "uo_y", "uo_z", "fn_tot"]


def load(tag: str, eset: str = "val") -> dict[tuple, dict]:
    out = {}
    for p in sorted(RUNS.glob(f"{tag}_s*_{eset}*.pkl")):
        stem = p.stem
        t, rest = stem.rsplit("_s", 1)
        if t != tag:
            continue
        sd, ep = rest.split("_")
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            continue
        out[(int(sd), int(ep[len(eset):]))] = r
    return out


def _blocks(r: dict):
    yield "committed", r
    for g in r["ghost"]:
        yield "rolled_back", g


def neural_series(r: dict) -> list[dict]:
    """Per adaptive-to_UP attempt arrays over the rows the network controls (aN finite)."""
    invs = {iv["id"]: iv for iv in r["invs"]}
    out = []
    for kind, b in _blocks(r):
        ids = np.asarray(b["inv_id"])
        for i in sorted({int(v) for v in ids if v >= 0}):
            iv = invs.get(i)
            if iv is None or iv["variant"] != "to_UP_adaptive":
                continue
            m = (ids == i)
            aN = np.asarray(b["aN"])[m]
            if not np.isfinite(aN[:, 0]).any():
                continue
            out.append({"kind": kind, "inv_id": i, "ok": bool((iv["result"] or {}).get("ok")),
                        "aE": np.asarray(b["a_prod"])[m][:, 3:6].astype(np.float64),
                        "aX": np.asarray(b["a_exec"])[m][:, 3:6].astype(np.float64), "aN": aN,
                        "neural": np.isfinite(aN[:, 0]), "branch": np.asarray([s for s, k in zip(b["branch"], m) if k]),
                        "stage": np.asarray([s for s, k in zip(b["stage"], m) if k])})
    return out


def _lag1(x: np.ndarray) -> float | None:
    x = np.asarray(x, float)
    if len(x) < 4 or np.std(x) < 1e-14:
        return None
    x = x - x.mean()
    return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))


def error_stats(runs: dict[tuple, dict]) -> dict[str, Any]:
    """Executed (a_exec - a_E) rotation error over the neural-controlled adaptive to_UP rows of all runs (all attempts)."""
    E_all, along, off, magerr = [], [], [], []
    lag, lag_along = [], []
    by_branch: dict[str, list] = defaultdict(list)
    n_neural = n_rows = 0
    for r in runs.values():
        for s in neural_series(r):
            n_rows += len(s["aE"])
            m = s["neural"]
            n_neural += int(m.sum())
            e = (s["aX"] - s["aE"])[m]
            if not len(e):
                continue
            nE = np.linalg.norm(s["aE"][m], axis=1)
            dE = np.where(nE[:, None] > 1e-9, s["aE"][m] / np.maximum(nE[:, None], 1e-12), 0.0)
            al = np.sum(e * dE, axis=1)
            of = np.linalg.norm(e - al[:, None] * dE, axis=1)
            E_all.append(e)
            along.append(al)
            off.append(of)
            magerr.append(np.linalg.norm(s["aX"][m], axis=1) - nE)
            for b in np.unique(s["branch"][m]):
                by_branch[str(b)].append(e[s["branch"][m] == b])
            ls = [_lag1(e[:, c]) for c in range(3)]
            lag += [v for v in ls if v is not None]
            lv = _lag1(al)
            if lv is not None:
                lag_along.append(lv)
    if not E_all:
        return {"n_neural_rows": 0}
    E = np.concatenate(E_all)
    al, of, mg = np.concatenate(along), np.concatenate(off), np.concatenate(magerr)
    return {"n_adaptive_rows": n_rows, "n_neural_rows": n_neural,
            "rms_all_channels": float(np.sqrt(np.mean(E ** 2))), "max_abs": float(np.abs(E).max()),
            "signed_bias_xyz": E.mean(axis=0).tolist(), "rms_per_channel": np.sqrt(np.mean(E ** 2, axis=0)).tolist(),
            "along_axis_rms": float(np.sqrt(np.mean(al ** 2))), "along_axis_bias": float(al.mean()),
            "off_axis_rms": float(np.sqrt(np.mean(of ** 2))), "off_axis_max": float(of.max()),
            "magnitude_error_signed_bias": float(mg.mean()), "magnitude_error_rms": float(np.sqrt(np.mean(mg ** 2))),
            "lag1_autocorr_channels_mean": float(np.mean(lag)) if lag else None,
            "lag1_autocorr_along_axis_mean": float(np.mean(lag_along)) if lag_along else None,
            "rms_by_branch": {b: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for b, v in by_branch.items()},
            "max_by_branch": {b: float(np.abs(np.concatenate(v)).max()) for b, v in by_branch.items()}}


def outcomes(runs: dict[tuple, dict]) -> dict[str, Any]:
    keys = sorted(runs)
    rows = {}
    for k in keys:
        r = runs[k]
        d = D.describe(r, False)
        up_inv = [iv for iv in r["invs"] if iv["variant"] == "to_UP_adaptive"]
        ser = neural_series(r)
        n_ad = sum(len(s["aE"]) for s in ser)
        n_nn = sum(int(s["neural"].sum()) for s in ser)
        rows[k] = {"skill_ok": bool(d["skill_ok"]), "slip_ok_first": bool(d["slip_ok_first"]), "abort": bool(d["contact_loss_abort"]),
                   "slip_attempted": bool(d["slip_attempted"]),
                   "pre_slip_fail": bool((not d["skill_ok"]) and (not d["slip_attempted"])),
                   "post_slip_fail": bool((not d["skill_ok"]) and d["slip_attempted"] and not d["contact_loss_abort"]),
                   "n_dz_calls": len(r["dz_calls"]), "n_adaptive_to_up_attempts": len(up_inv),
                   "n_rollbacks_nonprobe": int(sum(1 for e in r["rb"] if e["n_nonprobe"] > 0)),
                   "sim_time_s": float(r["final_state"]["time"]) if r.get("final_state") else None, "tape_rows": int(r["n"]),
                   "adaptive_rows": int(n_ad), "neural_rows": int(n_nn), "donor": r["donor"]}
    return rows


def aggregate(rows: dict[tuple, dict]) -> dict[str, Any]:
    n = len(rows)
    f = lambda k: float(np.mean([v[k] for v in rows.values()])) if n else None  # noqa: E731
    by_seed, by_donor = {}, defaultdict(list)
    for (sd, ep), v in rows.items():
        by_seed.setdefault(sd, []).append(v["skill_ok"])
        by_donor[v["donor"]].append(v["skill_ok"])
    return {"n": n, "strict_skill_completion": f("skill_ok"), "first_attempt_slip_completion": f("slip_ok_first"),
            "terminal_contact_loss_abort": f("abort"), "pre_slip_failure": f("pre_slip_fail"), "post_slip_other_failure": f("post_slip_fail"),
            "retry_dz_calls_mean": f("n_dz_calls"), "adaptive_to_up_attempts_mean": f("n_adaptive_to_up_attempts"),
            "rollbacks_mean": f("n_rollbacks_nonprobe"), "sim_time_s_mean": f("sim_time_s"),
            "neural_row_coverage": float(sum(v["neural_rows"] for v in rows.values()) / max(sum(v["adaptive_rows"] for v in rows.values()), 1)),
            "per_seed_strict": {str(k): float(np.mean(v)) for k, v in sorted(by_seed.items())},
            "per_donor_strict": {k: float(np.mean(v)) for k, v in sorted(by_donor.items())},
            "n_fail": int(sum(not v["skill_ok"] for v in rows.values())),
            "fail_set": sorted([list(k) for k, v in rows.items() if not v["skill_ok"]])}


def entry_vec(r: dict) -> np.ndarray | None:
    seg = D.first_slip_attempt(r)
    return seg["pre"][0] if "pre" in seg and len(seg["pre"]) else None


def entry_deltas(r: dict, ref: dict) -> dict[str, float] | None:
    a, b = entry_vec(r), entry_vec(ref)
    if a is None or b is None:
        return None
    return {n: float(a[PIDX[n]] - b[PIDX[n]]) for n in ENTRY_FEATS}
