"""D23 Parts D/E analysis from whole-skill production runs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from experiments.precision.d23_production_aligned import desc as D

SLIP_NEURAL = {"B", "C", "D"}
SEEDS = (20, 21, 22)


def _lag1(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if len(x) < 4 or np.std(x) < 1e-12:
        return float("nan")
    x = x - x.mean()
    return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))


def _series(r: dict) -> dict[str, np.ndarray]:
    sub = np.asarray(r["sub"])
    ex, pr = r["a_exec"].astype(np.float64), r["a_prod"].astype(np.float64)
    up = np.array([s.startswith("dzIn_to_UP") for s in sub])
    seg = D.first_slip_attempt(r)
    ex_s = (seg["a_exec"].astype(np.float64) - seg["a_prod"].astype(np.float64)) if "a_exec" in seg else np.zeros((0, 7))
    # per contiguous run; use the committed rows
    return {"rot_up": (ex - pr)[up][:, 3:6], "grip40": ex_s[:40, 6], "trans40": ex_s[:40, 0:3],
            "grip_rest": ex_s[40:, 6]}


def tag_summary(runs: dict[tuple, dict], tag: str) -> dict[str, Any]:
    keys = sorted(k for k in runs if k[0] == tag)
    slip_neural = tag in SLIP_NEURAL
    ds = [D.describe(runs[k], slip_neural) for k in keys]
    n = len(ds)
    if n == 0:
        return {"n": 0}
    fl = [d["first_loss_step"] for d in ds if d.get("first_loss_step") is not None]
    out: dict[str, Any] = {
        "n": n,
        "strict_skill_completion": float(np.mean([d["skill_ok"] for d in ds])),
        "strict_slip_completion(first goal-driven attempt)": float(np.mean([d["slip_ok_first"] for d in ds])),
        "neural_slip_completion": float(np.mean([d.get("neural_slip_completion", False) for d in ds])),
        "analytic_slip_completion(raw/perturbed Oracle slip)": float(np.mean([d.get("analytic_slip_completion", False) for d in ds])),
        "analytic_rescue_of_failed_slip": float(np.mean([d.get("analytic_rescue", False) for d in ds])),
        "terminal_contact_loss_abort": float(np.mean([d["contact_loss_abort"] for d in ds])),
        "first_non_bilateral_in_first_attempt": float(len(fl) / n),
        "first_loss_step_median": float(np.median(fl)) if fl else None,
        "first_loss_step_min": int(min(fl)) if fl else None,
        "first_loss_step_max": int(max(fl)) if fl else None,
        "min_contact_force_margin_N_mean_of_run_minima": float(np.mean([d["min_contact_margin_N"] for d in ds if d.get("min_contact_margin_N") is not None])),
        "min_contact_force_margin_N_global_min": float(min(d["min_contact_margin_N"] for d in ds if d.get("min_contact_margin_N") is not None)),
        "fail_set_first_slip": sorted((k[1], k[2]) for k, d in zip(keys, ds) if not d["slip_ok_first"]),
        "fail_set_skill": sorted((k[1], k[2]) for k, d in zip(keys, ds) if not d["skill_ok"]),
    }
    # executed perturbation statistics (after clipping / normalisation), pooled over runs
    acc: dict[str, list] = defaultdict(list)
    ser: dict[str, list] = defaultdict(list)
    for k in keys:
        e = D.exec_error_stats(runs[k])
        for nm in ("rotation_to_UP", "rotation_return", "translation_slip40", "translation_slip_rest", "grip_slip40", "grip_slip_rest"):
            if e.get(nm + "_rms") is not None:
                acc[nm].append((e[nm + "_rms"] ** 2, e[nm + "_n"]))
        s = _series(runs[k])
        for nm, v in s.items():
            if len(v):
                ser[nm].append(v)
    err = {}
    for nm, lst in acc.items():
        tot = sum(n_ for _, n_ in lst)
        err[nm + "_rms"] = float(np.sqrt(sum(m * n_ for m, n_ in lst) / max(tot, 1)))
        err[nm + "_n_rows"] = int(tot)
    for nm in ("grip40", "trans40", "rot_up"):
        lst = ser.get(nm, [])
        if not lst:
            continue
        cat = np.concatenate(lst, axis=0)
        err[nm + "_mean_bias"] = (cat.mean(axis=0)).tolist() if cat.ndim > 1 else float(cat.mean())
        l1 = [_lag1(v if v.ndim == 1 else v[:, 0]) for v in lst]
        l1 = [v for v in l1 if np.isfinite(v)]
        err[nm + "_lag1_autocorr_mean"] = float(np.mean(l1)) if l1 else None
    out["executed_error"] = err
    return out


def overlap(fa: set, fb: set, universe: set) -> dict[str, Any]:
    inter = len(fa & fb)
    uni = len(fa | fb)
    exp = (len(fa) * len(fb) / len(universe)) if universe else 0.0
    return {"n_a": len(fa), "n_b": len(fb), "n_both": inter, "jaccard": (inter / uni) if uni else None,
            "expected_overlap_if_independent": float(exp)}


def ic_counts(fail: set) -> list[int]:
    c = defaultdict(int)
    for s, ep in fail:
        c[ep] += 1
    return [c.get(ep, 0) for ep in range(8)]


def spearman(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])
