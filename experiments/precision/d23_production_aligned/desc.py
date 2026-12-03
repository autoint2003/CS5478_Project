"""D23 per-run descriptors for whole-skill production runs (arms, noise controls, extraction)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d23_production_aligned.paths import D23_TMP

RUNS = D23_TMP / "runs"
I_FNL, I_FNR, I_BIL, I_NL, I_NR = 2, 3, 43, 44, 45
SLIP = "dzIn_slip_dualloop"


def load_runs(tags: list[str] | None = None, eset: str = "val") -> dict[tuple, dict]:
    out = {}
    for p in sorted(RUNS.glob("*.pkl")):
        stem = p.stem
        tag, rest = stem.rsplit("_s", 1)
        if tags is not None and tag not in tags:
            continue
        seed, ep = rest.split("_")
        if not ep.startswith(eset):
            continue
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            continue
        out[(tag, int(seed), int(ep[len(eset):]))] = r
    return out


def _slip_run(arr: dict, t0: float):
    """Contiguous slip rows that start at sim time t0 inside one row-array (committed tape or ghost block)."""
    sub = np.asarray(arr["sub"])
    t = np.asarray(arr["t"])
    cand = np.where((sub == SLIP) & (np.abs(t - t0) < 1e-6))[0]
    if len(cand) == 0:
        return None
    s0 = int(cand[0])
    e = s0
    while e < len(sub) and sub[e] == SLIP:
        e += 1
    return s0, e


def first_slip_attempt(r: dict) -> dict[str, Any]:
    """Arrays of the first goal-driven slip attempt (rolled back -> ghost block; otherwise the committed tape)."""
    slips = [iv for iv in r["invs"] if iv["kind"] == "slip"]
    if not slips:
        return {"inv": None}
    iv = slips[0]
    t0 = iv["t0"]
    keys = ("pre", "a_exec", "a_prod", "bil", "lat", "nmask", "mem", "npost", "amin")
    for g in r["ghost"]:
        rng = _slip_run(g, t0)
        if rng is not None:
            a, b = rng
            seg = {k: g[k][a:b] for k in keys}
            seg["committed"] = False
            seg["inv"] = iv
            return seg
    rng = _slip_run(r, t0)
    if rng is None:
        return {"inv": iv}
    a, b = rng
    seg = {k: r[k][a:b] for k in keys}
    seg["committed"] = True
    seg["inv"] = iv
    return seg


def describe(r: dict, arm_slip_neural: bool) -> dict[str, Any]:
    d: dict[str, Any] = {"traj": r["traj_id"]}
    sk = r["skill"]
    d["skill_ok"] = bool(sk["ok"]) if sk else False
    d["n_dz_calls"] = len(r["dz_calls"])
    seg = first_slip_attempt(r)
    iv = seg.get("inv")
    d["slip_attempted"] = iv is not None
    if iv is None:
        d.update({"slip_ok_first": False, "slip_reason": None, "contact_loss_abort": False})
        return d
    res = iv["result"] or {}
    d["slip_ok_first"] = bool(res.get("ok"))
    d["slip_reason"] = str(res.get("reason"))
    d["contact_loss_abort"] = res.get("reason") == "contact_loss"
    d["analytic_rescue"] = bool(d["skill_ok"] and not d["slip_ok_first"])
    d["slip_controller"] = "neural" if arm_slip_neural else "analytic"
    d["neural_slip_completion"] = bool(arm_slip_neural and d["slip_ok_first"])
    d["analytic_slip_completion"] = bool((not arm_slip_neural) and d["slip_ok_first"])
    if "pre" in seg:
        pre = seg["pre"]
        n = len(pre)
        d["n_slip_rows"] = n
        bil = pre[:, I_BIL] > 0.5
        post_bil = seg["bil"]
        d["first_loss_step"] = int(np.argmax(~post_bil)) if (~post_bil).any() else None
        d["first_loss_time_s"] = (d["first_loss_step"] + 1) * 0.02 if d["first_loss_step"] is not None else None
        fmin = np.minimum(pre[:, I_FNL], pre[:, I_FNR])
        d["min_contact_margin_N"] = float(fmin.min()) if n else None
        d["min_contact_count"] = int(np.minimum(pre[:, I_NL], pre[:, I_NR]).min()) if n else None
        d["committed_first_attempt"] = bool(seg["committed"])
        d["goal_before_loss"] = bool(d["slip_ok_first"])
        d["pre_bil_frac"] = float(bil.mean()) if n else None
        d["_seg"] = seg
    return d


def exec_error_stats(r: dict) -> dict[str, Any]:
    """Executed-vs-production-Oracle perturbation after clipping/normalisation, by channel group and phase."""
    sub = np.asarray(r["sub"])
    ex, pr = r["a_exec"].astype(np.float64), r["a_prod"].astype(np.float64)
    tags = np.asarray(r["tag"])
    out: dict[str, Any] = {}

    def rms(m, ch):
        if not m.any():
            return None, 0
        d = ex[m][:, ch] - pr[m][:, ch]
        return float(np.sqrt(np.mean(d ** 2))), int(m.sum())

    up = np.array([s.startswith("dzIn_to_UP") for s in sub])
    rt = np.array([s.startswith("dzIn_return_DOWN") for s in sub])
    sl = sub == SLIP
    out["rotation_to_UP_rms"], out["rotation_to_UP_n"] = rms(up, slice(3, 6))
    out["rotation_return_rms"], out["rotation_return_n"] = rms(rt, slice(3, 6))
    # slip statistics: first goal-driven slip attempt (committed or rolled-back), first 40 steps vs the rest
    seg = first_slip_attempt(r)
    if "a_exec" in seg and len(seg["a_exec"]):
        se, sp = seg["a_exec"].astype(np.float64), seg["a_prod"].astype(np.float64)
        for nm, ch in (("translation", slice(0, 3)), ("grip", slice(6, 7))):
            for part, sl_ in (("slip40", slice(0, 40)), ("slip_rest", slice(40, None))):
                d_ = (se[sl_] - sp[sl_])[:, ch]
                out[f"{nm}_{part}_rms"] = float(np.sqrt(np.mean(d_ ** 2))) if d_.size else None
                out[f"{nm}_{part}_n"] = int(len(d_))
    else:
        for nm in ("translation", "grip"):
            for part in ("slip40", "slip_rest"):
                out[f"{nm}_{part}_rms"], out[f"{nm}_{part}_n"] = None, 0
    # rotation channels of slip rows must stay exactly zero (not controlled by any slip network)
    out["rotation_in_slip_rms"], _ = rms(sl, slice(3, 6))
    # max absolute executed perturbation per group
    d = np.abs(ex - pr)
    out["max_abs_rot_up"] = float(d[up][:, 3:6].max()) if up.any() else None
    out["max_abs_grip_slip"] = float(np.abs(seg["a_exec"][:, 6] - seg["a_prod"][:, 6]).max()) if ("a_exec" in seg and len(seg["a_exec"])) else None
    return out
