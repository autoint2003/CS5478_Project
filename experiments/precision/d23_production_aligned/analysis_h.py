"""D23 Part H analysis: offline strata + closed-loop return_DOWN entry evaluation."""

from __future__ import annotations

import pickle
import re
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from experiments.precision.d21_structured_orientation.common import D21_CKPT
from experiments.precision.d21_structured_orientation.common import load_ckpt as load_d21
from experiments.precision.d23_production_aligned.engine23 import ColModel, _const_dims
from experiments.precision.d23_production_aligned.partfg import I_SIDE, RET_VARIANTS, side_of
from experiments.precision.d23_production_aligned.paths import D23_CKPT, D23_TMP

SEEDS = (20, 21, 22)
SIDE_NAME = ("none", "L", "R")


def val_rows(data: dict):
    segs = [s for s in data["segs"] if s["split"] == "val" and s["committed"] and s["eligible"] and len(s["x"])]
    X = np.concatenate([s["x"] for s in segs]).astype(np.float32)
    Y = np.concatenate([s["y"] for s in segs]).astype(np.float32)
    side = np.array([side_of(x) for x in X])
    var = np.concatenate([[RET_VARIANTS.index(s["variant"])] * len(s["x"]) for s in segs])
    stage = np.concatenate([np.asarray(s["stage"]) for s in segs])
    brk = np.concatenate([np.asarray(s["brk"]) for s in segs])
    pos = np.concatenate([np.arange(len(s["x"])) / max(len(s["x"]) - 1, 1) for s in segs])
    seg = np.concatenate([[i] * len(s["x"]) for i, s in enumerate(segs)])
    return X, Y, dict(side=side, var=var, stage=stage, brk=brk, pos=pos, seg=seg)


def predictions(X: np.ndarray, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (prediction, row-valid mask: False where the original D21 domain gate falls back to the analytic law)."""
    out = {}
    m0, _ = load_d21(D21_CKPT / f"return_DOWN_ref_seed{seed}.pt")
    cd = _const_dims(m0)
    mu = m0.x_mu.numpy().ravel()
    bad = np.zeros(len(X), bool)
    for i in cd:
        bad |= np.abs(X[:, i] - mu[i]) >= 0.5
    out["R0_d21_gated"] = (np.clip(m0.predict(X), -1, 1), ~bad)
    Xm = X.copy()
    for i in cd:
        off = np.abs(Xm[:, i] - mu[i]) >= 0.5
        Xm[off, i] = mu[i]
    out["R1_d21_mask"] = (np.clip(m0.predict(Xm), -1, 1), np.ones(len(X), bool))
    for arm in ("r2", "r3"):
        net, meta = load_d21(D23_CKPT / f"return_DOWN_{arm}_seed{seed}.pt")
        out[f"{arm.upper()}"] = (np.clip(ColModel(net, meta["cols"]).predict(X), -1, 1), np.ones(len(X), bool))
    return out


def rmse(pred, y, m=None):
    if m is not None:
        pred, y = pred[m], y[m]
    return float(np.sqrt(np.mean((pred - y) ** 2))) if len(y) else None


def offline(data: dict) -> dict[str, Any]:
    X, Y, meta = val_rows(data)
    P = {sd: predictions(X, sd) for sd in SEEDS}
    names = list(P[SEEDS[0]].keys())
    stage = meta["stage"]
    st_label = np.where(meta["brk"], "brake", np.where(stage == "settle", "settle", np.where(stage == "prelift", "prelift", "rotation")))
    third = np.where(meta["pos"] < 1 / 3, "entry", np.where(meta["pos"] < 2 / 3, "middle", "late"))
    strata = {
        "all": np.ones(len(X), bool),
        **{f"side={SIDE_NAME[i]}": meta["side"] == i for i in range(3)},
        "variant=fixed_axis(neg_up_axis+support_fixed)": meta["var"] < 2,
        "variant=adaptive": meta["var"] == 2,
        **{f"stage={s}": st_label == s for s in ("rotation", "brake", "settle", "prelift")},
        **{f"position={t}": third == t for t in ("entry", "middle", "late")},
    }
    out: dict[str, Any] = {"n_val_rows": int(len(X))}
    for sname, m in strata.items():
        if m.sum() == 0:
            out[sname] = {"n": 0}
            continue
        row: dict[str, Any] = {"n": int(m.sum()),
                               "zero_action_baseline_rmse": rmse(np.zeros_like(Y), Y, m),
                               "expert_rms_action": float(np.sqrt(np.mean(Y[m] ** 2)))}
        for nm in names:
            vals = [rmse(P[sd][nm][0], Y, m & P[sd][nm][1]) for sd in SEEDS]
            cover = [float(np.mean(P[sd][nm][1][m])) for sd in SEEDS]
            vals = [v for v in vals if v is not None]
            row[nm] = {"rmse_mean": float(np.mean(vals)) if vals else None, "rmse_sd": float(np.std(vals)) if vals else None,
                       "in_domain_fraction": float(np.mean(cover))}
        out[sname] = row
    return out


# ------------------------------------------------------------------------------------ closed loop
def load_ret() -> list[dict]:
    from experiments.precision.d23_production_aligned.analysis_b import LOC

    rows = []
    for p in sorted(LOC.glob("ret_*.pkl")):
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            continue
        t = r["task"]
        m = re.search(r"entries/O_s0_(val\d+)\.pkl", t["src"])
        r["ep"], r["spec"], r["seed"] = m.group(1), t["kind"], int(t.get("seed", 0))
        rows.append(r)
    return rows


def _reversals(ang: np.ndarray, rise_deg: float = 0.5, lag: int = 10) -> int:
    a = np.asarray(ang, float)
    a = a[np.isfinite(a)]
    if len(a) <= lag:
        return 0
    rising = (a[lag:] - a[:-lag]) > rise_deg
    return int(np.sum(rising[1:] & ~rising[:-1]) + int(rising[0]))


def run_metrics(r: dict) -> dict[str, Any]:
    res = r["result"]
    tags = np.asarray(r["tag"])
    n = len(tags)
    nfb = int(np.sum([t.startswith("fallback") for t in tags])) if n else 0
    nnet = int(np.sum([t.startswith("D21:") for t in tags])) if n else 0
    return {"ok": bool(res.get("ok")), "reason": str(res.get("reason")), "stop_reason": str(res.get("stop_reason")),
            "world_height_failure": res.get("reason") == "world_height",
            "contact_loss_abort": res.get("reason") == "contact_loss",
            "overshoot": res.get("stop_reason") == "overshoot_latch", "timeout": res.get("reason") == "timeout",
            "crossed": bool(res.get("crossed_vertical")),
            "ang0": res.get("ang0_deg"), "ang1": res.get("ang1_deg"),
            "progress_deg": (res.get("ang0_deg") - res.get("ang1_deg")) if res.get("ang0_deg") is not None and res.get("ang1_deg") is not None else None,
            "min_ang_err": res.get("min_ang_err_deg"), "reversals": _reversals(r["ang"]), "n_rows": n,
            "fallback_frac": (nfb / n) if n else None, "network_frac": (nnet / n) if n else None,
            "min_obj_z": float(np.nanmin(r["obj_z"])) if len(r["obj_z"]) else None}


def closed_loop(rows: list[dict]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[(r["spec"])].append(r)
    out = {}
    oracle = {r["ep"] + "|" + str(r["task"]["idx"]): run_metrics(r) for r in by.get("oracle", [])}
    for spec, rs in by.items():
        ms = [run_metrics(r) for r in rs]
        prog = [m["progress_deg"] for m in ms if m["progress_deg"] is not None]
        # paired progress ratio vs the raw Oracle from the same entry
        ratios = []
        for r, m in zip(rs, ms):
            o = oracle.get(r["ep"] + "|" + str(r["task"]["idx"]))
            if o and o["progress_deg"] and m["progress_deg"] is not None and o["progress_deg"] > 1e-6:
                ratios.append(m["progress_deg"] / o["progress_deg"])
        out[spec] = {
            "n": len(ms), "valid_completion": float(np.mean([m["ok"] for m in ms])),
            "world_height_failure": float(np.mean([m["world_height_failure"] for m in ms])),
            "contact_loss_abort": float(np.mean([m["contact_loss_abort"] for m in ms])),
            "overshoot": float(np.mean([m["overshoot"] for m in ms])), "timeout": float(np.mean([m["timeout"] for m in ms])),
            "crossed_vertical": float(np.mean([m["crossed"] for m in ms])),
            "direction_reversals_mean": float(np.mean([m["reversals"] for m in ms])),
            "realized_angular_progress_deg_mean": float(np.mean(prog)) if prog else None,
            "progress_ratio_vs_oracle_mean": float(np.mean(ratios)) if ratios else None,
            "analytic_fallback_frac_mean": float(np.mean([m["fallback_frac"] for m in ms if m["fallback_frac"] is not None])),
            "network_row_frac_mean": float(np.mean([m["network_frac"] for m in ms if m["network_frac"] is not None])),
            "n_entries": len({r["ep"] + str(r["task"]["idx"]) for r in rs}),
        }
    return out
