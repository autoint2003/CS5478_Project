"""D23 Parts F/G: return_DOWN dependency / coverage audit and production-aligned segment extraction.

Input: raw production Oracle runs (``evaluate23 ext``: arm O, train + val donors) with the verified transactional recorder.
Output: ``_tmp/rd_dataset.pkl`` (segment-level arrays) + coverage tables (returned as dicts for d23_results.json).
"""

from __future__ import annotations

import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d23_production_aligned.paths import D23_TMP  # noqa: E402

RET_VARIANTS = ("return_neg_up_axis", "return_support_fixed", "return_adaptive")
VIDX = {v: i for i, v in enumerate(RET_VARIANTS)}
# 39-D layout: phys(22) + state(12) + refs(5)
I_FNZL, I_FNZR = 19, 20
I_STAGE = (22, 23, 24)
I_BRAKE = 25
I_TSTAGE, I_RATE = 26, 27
I_VAR = (28, 29, 30)
I_SIDE = (31, 32, 33)
CAT_DIMS = (22, 23, 24, 25, 28, 29, 30, 31, 32, 33, 37)   # indicators / signed unit flags: never z-scored
SIDE_NAME = ("none", "L", "R")


def side_of(x: np.ndarray) -> int:
    return 1 if x[I_SIDE[0]] > 0.5 else (2 if x[I_SIDE[1]] > 0.5 else 0)


def load_ext() -> list[dict]:
    out = []
    for es, n in (("val", 8), ("train", 37)):
        for ep in range(n):
            p = D23_TMP / "runs" / f"O_s0_{es}{ep}.pkl"
            if p.exists():
                r = pickle.loads(p.read_bytes())
                if r.get("error") is None:
                    r["eset"], r["ep"] = es, ep
                    out.append(r)
    return out


def rotation_segments(run: dict) -> list[dict]:
    """Every return_DOWN rotation invocation of one production run -> causal segments (committed / rolled-back)."""
    segs = []
    donor, split, traj = run["donor"], run["split"], run["traj_id"]
    ivs = {iv["id"]: iv for iv in run["invs"]}

    def take(arr: dict, committed: bool, ghost_to: int | None):
        ids = np.unique(arr["inv_id"][arr["inv_id"] >= 0])
        for iid in ids:
            iv = ivs[int(iid)]
            if iv["variant"] not in RET_VARIANTS:
                continue
            m = arr["inv_id"] == iid
            x = arr["x"][m]
            ok = np.isfinite(x[:, 0])
            if not ok.any():
                continue
            segs.append({
                "donor": donor, "split": split, "traj": traj, "inv_id": int(iid), "committed": committed,
                "ghost_to": ghost_to, "variant": iv["variant"], "phase": iv["phase"], "eligible": bool(iv["eligible"]),
                "hint": iv["refs"]["side"] if iv["refs"] else None,
                "x": x[ok], "y": arr["a_prod"][m][ok][:, 3:6].astype(np.float32),
                "a_exec": arr["a_exec"][m][ok][:, 3:6], "stage": [s for s, o in zip(np.asarray(arr["stage"])[m], ok) if o],
                "brk": arr["brk"][m][ok], "ang": arr["ang"][m][ok], "n_rows_total": int(m.sum()),
                "result": iv["result"], "kw": iv["kw"],
            })

    take(run, True, None)
    for g in run["ghost"]:
        take(g, False, int(g["to"]))
    return segs


def build() -> dict:
    runs = load_ext()
    segs = []
    for r in runs:
        segs += rotation_segments(r)
    # unique id per (traj, inv, committed, ghost_to)
    for i, s in enumerate(segs):
        s["seg_id"] = i
    return {"segs": segs, "runs": [{"traj": r["traj_id"], "donor": r["donor"], "split": r["split"],
                                    "ok": bool(r["skill"]["ok"]) if r["skill"] else None,
                                    "sub_counts": dict(Counter(r["sub"]))} for r in runs]}


def coverage(data: dict) -> dict:
    segs = data["segs"]
    out: dict = {"n_runs": len(data["runs"])}
    # side per segment from the feature vector (what a network would see) and from the production hint
    tab = defaultdict(lambda: {"segments": 0, "steps": 0, "donors": set(), "trajs": set()})
    for s in segs:
        side_x = Counter(side_of(x) for x in s["x"])
        sd = SIDE_NAME[side_x.most_common(1)[0][0]]
        key = f"{s['split']}|{'committed' if s['committed'] else 'rolled_back'}|{s['variant']}|{sd}"
        t = tab[key]
        t["segments"] += 1
        t["steps"] += len(s["x"])
        t["donors"].add(s["donor"])
        t["trajs"].add(s["traj"])
    out["by_split_commit_variant_side"] = {k: {"segments": v["segments"], "steps": v["steps"], "donors": len(v["donors"]),
                                               "episodes": len(v["trajs"])} for k, v in sorted(tab.items())}
    # donor-level summary for committed training segments (independent donors)
    for sp in ("train", "val"):
        c = [s for s in segs if s["split"] == sp and s["committed"]]
        donors = {s["donor"] for s in c}
        by_side = defaultdict(set)
        by_var_side = defaultdict(set)
        for s in c:
            sd = SIDE_NAME[Counter(side_of(x) for x in s["x"]).most_common(1)[0][0]]
            by_side[sd].add(s["donor"])
            by_var_side[f"{s['variant']}|{sd}"].add(s["donor"])
        out[f"donors_{sp}_committed"] = {"n_donors": len(donors), "by_side": {k: len(v) for k, v in by_side.items()},
                                         "by_variant_side": {k: len(v) for k, v in sorted(by_var_side.items())}}
    # rows with mixed side labels inside a segment (hint constant per invocation -> expect none)
    out["mixed_side_segments"] = sum(1 for s in segs if len({side_of(x) for x in s["x"]}) > 1)
    hf = Counter()
    for s in segs:
        hf[f"hint={s['hint']}|feature={SIDE_NAME[side_of(s['x'][0])]}"] += 1
    out["hint_vs_feature"] = dict(hf)
    # brake latch / stage coverage of the live inputs
    for sp in ("train", "val"):
        c = [s for s in segs if s["split"] == sp and s["committed"] and s["x"].shape[0]]
        X = np.concatenate([s["x"] for s in c]) if c else np.zeros((0, 39))
        out[f"live_input_summary_{sp}"] = {
            "n_steps": int(len(X)),
            "frac_brake_prev": float(X[:, I_BRAKE].mean()) if len(X) else None,
            "frac_stage": {n: float(X[:, i].mean()) for n, i in zip(("prelift", "rot", "settle"), I_STAGE)} if len(X) else None,
            "frac_side": {n: float(np.mean([side_of(x) == k for x in X])) for k, n in enumerate(SIDE_NAME)} if len(X) else None,
            "frac_variant": {n: float(X[:, I_VAR[i]].mean()) for i, n in enumerate(("v0_neg_up_axis", "v1_support_fixed", "v2_adaptive"))}
            if len(X) else None,
        }
    return out


def constant_feature_audit(data: dict, ckpt_dir: Path) -> dict:
    """Which of the 39 inputs are constant in the D21 training data, and what does the live production stream show?"""
    import torch

    from experiments.precision.d21_structured_orientation.common import D21_CKPT
    from experiments.precision.d21_structured_orientation.common import load_ckpt as load_d21

    names = (["u0", "u1", "u2", "hx0", "hx1", "hx2"] + [f"Rd{i}" for i in range(9)] + ["w0", "w1", "w2", "vrel", "FnzL", "FnzR", "ang"]
             + ["st_prelift", "st_rot", "st_settle", "brake", "t_stage", "rate_mem", "var0", "var1", "var2", "side_L", "side_R", "side_none"]
             + ["ax0", "ax1", "ax2", "sign", "ang0"])
    m, meta = load_d21(D21_CKPT / "return_DOWN_ref_seed20.pt")
    sd = m.x_sd.numpy().ravel()
    mu = m.x_mu.numpy().ravel()
    const = [i for i in range(39) if sd[i] <= 1.01e-3]
    segs = [s for s in data["segs"] if s["committed"] and s["split"] == "train" and len(s["x"])]
    X = np.concatenate([s["x"] for s in segs])
    rows = []
    for i in const:
        rows.append({"dim": i, "name": names[i], "d21_train_mean": float(mu[i]), "d21_train_sd_floor": float(sd[i]),
                     "live_train_mean": float(X[:, i].mean()), "live_train_sd": float(X[:, i].std()),
                     "frac_live_rows_off_constant": float(np.mean(np.abs(X[:, i] - mu[i]) >= 0.5)),
                     "z_if_divided_by_floor_p99_abs": float(np.percentile(np.abs((X[:, i] - mu[i]) / sd[i]), 99)),
                     "z_clip_applied": float(10.0)})
    return {"d21_return_DOWN_n_train_steps": int(meta["n_train_steps"]), "constant_dims": rows,
            "live_committed_train_steps_after_gate_conditions": int(len(X))}


if __name__ == "__main__":
    d = build()
    (D23_TMP / "rd_dataset.pkl").write_bytes(pickle.dumps(d))
    cov = coverage(d)
    import json
    print(json.dumps(cov, indent=1)[:6000])
