"""D21 Part C/E offline metrics (validation donors only, report-only) + reference recoverability audit."""

from __future__ import annotations

import numpy as np
import torch

from experiments.precision.d21_structured_orientation.common import (
    ARMS,
    D21_CKPT,
    D21_TMP,
    SEEDS,
    FeedbackMLP,
    design_matrix,
    load_ckpt,
    write_json,
)
from experiments.precision.d21_structured_orientation.train import (
    BATCH,
    LR,
    SD_FLOOR,
    UPDATES,
    fit_norm,
    load_dataset,
    rows_at,
    select,
    train_one,
)

MAG_THR = 0.01  # expert angular command considered "active" above this norm (action units)
ANG_BINS = [(0, 12), (12, 30), (30, 60), (60, 120), (120, 181)]
NEAR_GUARD_DEG = 20.0


def _norm(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a, axis=-1)


def metrics(pred: np.ndarray, y: np.ndarray, ang: np.ndarray, stage: np.ndarray, t_rel: np.ndarray,
            seg_len: np.ndarray) -> dict:
    out: dict = {}
    n = len(y)
    if n == 0:
        return {"n": 0}
    e = pred - y
    ny, np_ = _norm(y), _norm(pred)
    act = ny > MAG_THR
    cos = np.sum(pred * y, -1) / np.maximum(np_ * ny, 1e-12)
    out["n"] = int(n)
    out["mae_ch"] = np.abs(e).mean(0).tolist()
    out["mag_abs_err"] = float(np.abs(np_ - ny).mean())
    out["mag_rel_err_active"] = float((np.abs(np_ - ny)[act] / ny[act]).mean()) if act.any() else None
    out["dir_acc_active"] = float((cos[act] > 0).mean()) if act.any() else None
    out["dir_cos_active"] = float(cos[act].mean()) if act.any() else None
    out["n_active"] = int(act.sum())
    # signed angular bias: component of the error along the expert direction (>0 = over-rotation)
    yh = y / np.maximum(ny[:, None], 1e-12)
    out["signed_bias_along_expert"] = float((np.sum(e * yh, -1)[act]).mean()) if act.any() else None
    out["mean_err_ch"] = e.mean(0).tolist()
    # conditional on orientation error
    cond = {}
    for lo, hi in ANG_BINS:
        m = (ang >= lo) & (ang < hi)
        cond[f"{lo}-{hi}"] = {"n": int(m.sum()),
                              "mae": float(np.abs(e[m]).mean()) if m.any() else None,
                              "dir_acc": float((cos[m & act] > 0).mean()) if (m & act).any() else None}
    out["by_ang_err"] = cond
    ng = (ang <= NEAR_GUARD_DEG) | (stage == 2)
    out["near_guard"] = {"n": int(ng.sum()), "mae": float(np.abs(e[ng]).mean()) if ng.any() else None,
                         "dir_acc": float((cos[ng & act] > 0).mean()) if (ng & act).any() else None,
                         "mag_abs_err": float(np.abs(np_ - ny)[ng].mean()) if ng.any() else None}
    return out


def portion_masks(t_rel: np.ndarray, seg_len: np.ndarray) -> dict[str, np.ndarray]:
    f = t_rel / np.maximum(seg_len, 1)
    return {"entry": f < 1 / 3, "middle": (f >= 1 / 3) & (f < 2 / 3), "late": f >= 2 / 3, "all": np.ones_like(f, bool)}


def gain_audit(pred: np.ndarray, y: np.ndarray, d: dict) -> dict:
    """Feedback gains of the model relative to the Oracle on fixed-axis validation rows.

    approach gain: slope of |a_rot| versus orientation error inside the approach band [8, 40] deg (rot stage);
    damping gain : least-squares gain of a_rot onto the production damping direction Rd^T (w.axis0) axis0
                   (analysis-only quantity, never a model input) in settle rows.
    """
    res: dict = {}
    ang, stage = d["ang_err"], d["stage"]
    band = (stage == 1) & (ang >= 8) & (ang <= 40)
    if band.sum() > 10:
        def slope(a):
            m = _norm(a)[band]
            return float(np.cov(m, ang[band])[0, 1] / max(np.var(ang[band]), 1e-9))
        so, sm = slope(y), slope(pred)
        res["approach_slope_oracle"] = so
        res["approach_slope_model"] = sm
        res["approach_gain_ratio"] = sm / so if abs(so) > 1e-9 else None
        res["approach_n"] = int(band.sum())
    fixed = np.linalg.norm(d["refs"][:, 0:3], axis=1) > 0.5
    ms = (stage == 2) & fixed
    if ms.sum() > 10:
        Rd = d["phys"][:, 6:15].reshape(-1, 3, 3)
        w = d["phys"][:, 15:18]
        ax = d["refs"][:, 0:3]
        om = np.sum(w * ax, -1)[:, None] * ax
        z = np.einsum("nji,nj->ni", Rd, om)  # Rd^T om
        zz = z[ms]
        denom = float(np.sum(zz * zz))
        if denom > 1e-12:
            res["damping_gain_oracle"] = float(np.sum(y[ms] * zz) / denom)
            res["damping_gain_model"] = float(np.sum(pred[ms] * zz) / denom)
            res["damping_n"] = int(ms.sum())
    return res


def run(arms_models: dict | None = None) -> dict:
    D = load_dataset()
    data = D["data"]
    out: dict = {"models": {}, "oracle_reference": {}}
    for sub, sname in ((0, "to_UP"), (1, "return_DOWN")):
        va_idx = select(data, sub, 1)
        va = {k: data[k][va_idx] for k in data if k not in ("donor",)}
        va_rows = rows_at(data, va_idx)
        masks = portion_masks(va["t_rel"], va["seg_len"])
        for arm in (("ref",) if sname == "to_UP" else ("ref", "noref")):
            for sd in SEEDS:
                m, _ = load_ckpt(D21_CKPT / f"{sname}_{arm}_seed{sd}.pt")
                pred = m.predict(design_matrix(va_rows, arm))
                rec = {}
                for pn, pm in masks.items():
                    rec[pn] = metrics(pred[pm], va["y"][pm], va["ang_err"][pm], va["stage"][pm], va["t_rel"][pm],
                                      va["seg_len"][pm])
                sub_va = {k: v for k, v in va.items()}
                rec["gain"] = gain_audit(pred, va["y"], sub_va)
                if sname == "to_UP":  # variant split (fixed vs adaptive)
                    for vi, vn in ((0, "fixed"), (2, "adaptive")):
                        vm = va["variant"] == vi
                        rec[f"variant_{vn}"] = metrics(pred[vm], va["y"][vm], va["ang_err"][vm], va["stage"][vm],
                                                       va["t_rel"][vm], va["seg_len"][vm])
                out["models"][f"{sname}/{arm}/{sd}"] = rec
        # production-law verification reference (shadow vs stored expert action on val rows, all 7 channels)
        e = np.abs(va["a_shadow"] - va["a_all"])
        out["oracle_reference"][sname] = {"shadow_mae_7ch": e.mean(0).tolist(), "shadow_p99_7ch":
                                          np.percentile(e, 99, axis=0).tolist(), "shadow_max_7ch": e.max(0).tolist()}
    return out


# ------------------------------------------------------------------ Part C: reference recoverability probe
def recoverability(seed: int = 20) -> dict:
    """Can the latched refs be recovered from the Arm-A inputs? (MLP probe, same capacity/schedule; report-only)."""
    D = load_dataset()
    data = D["data"]
    res: dict = {}
    sub = 1
    tr_idx, va_idx = select(data, sub, 0), select(data, sub, 1)
    fixed_tr = np.linalg.norm(data["refs"][tr_idx, 0:3], axis=1) > 0.5
    fixed_va = np.linalg.norm(data["refs"][va_idx, 0:3], axis=1) > 0.5
    tr_idx, va_idx = tr_idx[fixed_tr], va_idx[fixed_va]
    xa_tr = design_matrix(rows_at(data, tr_idx), "noref")
    xa_va = design_matrix(rows_at(data, va_idx), "noref")
    axis_sign = lambda ix: (data["refs"][ix, 0:3] * data["refs"][ix, 3:4]).astype(np.float32)  # noqa: E731
    targets = {
        "axis0_x_sign": (axis_sign(tr_idx), axis_sign(va_idx)),
        "ang0_deg": (data["refs"][tr_idx, 4:5], data["refs"][va_idx, 4:5]),
    }
    rng = np.random.default_rng(seed)
    batches = np.stack([rng.integers(0, len(tr_idx), BATCH) for _ in range(UPDATES)])
    f = va_idx
    t_rel, seg_len = data["t_rel"][f], data["seg_len"][f]
    w = data["phys"][f, 15:18]
    for name, (ytr, yva) in targets.items():
        torch.manual_seed(seed)
        m = FeedbackMLP(xa_tr.shape[1], ytr.shape[1])
        fit_norm(m, xa_tr, ytr)
        train_one(m, xa_tr, ytr, batches, [])
        p = m.predict(xa_va)
        r: dict = {}
        if name.startswith("axis"):
            cos = np.sum(p * yva, -1) / np.maximum(_norm(p) * _norm(yva), 1e-12)
            for pn, pm in portion_masks(t_rel, seg_len).items():
                r[pn] = {"mean_cos": float(cos[pm].mean()), "frac_cos_gt_0.9": float((cos[pm] > 0.9).mean()),
                         "frac_cos_lt_0": float((cos[pm] < 0).mean())}
            # direct physical proxy: sign/direction of measured angular velocity w
            wn = _norm(w)
            for pn, pm in portion_masks(t_rel, seg_len).items():
                mm = pm & (wn > 0.05)
                cw = np.sum(w[mm] * yva[mm], -1) / np.maximum(wn[mm] * _norm(yva[mm]), 1e-12)
                r[pn]["w_proxy_frac_available"] = float(mm.sum() / max(pm.sum(), 1))
                r[pn]["w_proxy_mean_abs_cos"] = float(np.abs(cw).mean()) if mm.any() else None
        else:
            err = np.abs(p - yva)[:, 0]
            for pn, pm in portion_masks(t_rel, seg_len).items():
                r[pn] = {"mae_deg": float(err[pm].mean()), "target_std_deg": float(yva[pm].std())}
        res[name] = r
    # exact-state ambiguity: nearest neighbours in Arm-A input space (train) with different latched axis
    from sklearn.neighbors import NearestNeighbors  # local import (analysis only)

    mu, sd = xa_tr.mean(0), np.maximum(xa_tr.std(0), SD_FLOOR)
    z_tr, z_va = (xa_tr - mu) / sd, (xa_va - mu) / sd
    nn = NearestNeighbors(n_neighbors=1).fit(z_tr)
    dist, ix = nn.kneighbors(z_va)
    a_tr, a_va = axis_sign(tr_idx), axis_sign(va_idx)
    cos_nn = np.sum(a_tr[ix[:, 0]] * a_va, -1) / np.maximum(_norm(a_tr[ix[:, 0]]) * _norm(a_va), 1e-12)
    res["nn_ref_agreement"] = {pn: {"mean_cos": float(cos_nn[pm].mean()),
                                    "frac_cos_lt_0.5": float((cos_nn[pm] < 0.5).mean())}
                               for pn, pm in portion_masks(t_rel, seg_len).items()}
    return res


def interventions() -> dict:
    """Causal input-intervention tests on validation rows (report-only):
    (i) flip the latched rotation sign (Arm B) -> does the commanded direction follow the reference?
    (ii) zero the measured hand angular velocity (Arm A and B) -> does direction depend on omega?
    (iii) replace the latched axis by a different demonstrated axis mode (Arm B)."""
    D = load_dataset()
    data = D["data"]
    out: dict = {}
    sub = 1
    va_idx = select(data, sub, 1)
    fixed = np.linalg.norm(data["refs"][va_idx, 0:3], axis=1) > 0.5
    va_idx = va_idx[fixed]
    rows = rows_at(data, va_idx)
    y = rows["y"]
    ny = _norm(y)
    act = ny > MAG_THR
    t_rel, seg_len = data["t_rel"][va_idx], data["seg_len"][va_idx]
    tr_idx = select(data, sub, 0)
    tr_fixed = tr_idx[np.linalg.norm(data["refs"][tr_idx, 0:3], axis=1) > 0.5]
    axes_tr = np.unique(np.round(data["refs"][tr_fixed, 0:3] * data["refs"][tr_fixed, 3:4], 2), axis=0)
    out["distinct_axis_sign_modes_train_fixed_rows"] = {
        "n_modes": int(len(axes_tr)), "modes": axes_tr.tolist(),
        "n_train_rows_per_mode": {str(k): int(v) for k, v in zip(
            *np.unique([str(np.round(r, 2).tolist()) for r in (data["refs"][tr_fixed, 0:3] *
                                                              data["refs"][tr_fixed, 3:4])], return_counts=True))},
    }
    for arm in ("ref", "noref"):
        for sd in SEEDS:
            m, _ = load_ckpt(D21_CKPT / f"return_DOWN_{arm}_seed{sd}.pt")
            base = m.predict(design_matrix(rows, arm))
            rec: dict = {}

            def cmp(pred, key):
                cos = np.sum(pred * y, -1) / np.maximum(_norm(pred) * ny, 1e-12)
                cb = np.sum(pred * base, -1) / np.maximum(_norm(pred) * _norm(base), 1e-12)
                r = {}
                for pn, pm in portion_masks(t_rel, seg_len).items():
                    mm = pm & act
                    r[pn] = {"dir_acc": float((cos[mm] > 0).mean()), "mae": float(np.abs(pred - y)[pm].mean()),
                             "frac_dir_flipped_vs_unperturbed": float((cb[mm] < 0).mean())}
                rec[key] = r

            cmp(base, "unperturbed")
            r2 = {k: v.copy() for k, v in rows.items()}
            r2["phys"][:, 15:18] = 0.0  # zero measured hand angular velocity
            cmp(m.predict(design_matrix(r2, arm)), "omega_zeroed")
            if arm == "ref":
                r3 = {k: v.copy() for k, v in rows.items()}
                r3["refs"][:, 3] *= -1.0  # flip latched sign only
                cmp(m.predict(design_matrix(r3, arm)), "ref_sign_flipped")
                r4 = {k: v.copy() for k, v in rows.items()}
                r4["refs"][:, 0:3] = np.array([0.673, -0.739, -0.038], np.float32)  # another demonstrated axis
                r4["refs"][:, 3] = 1.0
                cmp(m.predict(design_matrix(r4, arm)), "ref_other_axis_mode")
            out[f"{arm}/{sd}"] = rec
    return out


if __name__ == "__main__":
    write_json(D21_TMP / "interventions.json", interventions())
    o = run()
    write_json(D21_TMP / "offline.json", o)
    r = recoverability()
    write_json(D21_TMP / "recoverability.json", r)
    print("ok")
