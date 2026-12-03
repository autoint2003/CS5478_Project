"""Part D — Offline validation evaluation across all four D17 arms (A, B, C, D).

Evaluates all 4 arms (seeds 20, 21, 22, upd=1600) on the exact same donor-disjoint
8 validation episodes (5 donors, 14,412 steps):
  - Critical-submode macro token accuracy & action metrics
  - Decoded weighted L-infinity error (wlinf_mean, wlinf_p95)
  - Grip MAE (a[6]), translational velocity MAE (a[0:3]), angular velocity MAE (a[3:6])
  - Correction-direction sign accuracy (overall active & channel-group specific)
  - Separate detailed breakdown for:
      1. slip_dualloop
      2. contact_brake_regrip
      3. return_DOWN_entry (first 40 steps: pre-lift + initial rotation)
      4. return_DOWN_late  (remaining <= 230 steps to return_DOWN exit)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
from experiments.precision.d17_goal_conditioned_feedback.part_c_train import (
    collate_d17_windows,
    forward_d17_arm,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CRITICAL_SUBMODES,
    CTX,
    D17_OUT,
    DATASET_DIR,
    RHO,
    SEEDS,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
    SUPPORTED_SUBMODES,
)
from models.m111_checkpoint import HANDOFF

ARMS = ("A", "B", "C", "D")


def _compute_metrics_from_arrays(
    *,
    pt: np.ndarray,
    ut: np.ndarray,
    tt: np.ndarray,
    pa: np.ndarray,
    ra: np.ndarray,
    pr: np.ndarray,
    tr: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    n = len(tt)
    if n == 0:
        return {"n_steps": 0}
    tok_acc = float((pt == tt).mean())
    fp_handoff = float((ut == HANDOFF).mean())
    resid_mse = float(np.mean((pr - tr) ** 2))
    abs_err = np.abs(pa - ra)
    wlinf = (abs_err * weights[None, :]).max(axis=1)
    ch_mae = abs_err.mean(axis=0)

    act_mask = np.abs(ra) > 0.05
    dir_acc = float((np.sign(pa[act_mask]) == np.sign(ra[act_mask])).mean()) if act_mask.any() else None

    w_act = np.abs(ra[:, 3:6]) > 0.02
    w_dir_acc = float((np.sign(pa[:, 3:6][w_act]) == np.sign(ra[:, 3:6][w_act])).mean()) if w_act.any() else None

    g_act = np.abs(ra[:, 6]) > 0.05
    g_dir_acc = float((np.sign(pa[:, 6][g_act]) == np.sign(ra[:, 6][g_act])).mean()) if g_act.any() else None

    return {
        "n_steps": int(n),
        "tok_acc": tok_acc,
        "resid_mse": resid_mse,
        "wlinf_mean": float(wlinf.mean()),
        "wlinf_p95": float(np.percentile(wlinf, 95)),
        "grip_mae": float(ch_mae[6]),
        "v_mae": float(ch_mae[0:3].mean()),
        "w_mae": float(ch_mae[3:6].mean()),
        "vz_mae": float(ch_mae[2]),
        "dir_acc": dir_acc,
        "w_dir_acc": w_dir_acc,
        "grip_dir_acc": g_dir_acc,
        "fp_handoff_rate": fp_handoff,
    }


def _agg_seed_dicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    out: dict[str, Any] = {"n_steps": rows[0]["n_steps"]}
    keys = [k for k in rows[0].keys() if k != "n_steps"]
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "per_seed": [float(v) for v in vals],
            }
        else:
            out[k] = None
    return out


@torch.no_grad()
def _predict_windows_stepwise(
    model,
    arm: str,
    val_windows: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    model.eval()
    ep_preds = {
        e["traj_id"]: {
            "pt": np.zeros(e["n_dz"], np.int64),
            "ut": np.zeros(e["n_dz"], np.int64),
            "pr": np.zeros((e["n_dz"], 7), np.float32),
            "pa": np.zeros((e["n_dz"], 7), np.float32),
            "filled": np.zeros(e["n_dz"], np.bool_),
        }
        for e in episodes
    }

    for start in range(0, len(val_windows), 8):
        chunk = val_windows[start : start + 8]
        obs, prev, enh, ref, _tokens, _residuals, submode_ids, mask = collate_d17_windows(
            chunk, device, max_pos=CTX
        )
        logits, pred_res, _ = forward_d17_arm(model, arm, obs, prev, enh, ref, submode_ids)
        ut_t = torch.argmax(logits, dim=-1)
        lg_m = logits.clone()
        lg_m[..., HANDOFF] = float("-inf")
        pt_t = torch.argmax(lg_m, dim=-1)

        for i, w in enumerate(chunk):
            tid = w["traj_id"]
            n_w = int(w["n_window_steps"])
            ctx_s = int(w["ctx_start"])
            m_np = mask[i, :n_w].cpu().numpy()
            locs = np.nonzero(m_np)[0]
            pt_np = pt_t[i, :n_w][m_np].cpu().numpy()
            ut_np = ut_t[i, :n_w][m_np].cpu().numpy()
            pr_np = pred_res[i, :n_w][m_np].cpu().numpy()
            pa_np = np.clip(book[pt_np] + pr_np, -1.0, 1.0)
            g_idx = ctx_s + locs
            ep_preds[tid]["pt"][g_idx] = pt_np
            ep_preds[tid]["ut"][g_idx] = ut_np
            ep_preds[tid]["pr"][g_idx] = pr_np
            ep_preds[tid]["pa"][g_idx] = pa_np
            ep_preds[tid]["filled"][g_idx] = True

    for tid, p in ep_preds.items():
        assert bool(p["filled"].all()), f"{tid}: incomplete coverage"
    return ep_preds


def run_part_d() -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(DATASET_DIR / "d17_dz_inward_ctx160.pt", weights_only=False)
    ckpt_manifest = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    codec = M111Codec.load(rho=RHO)
    book = codec.book
    weights = codec.weights

    val_windows = bundle["windows"]["val"]
    val_eps = bundle["episodes"]["val"]

    tt_all, tr_all, ra_all, sm_all, donor_all = [], [], [], [], []
    ret_entry_mask_all, ret_late_mask_all = [], []
    ret_id = SUBMODE_TO_ID["return_DOWN"]

    for e in val_eps:
        n = int(e["n_dz"])
        sm_ids = e["submode_ids"]
        ret_idx = np.where(sm_ids == ret_id)[0]
        m_entry = np.zeros(n, dtype=bool)
        m_late = np.zeros(n, dtype=bool)
        if len(ret_idx) > 0:
            r0, r1 = int(ret_idx[0]), int(ret_idx[-1]) + 1
            m_entry[r0 : min(r1, r0 + 40)] = True
            # Match Part E return_DOWN_late slice (~last 230 steps of return_DOWN)
            m_late[max(r0, r1 - 230) : r1] = True
        ret_entry_mask_all.append(m_entry)
        ret_late_mask_all.append(m_late)
        tt_all.append(e["tokens"])
        tr_all.append(e["residuals"])
        ra_all.append(e["raw_actions"])
        sm_all.append(sm_ids)
        donor_all.extend([e["donor_id"]] * n)

    tt = np.concatenate(tt_all)
    tr = np.concatenate(tr_all, axis=0)
    ra = np.concatenate(ra_all, axis=0)
    sm = np.concatenate(sm_all)
    m_ret_entry = np.concatenate(ret_entry_mask_all)
    m_ret_late = np.concatenate(ret_late_mask_all)
    donor_arr = np.asarray(donor_all)

    ckpt_map = {
        (r["arm"], int(r["seed"])): r["snapshots"]["1600"]
        for r in ckpt_manifest["runs"]
    }

    out_arms: dict[str, Any] = {}
    for arm in ARMS:
        seed_overall = []
        seed_by_submode: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seed_ret_entry = []
        seed_ret_late = []
        seed_by_donor: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for seed in SEEDS:
            model, _, _ = load_d17_checkpoint(Path(ckpt_map[(arm, seed)]), device, arm_override=arm)
            ep_preds = _predict_windows_stepwise(model, arm, val_windows, val_eps, book, device)
            del model

            pt = np.concatenate([ep_preds[e["traj_id"]]["pt"] for e in val_eps])
            ut = np.concatenate([ep_preds[e["traj_id"]]["ut"] for e in val_eps])
            pr = np.concatenate([ep_preds[e["traj_id"]]["pr"] for e in val_eps], axis=0)
            pa = np.concatenate([ep_preds[e["traj_id"]]["pa"] for e in val_eps], axis=0)

            def _m(mask_bool):
                return _compute_metrics_from_arrays(
                    pt=pt[mask_bool],
                    ut=ut[mask_bool],
                    tt=tt[mask_bool],
                    pa=pa[mask_bool],
                    ra=ra[mask_bool],
                    pr=pr[mask_bool],
                    tr=tr[mask_bool],
                    weights=weights,
                )

            seed_overall.append(_m(np.ones(len(tt), dtype=bool)))
            for sid, sm_name in enumerate(SUBMODE_NAMES):
                m = sm == sid
                if m.any():
                    seed_by_submode[sm_name].append(_m(m))
            seed_ret_entry.append(_m(m_ret_entry))
            seed_ret_late.append(_m(m_ret_late))
            for d_id in sorted(set(donor_all)):
                seed_by_donor[d_id].append(_m(donor_arr == d_id))

        macro_crit = {}
        for k in ("tok_acc", "wlinf_mean", "grip_mae", "v_mae", "w_mae", "dir_acc", "w_dir_acc", "grip_dir_acc"):
            per_s_vals = []
            for s_idx in range(len(SEEDS)):
                vals = [
                    seed_by_submode[cm][s_idx][k]
                    for cm in CRITICAL_SUBMODES
                    if seed_by_submode[cm][s_idx].get(k) is not None
                ]
                if vals:
                    per_s_vals.append(float(np.mean(vals)))
            macro_crit[k] = {
                "mean": float(np.mean(per_s_vals)),
                "std": float(np.std(per_s_vals)),
                "per_seed": per_s_vals,
            }

        out_arms[arm] = {
            "overall": _agg_seed_dicts(seed_overall),
            "macro_critical": macro_crit,
            "slip_dualloop": _agg_seed_dicts(seed_by_submode["slip_dualloop"]),
            "contact_brake_regrip": _agg_seed_dicts(seed_by_submode["contact_brake_regrip"]),
            "return_DOWN_entry": _agg_seed_dicts(seed_ret_entry),
            "return_DOWN_late": _agg_seed_dicts(seed_ret_late),
            "per_submode": {k: _agg_seed_dicts(v) for k, v in seed_by_submode.items()},
            "per_donor": {k: _agg_seed_dicts(v) for k, v in seed_by_donor.items()},
        }

    # Paired contrasts across seeds (B-A, C-A, D-B, D-C)
    contrasts = {}
    for name, a1, a2 in (("B-A", "B", "A"), ("C-A", "C", "A"), ("D-B", "D", "B"), ("D-C", "D", "C")):
        contrasts[name] = {}
        for bucket in ("macro_critical", "slip_dualloop", "contact_brake_regrip", "return_DOWN_entry", "return_DOWN_late"):
            contrasts[name][bucket] = {}
            for k in ("tok_acc", "wlinf_mean", "grip_mae", "v_mae", "w_mae", "dir_acc"):
                v1 = out_arms[a1][bucket].get(k)
                v2 = out_arms[a2][bucket].get(k)
                if v1 and v2:
                    diffs = [x - y for x, y in zip(v1["per_seed"], v2["per_seed"])]
                    contrasts[name][bucket][k] = {
                        "mean": float(np.mean(diffs)),
                        "per_seed": diffs,
                    }

    res = {"by_arm": out_arms, "paired_contrasts": contrasts}
    D17_OUT.mkdir(parents=True, exist_ok=True)
    (D17_OUT / "offline_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[Part D] completed offline metrics -> offline_metrics.json")
    return res


if __name__ == "__main__":
    run_part_d()
