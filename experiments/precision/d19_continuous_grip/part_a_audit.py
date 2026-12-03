"""Part A — Action Representation Audit & Error Decomposition (M111 vs Neural Prediction)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from controllers.recovery.action_map import TAU_OPEN, TAU_SECURE, grip_tau
from data_generation.oracles.precision.state import FORCE_DA, FORCE_KP
from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
from experiments.precision.d18_slip_dagger.models_d18 import (
    D18_ARM_LABELS,
    load_d18_checkpoint,
)
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D17_OUT,
    D18_CKPT_DIR,
    D18_DATASET_DIR,
    D19_DATASET_DIR,
    D19_OUT,
    RHO,
    SEEDS,
    SLIP_SUBMODE_ID,
)
from models.m111_checkpoint import HANDOFF, load_m111_book


def _dist_stats(x: np.ndarray) -> dict[str, float]:
    if len(x) == 0:
        return {"n": 0}
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "q05": float(np.quantile(x, 0.05)),
        "q25": float(np.quantile(x, 0.25)),
        "q50": float(np.quantile(x, 0.50)),
        "q75": float(np.quantile(x, 0.75)),
        "q95": float(np.quantile(x, 0.95)),
        "max": float(np.max(x)),
    }


def _rep_metrics(
    raw6: np.ndarray,
    recon6: np.ndarray,
    tok: np.ndarray,
    res6: np.ndarray,
    seq_sw: np.ndarray | None = None,
) -> dict[str, Any]:
    if len(raw6) == 0:
        return {"n": 0}
    diff = recon6 - raw6
    sat_neg = res6 <= -0.449
    sat_pos = res6 >= 0.449
    sat_any = np.abs(res6) >= 0.449
    out = {
        "n": int(len(raw6)),
        "raw_grip_dist": _dist_stats(raw6),
        "encoded_grip_dist": _dist_stats(recon6),
        "signed_rep_bias": float(np.mean(diff)),
        "rep_bias_q05": float(np.quantile(diff, 0.05)),
        "rep_bias_q95": float(np.quantile(diff, 0.95)),
        "rep_bias_max": float(np.max(diff)),
        "rep_mae": float(np.mean(np.abs(diff))),
        "rep_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "res_sat_freq": float(np.mean(sat_any)),
        "res_sat_neg_freq": float(np.mean(sat_neg)),
        "res_sat_pos_freq": float(np.mean(sat_pos)),
        "non_primary_tok3_freq": float(np.mean(tok != 3)),
        "tok_switch_freq": float(np.mean(seq_sw)) if seq_sw is not None and len(seq_sw) > 0 else None,
    }
    return out


def _cond_breakdown(
    raw6: np.ndarray,
    recon6: np.ndarray,
    res6: np.ndarray,
    tok: np.ndarray,
    prev6: np.ndarray,
    fn_tot: np.ndarray,
    stick: np.ndarray,
) -> dict[str, Any]:
    da = raw6 - prev6
    da_bins = [
        ("le_-0.08", da <= -0.08),
        ("(-0.08,-0.04]", (da > -0.08) & (da <= -0.04)),
        ("(-0.04,-0.01]", (da > -0.04) & (da <= -0.01)),
        ("(-0.01,+0.01)", (da > -0.01) & (da < 0.01)),
        ("[+0.01,+0.04)", (da >= 0.01) & (da < 0.04)),
        ("ge_+0.04", da >= 0.04),
    ]
    fn_bins = [
        ("lt_4N", fn_tot < 4.0),
        ("[4,7)N", (fn_tot >= 4.0) & (fn_tot < 7.0)),
        ("[7,12)N", (fn_tot >= 7.0) & (fn_tot < 12.0)),
        ("[12,20)N", (fn_tot >= 12.0) & (fn_tot < 20.0)),
        ("ge_20N", fn_tot >= 20.0),
    ]
    st_bins = [
        ("stick_0", stick == 0),
        ("stick_1", stick == 1),
        ("stick_2", stick == 2),
        ("stick_3_9", (stick >= 3) & (stick <= 9)),
        ("stick_ge_10", stick >= 10),
    ]

    def _agg_bins(bins):
        res_d = {}
        for name, m in bins:
            if not np.any(m):
                res_d[name] = {"n": 0}
            else:
                d = recon6[m] - raw6[m]
                res_d[name] = {
                    "n": int(np.sum(m)),
                    "raw_mean": float(np.mean(raw6[m])),
                    "recon_mean": float(np.mean(recon6[m])),
                    "signed_bias": float(np.mean(d)),
                    "mae": float(np.mean(np.abs(d))),
                    "sat_freq": float(np.mean(np.abs(res6[m]) >= 0.449)),
                    "tok_ne3_freq": float(np.mean(tok[m] != 3)),
                }
        return res_d

    return {
        "by_da_exp": _agg_bins(da_bins),
        "by_fn_tot": _agg_bins(fn_bins),
        "by_stick_count": _agg_bins(st_bins),
    }


def _audit_a6_semantics(clean_b: dict[str, Any], dagger_records: dict[str, np.ndarray]) -> dict[str, Any]:
    """Verify exact semantics of a[6] vs tendon torque (N*m) and physical force (N)."""
    train_raw6 = np.concatenate([ep["raw_actions"][ep["submode_ids"] == SLIP_SUBMODE_ID, 6] for ep in clean_b["episodes"]["train"]])
    train_fn = np.concatenate(
        [
            ep["raw_phys"][ep["submode_ids"] == SLIP_SUBMODE_ID, 2]
            + ep["raw_phys"][ep["submode_ids"] == SLIP_SUBMODE_ID, 3]
            for ep in clean_b["episodes"]["train"]
        ]
    )
    tau_train = np.array([grip_tau(float(a)) for a in train_raw6], dtype=np.float64)
    # Exact analytical mapping: tau = TAU_OPEN + 0.5*(a[6]+1)*(TAU_SECURE - TAU_OPEN)
    tau_formula = TAU_OPEN + 0.5 * (train_raw6.astype(np.float64) + 1.0) * (TAU_SECURE - TAU_OPEN)
    tau_max_diff = float(np.max(np.abs(tau_train - tau_formula)))

    dag_raw6 = dagger_records["raw6"]
    dag_fn = dagger_records["fn"]
    return {
        "definition": "a[6] in [-1, 1] is normalized gripper tendon torque setpoint (NOT contact force in Newtons)",
        "tau_open_Nm_at_a6_minus1": float(TAU_OPEN),
        "tau_secure_Nm_at_a6_plus1": float(TAU_SECURE),
        "tau_at_a6_0_Nm": float(grip_tau(0.0)),
        "formula": "tau_Nm = 2.0 + 0.5 * (clip(a[6], -1, 1) + 1.0) * (-20.0) = -8.0 - 10.0 * a[6]",
        "formula_max_err_Nm": tau_max_diff,
        "force_p_controller": {
            "kp": float(FORCE_KP),
            "da_max_per_20ms": float(FORCE_DA),
            "slip_a_min": -0.80,
            "slip_a_max": 1.0,
            "update_rule": "da = clip(-kp * (fn_filt - fn_target), -da_max, +da_max); a_new = clip(a_prev + da, a_min, a_max)",
        },
        "clean_train_corr_a6_vs_fn_tot": float(np.corrcoef(train_raw6, train_fn)[0, 1]),
        "dagger_corr_a6_vs_fn_tot": float(np.corrcoef(dag_raw6, dag_fn)[0, 1]),
        "clean_train_fn_at_a6_around_minus0.27": _dist_stats(
            train_fn[(train_raw6 >= -0.32) & (train_raw6 <= -0.22)]
        ),
        "dagger_fn_at_a6_around_minus0.27": _dist_stats(
            dag_fn[(dag_raw6 >= -0.32) & (dag_raw6 <= -0.22)]
        ),
    }


def _collect_dagger_flat(book: np.ndarray) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
    """Flatten existing D18 no-memory DAgger windows (deduplicated supervised steps) across seeds 20/21/22."""
    all_raw6, all_recon6, all_tok, all_res6 = [], [], [], []
    all_prev6, all_fn, all_va, all_dz, all_stick, all_seed = [], [], [], [], [], []
    sw_flags = []

    for sd in SEEDS:
        dw = torch.load(D19_DATASET_DIR / f"d19_dagger_armB_seed{sd}.pt", weights_only=False)
        # Reconstruct rollout-level token switches cleanly
        cur_id = None
        last_tok = None
        for w in dw:
            m = np.asarray(w["loss_mask"], dtype=bool)
            tok = np.asarray(w["tokens"], dtype=np.int64)[m]
            res = np.asarray(w["residuals"], dtype=np.float32)[m]
            raw6 = np.asarray(w["raw_a6"], dtype=np.float32)[m]
            prev = np.asarray(w["prev_actions"], dtype=np.float32)[m]
            stick = np.asarray(w["stick_count"], dtype=np.int32)[m]
            fn = np.asarray(w["fn_tot"], dtype=np.float32)[m]
            va = np.asarray(w["v_along_mm_s"], dtype=np.float32)[m]
            dz = np.asarray(w["dz_mm"], dtype=np.float32)[m]
            recon6 = np.clip(book[tok, 6] + res[:, 6], -1.0, 1.0)

            rid = (w["traj_id"], w["condition"], int(w["round_id"]))
            if rid != cur_id:
                cur_id = rid
                last_tok = None
            for t_i in tok:
                if last_tok is not None:
                    sw_flags.append(int(t_i != last_tok))
                last_tok = int(t_i)

            all_raw6.append(raw6)
            all_recon6.append(recon6)
            all_tok.append(tok)
            all_res6.append(res[:, 6])
            all_prev6.append(prev[:, 6])
            all_fn.append(fn)
            all_va.append(va)
            all_dz.append(dz)
            all_stick.append(stick)
            all_seed.append(np.full(len(tok), sd, dtype=np.int32))

    rec = {
        "raw6": np.concatenate(all_raw6),
        "recon6": np.concatenate(all_recon6),
        "tok": np.concatenate(all_tok),
        "res6": np.concatenate(all_res6),
        "prev6": np.concatenate(all_prev6),
        "fn": np.concatenate(all_fn),
        "va": np.concatenate(all_va),
        "dz": np.concatenate(all_dz),
        "stick": np.concatenate(all_stick),
        "seed": np.concatenate(all_seed),
        "sw": np.asarray(sw_flags, dtype=np.int32),
    }
    return rec, sw_flags


@torch.no_grad()
def _eval_model_on_val_clean(
    mdl,
    kind: str,
    val_eps: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
    *,
    prev_delta: float = 0.0,
) -> dict[str, np.ndarray]:
    """Run causal CTX=160 sliding evaluation over donor-disjoint clean val slip_dualloop steps."""
    mdl.eval()
    ptoks, pres6, pact6, pact06, raw_all, rec_all, ttok_all, tres6_all, prev6_all = [], [], [], [], [], [], [], [], []
    fn_all, va_all, dz_all = [], [], []
    for ep in val_eps:
        idxs = np.where(ep["submode_ids"] == SLIP_SUBMODE_ID)[0]
        if len(idxs) == 0:
            continue
        obs = torch.as_tensor(ep["observations"], dtype=torch.float32, device=device)
        prev_np = np.asarray(ep["prev_actions"], dtype=np.float32).copy()
        if prev_delta != 0.0:
            prev_np[:, 6] = np.clip(prev_np[:, 6] + prev_delta, -1.0, 1.0)
        prev = torch.as_tensor(prev_np, dtype=torch.float32, device=device)
        enh = torch.as_tensor(ep["enh_obs"], dtype=torch.float32, device=device)
        ref = torch.as_tensor(ep["ref_obs"], dtype=torch.float32, device=device)
        sub = torch.as_tensor(ep["submode_ids"], dtype=torch.long, device=device)
        mem = torch.zeros(len(obs), 6, dtype=torch.float32, device=device)

        # Sliding CTX=160 window batch over all slip steps
        B = len(idxs)
        L = min(int(idxs[-1]) + 1, CTX)
        bo = torch.zeros(B, L, obs.shape[-1], dtype=torch.float32, device=device)
        bp = torch.zeros(B, L, 7, dtype=torch.float32, device=device)
        be = torch.zeros(B, L, enh.shape[-1], dtype=torch.float32, device=device)
        br = torch.zeros(B, L, ref.shape[-1], dtype=torch.float32, device=device)
        bs = torch.zeros(B, L, dtype=torch.long, device=device)
        bm = torch.zeros(B, L, 6, dtype=torch.float32, device=device)
        last_pos = []
        for bi, t in enumerate(idxs):
            c0 = max(0, int(t) + 1 - CTX)
            ln = int(t) + 1 - c0
            bo[bi, :ln] = obs[c0 : t + 1]
            bp[bi, :ln] = prev[c0 : t + 1]
            be[bi, :ln] = enh[c0 : t + 1]
            br[bi, :ln] = ref[c0 : t + 1]
            bs[bi, :ln] = sub[c0 : t + 1]
            bm[bi, :ln] = mem[c0 : t + 1]
            last_pos.append(ln - 1)

        if kind == "d17":
            logits, resid, _ = mdl(bo, bp, bs)
        else:
            logits, resid, _ = mdl(bo, bp, bs, be, br, mem_obs=bm)

        lp = torch.as_tensor(last_pos, dtype=torch.long, device=device)
        idx_b = torch.arange(B, device=device)
        lg = logits[idx_b, lp].clone()
        lg[:, HANDOFF] = float("-inf")
        ptok = torch.argmax(lg, dim=-1).cpu().numpy()
        pr = resid[idx_b, lp].cpu().numpy()
        pact = np.clip(book[ptok] + pr, -1.0, 1.0)

        ptoks.append(ptok)
        pres6.append(pr[:, 6])
        pact6.append(pact[:, 6])
        pact06.append(pact[:, :6])
        raw_all.append(ep["raw_actions"][idxs])
        rec_all.append(ep["recon_actions"][idxs])
        ttok_all.append(ep["tokens"][idxs])
        tres6_all.append(ep["residuals"][idxs, 6])
        prev6_all.append(prev_np[idxs, 6])
        fn_all.append(ep["raw_phys"][idxs, 2] + ep["raw_phys"][idxs, 3])
        va_all.append(ep["raw_phys"][idxs, 12])
        dz_all.append(ep["raw_phys"][idxs, 15])

    return {
        "pred_tok": np.concatenate(ptoks),
        "pred_res6": np.concatenate(pres6),
        "pred6": np.concatenate(pact6),
        "pred06": np.concatenate(pact06),
        "raw": np.concatenate(raw_all),
        "recon": np.concatenate(rec_all),
        "target_tok": np.concatenate(ttok_all),
        "target_res6": np.concatenate(tres6_all),
        "prev6": np.concatenate(prev6_all),
        "fn": np.concatenate(fn_all),
        "va": np.concatenate(va_all),
        "dz": np.concatenate(dz_all),
    }


@torch.no_grad()
def _eval_model_on_val_bank(
    mdl,
    kind: str,
    records: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
    *,
    use_oracle_prev: bool = False,
    prev_delta: float = 0.0,
) -> dict[str, np.ndarray]:
    """Evaluate policy on common held-out validation learner-state query bank."""
    mdl.eval()
    ptoks, pres6, pact6, pact06 = [], [], [], []
    raw_all, rec_all, ttok_all, tres6_all, prev6_all = [], [], [], [], []
    fn_all, va_all, dz_all, stick_all = [], [], [], []

    for rec in records:
        pref = int(rec["pref_len"])
        nq = int(rec["n_queries"])
        obs = torch.as_tensor(rec["observations"], dtype=torch.float32, device=device)
        p_arr = np.asarray(rec["oracle_prev_actions"] if use_oracle_prev else rec["prev_actions"], dtype=np.float32).copy()
        if prev_delta != 0.0:
            p_arr[:, 6] = np.clip(p_arr[:, 6] + prev_delta, -1.0, 1.0)
        prev = torch.as_tensor(p_arr, dtype=torch.float32, device=device)
        enh = torch.as_tensor(rec["enh_obs"], dtype=torch.float32, device=device)
        ref = torch.as_tensor(rec["ref_obs"], dtype=torch.float32, device=device)
        sub = torch.as_tensor(rec["submode_ids"], dtype=torch.long, device=device)

        # Evaluate query indices q = pref .. pref+nq-1 in chunks to limit memory
        for s0 in range(0, nq, 64):
            s1 = min(nq, s0 + 64)
            B = s1 - s0
            bo = torch.zeros(B, CTX, obs.shape[-1], dtype=torch.float32, device=device)
            bp = torch.zeros(B, CTX, 7, dtype=torch.float32, device=device)
            be = torch.zeros(B, CTX, enh.shape[-1], dtype=torch.float32, device=device)
            br = torch.zeros(B, CTX, ref.shape[-1], dtype=torch.float32, device=device)
            bs = torch.zeros(B, CTX, dtype=torch.long, device=device)
            bm = torch.zeros(B, CTX, 6, dtype=torch.float32, device=device)
            lps = []
            for bi, q in enumerate(range(s0, s1)):
                t = pref + q
                c0 = max(0, t + 1 - CTX)
                ln = t + 1 - c0
                bo[bi, :ln] = obs[c0 : t + 1]
                bp[bi, :ln] = prev[c0 : t + 1]
                be[bi, :ln] = enh[c0 : t + 1]
                br[bi, :ln] = ref[c0 : t + 1]
                bs[bi, :ln] = sub[c0 : t + 1]
                lps.append(ln - 1)
            max_ln = max(lps) + 1
            bo, bp, be, br, bs, bm = (
                bo[:, :max_ln],
                bp[:, :max_ln],
                be[:, :max_ln],
                br[:, :max_ln],
                bs[:, :max_ln],
                bm[:, :max_ln],
            )
            if kind == "d17":
                logits, resid, _ = mdl(bo, bp, bs)
            else:
                logits, resid, _ = mdl(bo, bp, bs, be, br, mem_obs=bm)

            lp = torch.as_tensor(lps, dtype=torch.long, device=device)
            idx_b = torch.arange(B, device=device)
            lg = logits[idx_b, lp].clone()
            lg[:, HANDOFF] = float("-inf")
            ptok = torch.argmax(lg, dim=-1).cpu().numpy()
            pr = resid[idx_b, lp].cpu().numpy()
            pact = np.clip(book[ptok] + pr, -1.0, 1.0)
            ptoks.append(ptok)
            pres6.append(pr[:, 6])
            pact6.append(pact[:, 6])
            pact06.append(pact[:, :6])

        raw_all.append(rec["raw_actions"])
        rec_all.append(rec["recon_actions"])
        ttok_all.append(rec["tokens"])
        tres6_all.append(rec["residuals"][:, 6])
        prev6_all.append(p_arr[pref : pref + nq, 6])
        fn_all.append(rec["fn_tot"])
        va_all.append(rec["v_along_mm_s"])
        dz_all.append(rec["dz_mm"])
        stick_all.append(rec["stick_count"])

    return {
        "pred_tok": np.concatenate(ptoks),
        "pred_res6": np.concatenate(pres6),
        "pred6": np.concatenate(pact6),
        "pred06": np.concatenate(pact06),
        "raw": np.concatenate(raw_all),
        "recon": np.concatenate(rec_all),
        "target_tok": np.concatenate(ttok_all),
        "target_res6": np.concatenate(tres6_all),
        "prev6": np.concatenate(prev6_all),
        "fn": np.concatenate(fn_all),
        "va": np.concatenate(va_all),
        "dz": np.concatenate(dz_all),
        "stick": np.concatenate(stick_all),
    }


def _decompose_prediction(d: dict[str, np.ndarray], book: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    if mask is None:
        mask = np.ones(len(d["pred6"]), dtype=bool)
    if not np.any(mask):
        return {"n": 0}
    raw6 = d["raw"][mask, 6]
    rec6 = d["recon"][mask, 6]
    pred6 = d["pred6"][mask]
    ptok = d["pred_tok"][mask]
    ttok = d["target_tok"][mask]
    pres6 = d["pred_res6"][mask]
    tres6 = d["target_res6"][mask]
    prev6 = d["prev6"][mask]

    rep_err = rec6 - raw6
    pred_vs_enc = pred6 - rec6
    tok_err = book[ptok, 6] - book[ttok, 6]
    res_err = pres6 - tres6
    unclip_pred = book[ptok, 6] + pres6
    unclip_tgt = book[ttok, 6] + tres6
    clip_diff = (pred6 - unclip_pred) - (rec6 - unclip_tgt)
    tot_err = pred6 - raw6

    da_pred = pred6 - prev6
    da_exp = raw6 - prev6
    da_err = da_pred - da_exp

    return {
        "n": int(np.sum(mask)),
        "rep_bias": float(np.mean(rep_err)),
        "rep_mae": float(np.mean(np.abs(rep_err))),
        "pred_vs_enc_bias": float(np.mean(pred_vs_enc)),
        "pred_vs_enc_mae": float(np.mean(np.abs(pred_vs_enc))),
        "tok_err_rate": float(np.mean(ptok != ttok)),
        "tok_bias": float(np.mean(tok_err)),
        "tok_mae": float(np.mean(np.abs(tok_err))),
        "res_bias": float(np.mean(res_err)),
        "res_mae": float(np.mean(np.abs(res_err))),
        "clip_bias": float(np.mean(clip_diff)),
        "total_bias": float(np.mean(tot_err)),
        "total_mae": float(np.mean(np.abs(tot_err))),
        "total_rmse": float(np.sqrt(np.mean(tot_err ** 2))),
        "da_bias": float(np.mean(da_err)),
        "da_mae": float(np.mean(np.abs(da_err))),
        "a06_l2": float(np.mean(np.linalg.norm(d["pred06"][mask] - d["raw"][mask, :6], axis=-1))),
        "pred_sat_freq": float(np.mean(np.abs(pred6) >= 0.999)),
        "pred_res_sat_freq": float(np.mean(np.abs(pres6) >= 0.449)),
    }


def run_part_a() -> dict[str, Any]:
    t0 = time.time()
    D19_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, dtype=np.float32)

    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    dag_rec, _ = _collect_dagger_flat(book)
    val_bank = torch.load(D19_DATASET_DIR / "val_learner_query_bank.pt", weights_only=False)["records"]

    # 1. Clean expert states (train + val)
    clean_parts: dict[str, Any] = {}
    for sp in ("train", "val"):
        raw6_l, rec6_l, tok_l, res6_l, prev6_l, fn_l, dz_l, sw_l = [], [], [], [], [], [], [], []
        for ep in clean_b["episodes"][sp]:
            m = ep["submode_ids"] == SLIP_SUBMODE_ID
            tok = ep["tokens"][m]
            raw6_l.append(ep["raw_actions"][m, 6])
            rec6_l.append(ep["recon_actions"][m, 6])
            tok_l.append(tok)
            res6_l.append(ep["residuals"][m, 6])
            prev6_l.append(ep["prev_actions"][m, 6])
            fn_l.append(ep["raw_phys"][m, 2] + ep["raw_phys"][m, 3])
            dz_l.append(ep["raw_phys"][m, 15])
            if len(tok) > 1:
                sw_l.append((tok[1:] != tok[:-1]).astype(np.int32))
        clean_parts[sp] = _rep_metrics(
            np.concatenate(raw6_l),
            np.concatenate(rec6_l),
            np.concatenate(tok_l),
            np.concatenate(res6_l),
            np.concatenate(sw_l) if sw_l else None,
        )
        clean_parts[f"{sp}_conditionals"] = _cond_breakdown(
            np.concatenate(raw6_l),
            np.concatenate(rec6_l),
            np.concatenate(res6_l),
            np.concatenate(tok_l),
            np.concatenate(prev6_l),
            np.concatenate(fn_l),
            np.zeros(sum(len(x) for x in raw6_l), dtype=np.int32),
        )

    # 2. D18 No-memory DAgger learner states (all + regimes + per-seed)
    dag_all_m = _rep_metrics(dag_rec["raw6"], dag_rec["recon6"], dag_rec["tok"], dag_rec["res6"], dag_rec["sw"])
    dag_cond = _cond_breakdown(
        dag_rec["raw6"], dag_rec["recon6"], dag_rec["res6"], dag_rec["tok"],
        dag_rec["prev6"], dag_rec["fn"], dag_rec["stick"],
    )
    da_dag = dag_rec["raw6"] - dag_rec["prev6"]
    dag_regimes = {
        "all_dagger_learner": dag_all_m,
        "high_force_stalled_fn12_va04": _rep_metrics(
            *[dag_rec[k][(dag_rec["fn"] > 12.0) & (np.abs(dag_rec["va"]) < 0.4)] for k in ("raw6", "recon6", "tok", "res6")]
        ),
        "high_force_stalled_or_stick3": _rep_metrics(
            *[dag_rec[k][(dag_rec["fn"] > 12.0) & ((np.abs(dag_rec["va"]) < 0.4) | (dag_rec["stick"] >= 3))] for k in ("raw6", "recon6", "tok", "res6")]
        ),
        "large_neg_grip_change_le_m0.05": _rep_metrics(
            *[dag_rec[k][da_dag <= -0.05] for k in ("raw6", "recon6", "tok", "res6")]
        ),
        "large_neg_grip_change_le_m0.08": _rep_metrics(
            *[dag_rec[k][da_dag <= -0.08] for k in ("raw6", "recon6", "tok", "res6")]
        ),
        "near_goal_abs_dz_le_10mm": _rep_metrics(
            *[dag_rec[k][np.abs(dag_rec["dz"]) <= 10.0] for k in ("raw6", "recon6", "tok", "res6")]
        ),
        "by_seed": {
            str(sd): _rep_metrics(
                *[dag_rec[k][dag_rec["seed"] == sd] for k in ("raw6", "recon6", "tok", "res6")]
            )
            for sd in SEEDS
        },
    }

    # 3. Held-out validation learner-state query bank M111 audit
    vb_raw6 = np.concatenate([r["raw_actions"][:, 6] for r in val_bank])
    vb_rec6 = np.concatenate([r["recon_actions"][:, 6] for r in val_bank])
    vb_tok = np.concatenate([r["tokens"] for r in val_bank])
    vb_res6 = np.concatenate([r["residuals"][:, 6] for r in val_bank])
    vb_prev6 = np.concatenate([r["prev_actions"][r["pref_len"] :, 6] for r in val_bank])
    vb_fn = np.concatenate([r["fn_tot"] for r in val_bank])
    vb_va = np.concatenate([r["v_along_mm_s"] for r in val_bank])
    vb_dz = np.concatenate([r["dz_mm"] for r in val_bank])
    vb_stick = np.concatenate([r["stick_count"] for r in val_bank])
    vb_sw = np.concatenate([(r["tokens"][1:] != r["tokens"][:-1]).astype(np.int32) for r in val_bank if len(r["tokens"]) > 1])
    vb_da = vb_raw6 - vb_prev6
    val_bank_rep = {
        "all_val_learner": _rep_metrics(vb_raw6, vb_rec6, vb_tok, vb_res6, vb_sw),
        "high_force_stalled_fn12_va04": _rep_metrics(
            *[arr[(vb_fn > 12.0) & (np.abs(vb_va) < 0.4)] for arr in (vb_raw6, vb_rec6, vb_tok, vb_res6)]
        ),
        "large_neg_grip_change_le_m0.05": _rep_metrics(
            *[arr[vb_da <= -0.05] for arr in (vb_raw6, vb_rec6, vb_tok, vb_res6)]
        ),
        "near_goal_abs_dz_le_10mm": _rep_metrics(
            *[arr[np.abs(vb_dz) <= 10.0] for arr in (vb_raw6, vb_rec6, vb_tok, vb_res6)]
        ),
        "conditionals": _cond_breakdown(vb_raw6, vb_rec6, vb_res6, vb_tok, vb_prev6, vb_fn, vb_stick),
    }

    # 4. Exact a[6] semantics audit
    a6_semantics = _audit_a6_semantics(clean_b, dag_rec)

    # 5. Common-state neural error decomposition across D17_ArmA_Ref, D18_ArmA_SFT_NoMem, D18_ArmB_DAgger_NoMem
    cm17 = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    val_eps = clean_b["episodes"]["val"]
    policy_decomp: dict[str, Any] = {}

    for pol_name in ("D17_ArmA_Ref", "D18_ArmA_SFT_NoMem", "D18_ArmB_DAgger_NoMem"):
        c_list, b_list, b_orac_list, c_plus_list, c_minus_list, b_plus_list, b_minus_list = [], [], [], [], [], [], []
        for sd in SEEDS:
            if pol_name == "D17_ArmA_Ref":
                ck = Path(next(r["snapshots"]["1600"] for r in cm17["runs"] if r["arm"] == "A" and int(r["seed"]) == sd))
                mdl, _, _ = load_d17_checkpoint(ck, device=device, arm_override="A")
                kind = "d17"
            elif pol_name == "D18_ArmA_SFT_NoMem":
                ck = D18_CKPT_DIR / f"seed_{sd}" / f"{D18_ARM_LABELS['A']}_round2_upd2400.pt"
                mdl, _, _ = load_d18_checkpoint(ck, device=device, arm_override="A")
                kind = "d18"
            else:
                ck = D18_CKPT_DIR / f"seed_{sd}" / f"{D18_ARM_LABELS['B']}_round2_upd2400.pt"
                mdl, _, _ = load_d18_checkpoint(ck, device=device, arm_override="B")
                kind = "d18"

            c_list.append(_eval_model_on_val_clean(mdl, kind, val_eps, book, device))
            b_list.append(_eval_model_on_val_bank(mdl, kind, val_bank, book, device, use_oracle_prev=False))
            b_orac_list.append(_eval_model_on_val_bank(mdl, kind, val_bank, book, device, use_oracle_prev=True))
            # Autoregressive prev_actions sensitivity (+/- 0.10 on prev_a[6])
            c_plus_list.append(_eval_model_on_val_clean(mdl, kind, val_eps, book, device, prev_delta=+0.10))
            c_minus_list.append(_eval_model_on_val_clean(mdl, kind, val_eps, book, device, prev_delta=-0.10))
            b_plus_list.append(_eval_model_on_val_bank(mdl, kind, val_bank, book, device, prev_delta=+0.10))
            b_minus_list.append(_eval_model_on_val_bank(mdl, kind, val_bank, book, device, prev_delta=-0.10))

        def _cat(lst):
            return {k: np.concatenate([x[k] for x in lst], axis=0) for k in lst[0]}

        dc = _cat(c_list)
        db = _cat(b_list)
        db_orac = _cat(b_orac_list)
        dc_p, dc_m = _cat(c_plus_list), _cat(c_minus_list)
        db_p, db_m = _cat(b_plus_list), _cat(b_minus_list)

        da_b = db["raw"][:, 6] - db["prev6"]
        m_hf_st = (db["fn"] > 12.0) & (np.abs(db["va"]) < 0.4)
        m_neg = da_b <= -0.05
        m_near = np.abs(db["dz"]) <= 10.0

        policy_decomp[pol_name] = {
            "clean_val": _decompose_prediction(dc, book),
            "val_learner_all": _decompose_prediction(db, book),
            "val_learner_oracle_prev_counterfactual": _decompose_prediction(db_orac, book),
            "val_learner_high_force_stalled": _decompose_prediction(db, book, m_hf_st),
            "val_learner_large_neg_da": _decompose_prediction(db, book, m_neg),
            "val_learner_near_goal": _decompose_prediction(db, book, m_near),
            "autoregressive_sensitivity": {
                "clean_val_dpred6_dprev6_pm0.10": float(np.mean((dc_p["pred6"] - dc_m["pred6"]) / 0.20)),
                "val_learner_dpred6_dprev6_pm0.10": float(np.mean((db_p["pred6"] - db_m["pred6"]) / 0.20)),
                "oracle_history_bias_shift": float(
                    np.mean(db["pred6"] - db["raw"][:, 6]) - np.mean(db_orac["pred6"] - db_orac["raw"][:, 6])
                ),
            },
        }

    out = {
        "elapsed_sec": float(time.time() - t0),
        "a6_semantics": a6_semantics,
        "m111_codebook_summary": {
            "n_total_protos": int(len(book)),
            "n_a6_eq_plus1": int(np.sum(book[:, 6] > 0.99)),
            "n_a6_eq_minus1": int(np.sum(book[:, 6] < -0.99)),
            "n_a6_in_m05_0": int(np.sum((book[:, 6] >= -0.5) & (book[:, 6] < 0.0))),
            "n_protos_with_abs_a2_gt_02": int(np.sum(np.abs(book[:, 2]) > 0.2)),
            "min_a6_among_abs_a2_gt_02": float(np.min(book[np.abs(book[:, 2]) > 0.2, 6])),
        },
        "clean_expert_m111_audit": clean_parts,
        "d18_dagger_m111_audit": {"regimes": dag_regimes, "conditionals": dag_cond},
        "val_learner_bank_m111_audit": val_bank_rep,
        "common_state_policy_decomposition": policy_decomp,
    }

    print("=== PART A SUMMARY ===", flush=True)
    for k, v in (
        ("Clean Train", clean_parts["train"]),
        ("Clean Val", clean_parts["val"]),
        ("D18 DAgger All", dag_regimes["all_dagger_learner"]),
        ("D18 DAgger HF-Stalled", dag_regimes["high_force_stalled_fn12_va04"]),
        ("D18 DAgger Neg dA<=-0.05", dag_regimes["large_neg_grip_change_le_m0.05"]),
        ("D18 DAgger NearGoal<=10mm", dag_regimes["near_goal_abs_dz_le_10mm"]),
        ("Val Learner All", val_bank_rep["all_val_learner"]),
    ):
        print(
            f"  {k:26s}: n={v['n']:5d} rep_bias={v['signed_rep_bias']:+.5f} rep_mae={v['rep_mae']:.5f} "
            f"sat={v['res_sat_freq']*100:5.2f}% tok!=3={v['non_primary_tok3_freq']*100:5.2f}%",
            flush=True,
        )
    for pn, pv in policy_decomp.items():
        c, b, bo = pv["clean_val"], pv["val_learner_all"], pv["val_learner_oracle_prev_counterfactual"]
        print(
            f"  [{pn:20s}] clean_val: rep={c['rep_bias']:+.4f} tok={c['tok_bias']:+.4f} res={c['res_bias']:+.4f} tot={c['total_bias']:+.4f} (mae={c['total_mae']:.4f}) | "
            f"val_lrn: rep={b['rep_bias']:+.4f} tok={b['tok_bias']:+.4f} res={b['res_bias']:+.4f} tot={b['total_bias']:+.4f} (mae={b['total_mae']:.4f}) | "
            f"orac_prev_tot={bo['total_bias']:+.4f} (dpred/dprev={pv['autoregressive_sensitivity']['val_learner_dpred6_dprev6_pm0.10']:.3f})",
            flush=True,
        )
    return out


if __name__ == "__main__":
    res = run_part_a()
    D19_OUT.mkdir(parents=True, exist_ok=True)
    # Persist intermediate checkpoint strictly inside D19_OUT; consolidated into d19_results.json later
    (D19_OUT / "d19_results.json").write_text(json.dumps({"part_a": res}, indent=2), encoding="utf-8")
