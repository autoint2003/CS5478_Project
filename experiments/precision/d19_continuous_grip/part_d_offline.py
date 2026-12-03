"""Part D — Offline Evaluation of D19 Arms A/B/C/D + D17 Arm A Reference."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
from experiments.precision.d19_continuous_grip.models_d19 import load_d19_checkpoint
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D17_OUT,
    D18_DATASET_DIR,
    D19_ARM_LABELS,
    D19_CKPT_DIR,
    D19_DATASET_DIR,
    D19_OUT,
    SEEDS,
    SLIP_SUBMODE_ID,
)
from models.m111_checkpoint import HANDOFF, load_m111_book


@torch.no_grad()
def _eval_d19_clean_val(
    mdl,
    kind: str,
    val_eps: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    mdl.eval()
    p7_l, ptok_l, pres6_l, graw_l = [], [], [], []
    raw_l, rec_l, ttok_l, prev_l = [], [], [], []
    fn_l, va_l, dz_l, seq_id_l, step_idx_l = [], [], [], [], []

    for ep_i, ep in enumerate(val_eps):
        idxs = np.where(ep["submode_ids"] == SLIP_SUBMODE_ID)[0]
        if len(idxs) == 0:
            continue
        obs = torch.as_tensor(ep["observations"], dtype=torch.float32, device=device)
        prev = torch.as_tensor(ep["prev_actions"], dtype=torch.float32, device=device)
        enh = torch.as_tensor(ep["enh_obs"], dtype=torch.float32, device=device)
        ref = torch.as_tensor(ep["ref_obs"], dtype=torch.float32, device=device)
        sub = torch.as_tensor(ep["submode_ids"], dtype=torch.long, device=device)

        B = len(idxs)
        L = min(int(idxs[-1]) + 1, CTX)
        bo = torch.zeros(B, L, obs.shape[-1], dtype=torch.float32, device=device)
        bp = torch.zeros(B, L, 7, dtype=torch.float32, device=device)
        be = torch.zeros(B, L, enh.shape[-1], dtype=torch.float32, device=device)
        br = torch.zeros(B, L, ref.shape[-1], dtype=torch.float32, device=device)
        bs = torch.zeros(B, L, dtype=torch.long, device=device)
        lps = []
        for bi, t in enumerate(idxs):
            c0 = max(0, int(t) + 1 - CTX)
            ln = int(t) + 1 - c0
            bo[bi, :ln] = obs[c0 : t + 1]
            bp[bi, :ln] = prev[c0 : t + 1]
            be[bi, :ln] = enh[c0 : t + 1]
            br[bi, :ln] = ref[c0 : t + 1]
            bs[bi, :ln] = sub[c0 : t + 1]
            lps.append(ln - 1)

        lp = torch.as_tensor(lps, dtype=torch.long, device=device)
        idx_b = torch.arange(B, device=device)
        if kind == "d17":
            logits, resid, _ = mdl(bo, bp, bs)
            lg = logits[idx_b, lp].clone()
            lg[:, HANDOFF] = float("-inf")
            ptok = torch.argmax(lg, dim=-1).cpu().numpy()
            pr = resid[idx_b, lp].cpu().numpy()
            pact = np.clip(book[ptok] + pr, -1.0, 1.0)
            gr = pact[:, 6].copy()
        else:
            out = mdl(bo, bp, bs, be, br)
            lg = out["logits"][idx_b, lp].clone()
            lg[:, HANDOFF] = float("-inf")
            ptok = torch.argmax(lg, dim=-1).cpu().numpy()
            pr = out["res"][idx_b, lp].cpu().numpy()
            pact = np.clip(book[ptok] + pr, -1.0, 1.0)
            if out["grip_raw"] is not None:
                gr = out["grip_raw"][idx_b, lp].cpu().numpy()
                pact[:, 6] = np.clip(gr, -1.0, 1.0)
            else:
                gr = pact[:, 6].copy()

        p7_l.append(pact)
        ptok_l.append(ptok)
        pres6_l.append(pr[:, 6])
        graw_l.append(gr)
        raw_l.append(ep["raw_actions"][idxs])
        rec_l.append(ep["recon_actions"][idxs])
        ttok_l.append(ep["tokens"][idxs])
        prev_l.append(ep["prev_actions"][idxs])
        fn_l.append(ep["raw_phys"][idxs, 2] + ep["raw_phys"][idxs, 3])
        va_l.append(ep["raw_phys"][idxs, 12])
        dz_l.append(ep["raw_phys"][idxs, 15])
        seq_id_l.append(np.full(B, ep_i, dtype=np.int32))
        step_idx_l.append(np.arange(B, dtype=np.int32))

    return {
        "pred": np.concatenate(p7_l, axis=0),
        "pred_tok": np.concatenate(ptok_l),
        "pred_res6": np.concatenate(pres6_l),
        "grip_raw": np.concatenate(graw_l),
        "raw": np.concatenate(raw_l, axis=0),
        "recon": np.concatenate(rec_l, axis=0),
        "target_tok": np.concatenate(ttok_l),
        "prev": np.concatenate(prev_l, axis=0),
        "fn": np.concatenate(fn_l),
        "va": np.concatenate(va_l),
        "dz": np.concatenate(dz_l),
        "stick": np.zeros(sum(len(x) for x in fn_l), dtype=np.int32),
        "seq_id": np.concatenate(seq_id_l),
        "step_idx": np.concatenate(step_idx_l),
    }


@torch.no_grad()
def _eval_d19_val_bank(
    mdl,
    kind: str,
    records: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    mdl.eval()
    p7_l, ptok_l, pres6_l, graw_l = [], [], [], []
    raw_l, rec_l, ttok_l, prev_l = [], [], [], []
    fn_l, va_l, dz_l, stick_l, seq_id_l, step_idx_l = [], [], [], [], [], []

    for rec_i, rec in enumerate(records):
        pref = int(rec["pref_len"])
        nq = int(rec["n_queries"])
        obs = torch.as_tensor(rec["observations"], dtype=torch.float32, device=device)
        prev = torch.as_tensor(rec["prev_actions"], dtype=torch.float32, device=device)
        enh = torch.as_tensor(rec["enh_obs"], dtype=torch.float32, device=device)
        ref = torch.as_tensor(rec["ref_obs"], dtype=torch.float32, device=device)
        sub = torch.as_tensor(rec["submode_ids"], dtype=torch.long, device=device)

        for s0 in range(0, nq, 64):
            s1 = min(nq, s0 + 64)
            B = s1 - s0
            bo = torch.zeros(B, CTX, obs.shape[-1], dtype=torch.float32, device=device)
            bp = torch.zeros(B, CTX, 7, dtype=torch.float32, device=device)
            be = torch.zeros(B, CTX, enh.shape[-1], dtype=torch.float32, device=device)
            br = torch.zeros(B, CTX, ref.shape[-1], dtype=torch.float32, device=device)
            bs = torch.zeros(B, CTX, dtype=torch.long, device=device)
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
            ml = max(lps) + 1
            bo, bp, be, br, bs = bo[:, :ml], bp[:, :ml], be[:, :ml], br[:, :ml], bs[:, :ml]
            lp = torch.as_tensor(lps, dtype=torch.long, device=device)
            idx_b = torch.arange(B, device=device)
            if kind == "d17":
                logits, resid, _ = mdl(bo, bp, bs)
                lg = logits[idx_b, lp].clone()
                lg[:, HANDOFF] = float("-inf")
                ptok = torch.argmax(lg, dim=-1).cpu().numpy()
                pr = resid[idx_b, lp].cpu().numpy()
                pact = np.clip(book[ptok] + pr, -1.0, 1.0)
                gr = pact[:, 6].copy()
            else:
                out = mdl(bo, bp, bs, be, br)
                lg = out["logits"][idx_b, lp].clone()
                lg[:, HANDOFF] = float("-inf")
                ptok = torch.argmax(lg, dim=-1).cpu().numpy()
                pr = out["res"][idx_b, lp].cpu().numpy()
                pact = np.clip(book[ptok] + pr, -1.0, 1.0)
                if out["grip_raw"] is not None:
                    gr = out["grip_raw"][idx_b, lp].cpu().numpy()
                    pact[:, 6] = np.clip(gr, -1.0, 1.0)
                else:
                    gr = pact[:, 6].copy()
            p7_l.append(pact)
            ptok_l.append(ptok)
            pres6_l.append(pr[:, 6])
            graw_l.append(gr)

        raw_l.append(rec["raw_actions"])
        rec_l.append(rec["recon_actions"])
        ttok_l.append(rec["tokens"])
        prev_l.append(rec["prev_actions"][pref : pref + nq])
        fn_l.append(rec["fn_tot"])
        va_l.append(rec["v_along_mm_s"])
        dz_l.append(rec["dz_mm"])
        stick_l.append(rec["stick_count"])
        seq_id_l.append(np.full(nq, rec_i, dtype=np.int32))
        step_idx_l.append(np.arange(nq, dtype=np.int32))

    return {
        "pred": np.concatenate(p7_l, axis=0),
        "pred_tok": np.concatenate(ptok_l),
        "pred_res6": np.concatenate(pres6_l),
        "grip_raw": np.concatenate(graw_l),
        "raw": np.concatenate(raw_l, axis=0),
        "recon": np.concatenate(rec_l, axis=0),
        "target_tok": np.concatenate(ttok_l),
        "prev": np.concatenate(prev_l, axis=0),
        "fn": np.concatenate(fn_l),
        "va": np.concatenate(va_l),
        "dz": np.concatenate(dz_l),
        "stick": np.concatenate(stick_l),
        "seq_id": np.concatenate(seq_id_l),
        "step_idx": np.concatenate(step_idx_l),
    }


def _compute_metrics(d: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, Any]:
    if mask is None:
        mask = np.ones(len(d["pred"]), dtype=bool)
    n = int(np.sum(mask))
    if n == 0:
        return {"n": 0}
    pred = d["pred"][mask]
    raw = d["raw"][mask]
    prev = d["prev"][mask]
    gr = d["grip_raw"][mask]
    pres6 = d["pred_res6"][mask]

    gd = pred[:, 6] - raw[:, 6]
    da_exp = raw[:, 6] - prev[:, 6]
    da_pred = pred[:, 6] - prev[:, 6]
    da_err = da_pred - da_exp

    neg_m = da_exp <= -0.05
    neg_strict_m = da_exp <= -0.08

    # Consecutive-step temporal smoothness & temporal grip-change error
    same_seq = (d["seq_id"][1:] == d["seq_id"][:-1]) & (d["step_idx"][1:] == d["step_idx"][:-1] + 1) & mask[1:] & mask[:-1]
    if np.any(same_seq):
        dp6 = d["pred"][1:][same_seq, 6] - d["pred"][:-1][same_seq, 6]
        dr6 = d["raw"][1:][same_seq, 6] - d["raw"][:-1][same_seq, 6]
        dp7 = d["pred"][1:][same_seq] - d["pred"][:-1][same_seq]
        dr7 = d["raw"][1:][same_seq] - d["raw"][:-1][same_seq]
        smooth_grip_tv = float(np.mean(np.abs(dp6)))
        smooth_grip_rms = float(np.sqrt(np.mean(dp6 ** 2)))
        exp_grip_tv = float(np.mean(np.abs(dr6)))
        temp_dgrip_mae = float(np.mean(np.abs(dp6 - dr6)))
        smooth_7d_l2 = float(np.mean(np.linalg.norm(dp7, axis=-1)))
        exp_7d_l2 = float(np.mean(np.linalg.norm(dr7, axis=-1)))
    else:
        smooth_grip_tv = smooth_grip_rms = exp_grip_tv = temp_dgrip_mae = smooth_7d_l2 = exp_7d_l2 = None

    err06 = pred[:, :6] - raw[:, :6]
    return {
        "n": n,
        "grip_mae": float(np.mean(np.abs(gd))),
        "grip_rmse": float(np.sqrt(np.mean(gd ** 2))),
        "grip_signed_bias": float(np.mean(gd)),
        "grip_step_change_mae": float(np.mean(np.abs(da_err))),
        "grip_temporal_diff_mae": temp_dgrip_mae,
        "large_neg_corr_le_m0.05": {
            "n": int(np.sum(neg_m)),
            "grip_mae": float(np.mean(np.abs(gd[neg_m]))) if np.any(neg_m) else None,
            "grip_rmse": float(np.sqrt(np.mean(gd[neg_m] ** 2))) if np.any(neg_m) else None,
            "grip_bias": float(np.mean(gd[neg_m])) if np.any(neg_m) else None,
        },
        "large_neg_corr_le_m0.08": {
            "n": int(np.sum(neg_strict_m)),
            "grip_mae": float(np.mean(np.abs(gd[neg_strict_m]))) if np.any(neg_strict_m) else None,
            "grip_bias": float(np.mean(gd[neg_strict_m])) if np.any(neg_strict_m) else None,
        },
        "grip_bound_sat_freq": float(np.mean(np.abs(pred[:, 6]) >= 0.999)),
        "grip_raw_oob_freq": float(np.mean(np.abs(gr) > 1.0)),
        "m111_res6_sat_freq": float(np.mean(np.abs(pres6) >= 0.449)),
        "temporal_smoothness_grip_tv": smooth_grip_tv,
        "temporal_smoothness_grip_rms": smooth_grip_rms,
        "expert_grip_tv": exp_grip_tv,
        "temporal_smoothness_7d_l2": smooth_7d_l2,
        "expert_7d_l2": exp_7d_l2,
        "a06_l2": float(np.mean(np.linalg.norm(err06, axis=-1))),
        "a06_mae": float(np.mean(np.abs(err06))),
        "a02_trans_l2": float(np.mean(np.linalg.norm(err06[:, :3], axis=-1))),
        "a35_rot_l2": float(np.mean(np.linalg.norm(err06[:, 3:6], axis=-1))),
        "a2_height_mae": float(np.mean(np.abs(err06[:, 2]))),
        "a2_height_bias": float(np.mean(err06[:, 2])),
        "aux_tok_acc": float(np.mean(d["pred_tok"][mask] == d["target_tok"][mask])),
    }


def _pack_regimes(d: dict[str, np.ndarray], *, is_bank: bool) -> dict[str, Any]:
    out = {"all": _compute_metrics(d)}
    if is_bank:
        m_norm = (d["fn"] >= 4.0) & (d["fn"] <= 9.5) & (d["va"] >= -3.0) & (d["va"] <= -0.3) & (d["stick"] == 0)
        da = d["raw"][:, 6] - d["prev"][:, 6]
        m_hf_corr = (d["fn"] >= 10.0) | (d["stick"] >= 2) | (da <= -0.05)
        m_hf_only = d["fn"] >= 12.0
        m_hf_stalled = (d["fn"] > 12.0) & (np.abs(d["va"]) < 0.4)
        out["normal_slip"] = _compute_metrics(d, m_norm)
        out["high_force_correction"] = _compute_metrics(d, m_hf_corr)
        out["high_force_ge12N"] = _compute_metrics(d, m_hf_only)
        out["high_force_stalled"] = _compute_metrics(d, m_hf_stalled)
    else:
        m_norm = (d["fn"] >= 4.0) & (d["fn"] <= 9.5) & (d["va"] >= -3.0) & (d["va"] <= -0.3)
        m_hf = d["fn"] >= 7.0
        out["normal_slip"] = _compute_metrics(d, m_norm)
        out["high_force_ge7N"] = _compute_metrics(d, m_hf)
    return out


def run_part_d() -> dict[str, Any]:
    t0 = time.time()
    print("=== PART D: Offline Evaluation (Clean Val & Held-Out Val Learner Bank) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, dtype=np.float32)

    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    val_eps = clean_b["episodes"]["val"]
    val_bank = torch.load(D19_DATASET_DIR / "val_learner_query_bank.pt", weights_only=False)["records"]
    cm17 = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))

    arms_eval = ("D17_ArmA_Ref", "A", "B", "C", "D")
    results: dict[str, Any] = {}
    for arm in arms_eval:
        c_seeds, b_seeds = [], []
        per_seed = {}
        for sd in SEEDS:
            if arm == "D17_ArmA_Ref":
                ck = Path(next(r["snapshots"]["1600"] for r in cm17["runs"] if r["arm"] == "A" and int(r["seed"]) == sd))
                mdl, _, _ = load_d17_checkpoint(ck, device=device, arm_override="A")
                kind = "d17"
            else:
                ck = D19_CKPT_DIR / f"seed_{sd}" / f"{D19_ARM_LABELS[arm]}_round2_upd2400.pt"
                mdl, _, _ = load_d19_checkpoint(ck, device=device, arm_override=arm)
                kind = "d19"

            dc = _eval_d19_clean_val(mdl, kind, val_eps, book, device)
            db = _eval_d19_val_bank(mdl, kind, val_bank, book, device)
            c_seeds.append(dc)
            b_seeds.append(db)
            per_seed[str(sd)] = {
                "clean_val": _pack_regimes(dc, is_bank=False),
                "val_learner_bank": _pack_regimes(db, is_bank=True),
            }

        def _cat(lst):
            out_d = {}
            for k in lst[0]:
                arrs = [x[k] for x in lst]
                if k == "seq_id":
                    # Offset seq_id per seed so consecutive smoothness doesn't bridge across seeds
                    arrs = [a + i * 10000 for i, a in enumerate(arrs)]
                out_d[k] = np.concatenate(arrs, axis=0)
            return out_d

        dc_pool = _cat(c_seeds)
        db_pool = _cat(b_seeds)
        key = "D17_ArmA_Ref" if arm == "D17_ArmA_Ref" else D19_ARM_LABELS[arm]
        results[key] = {
            "clean_val": _pack_regimes(dc_pool, is_bank=False),
            "val_learner_bank": _pack_regimes(db_pool, is_bank=True),
            "per_seed": per_seed,
        }
        cv = results[key]["clean_val"]["all"]
        vb = results[key]["val_learner_bank"]["all"]
        vb_ns = results[key]["val_learner_bank"]["normal_slip"]
        vb_hf = results[key]["val_learner_bank"]["high_force_correction"]
        print(
            f"  [{key:28s}] CleanVal: bias={cv['grip_signed_bias']:+.4f} mae={cv['grip_mae']:.4f} rmse={cv['grip_rmse']:.4f} | "
            f"ValLrn All: bias={vb['grip_signed_bias']:+.4f} mae={vb['grip_mae']:.4f} rmse={vb['grip_rmse']:.4f} "
            f"(Norm: bias={vb_ns['grip_signed_bias']:+.4f} mae={vb_ns['grip_mae']:.4f} | "
            f"HFCorr: bias={vb_hf['grip_signed_bias']:+.4f} mae={vb_hf['grip_mae']:.4f}) "
            f"a06_l2={vb['a06_l2']:.4f} tv={vb['temporal_smoothness_grip_tv']:.4f}",
            flush=True,
        )

    # Factorial offline contrasts
    def _oc(k1: str, k2: str) -> dict[str, Any]:
        l1, l2 = D19_ARM_LABELS[k1], D19_ARM_LABELS[k2]
        out_c = {}
        for split, reg in (
            ("clean_val_all", ("clean_val", "all")),
            ("val_lrn_all", ("val_learner_bank", "all")),
            ("val_lrn_normal_slip", ("val_learner_bank", "normal_slip")),
            ("val_lrn_hf_corr", ("val_learner_bank", "high_force_correction")),
            ("val_lrn_hf_stalled", ("val_learner_bank", "high_force_stalled")),
        ):
            m1 = results[l1][reg[0]][reg[1]]
            m2 = results[l2][reg[0]][reg[1]]
            out_c[split] = {
                "grip_mae_delta": float(m1["grip_mae"] - m2["grip_mae"]),
                "grip_rmse_delta": float(m1["grip_rmse"] - m2["grip_rmse"]),
                "grip_bias_delta": float(m1["grip_signed_bias"] - m2["grip_signed_bias"]),
                "grip_abs_bias_reduction": float(abs(m2["grip_signed_bias"]) - abs(m1["grip_signed_bias"])),
                "a06_l2_delta": float(m1["a06_l2"] - m2["a06_l2"]),
            }
        return out_c

    contrasts = {
        "B_minus_A_ContGrip_under_SFT": _oc("B", "A"),
        "D_minus_C_ContGrip_under_DAgger": _oc("D", "C"),
        "C_minus_A_DAgger_under_M111": _oc("C", "A"),
        "D_minus_B_DAgger_under_ContGrip": _oc("D", "B"),
    }

    return {
        "elapsed_sec": float(time.time() - t0),
        "by_arm": results,
        "offline_contrasts": contrasts,
    }


if __name__ == "__main__":
    res = run_part_d()
    res_p = D19_OUT / "d19_results.json"
    blob = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else {}
    blob["part_d"] = res
    res_p.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    print(f"PART D COMPLETE in {res['elapsed_sec']:.1f}s -> {res_p}")
