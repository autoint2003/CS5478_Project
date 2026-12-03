"""Part D — Comprehensive offline skill-level evaluation on donor-disjoint validation data.

Compares Arm A (Flat), Arm B (Skill-Conditioned), and Arm C (Independent Specialists)
across matched seeds (20, 21, 22) at both upd=1600 (primary) and upd=800 (D12 budget),
plus upd=400 check for small specialists.

All local motion metrics mask HANDOFF (token 111) per C2.
Unmasked HANDOFF false-positive rate and terminal HANDOFF recall are reported separately
for Arms A & B.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec, dim_names
from experiments.precision.d15_skill_specialized_imitation.d15_models import load_d15_checkpoint
from experiments.precision.d15_skill_specialized_imitation.io_util import write_json
from experiments.precision.d15_skill_specialized_imitation.part_c_train import collate_windows
from experiments.precision.d15_skill_specialized_imitation.paths import (
    CTX,
    OUT,
    RHO,
    SEEDS,
    SKILL_NAMES,
)
from models.m111_checkpoint import HANDOFF

DIMS = dim_names()

SKILL_PRIMARY_CHANNELS = {
    "CORRECT_DTHETA": [3, 4, 5],  # wx, wy, wz
    "CORRECT_DZ_INWARD": [0, 2, 3, 4, 6],  # vx, vz, wx, wy, grip
    "FINAL_DOWN_AND_SETTLE": [2, 6],  # vz, grip
}

CONTACT_SENSITIVE_SUBPHASES = {
    "dzIn_S1_bias",
    "dzIn_shallow_s1_tip",
    "dzIn_slip_dualloop",
    "dzIn_slip_brake_regrip",
    "dzIn_slip_nudge",
    "dtheta_restore_down_tilt",
}


def dz_submode(subphase: str) -> str:
    if subphase in ("dzIn_prep_down", "dzIn_S1_bias", "dzIn_shallow_s1_tip"):
        return "1_prep_and_S1"
    if subphase in ("dzIn_to_UP", "dzIn_to_UP_adaptive_fallback", "dzIn_pre_slip_hold"):
        return "2_to_UP_and_hold"
    if subphase == "dzIn_slip_dualloop":
        return "3_slip_dualloop"
    if subphase in ("dzIn_slip_brake_regrip", "dzIn_slip_nudge", "dzIn_slip_exit_hold"):
        return "4_brake_nudge_exit_hold"
    return "5_return_DOWN_and_settle"


@torch.no_grad()
def eval_skill_windows(
    model,
    arm: str,
    windows: list[dict[str, Any]],
    seg_bounds_by_traj_skill: dict[tuple[str, str], list[tuple[int, int]]],
    rare_tokens_global: set[int],
    book: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
    skill_name: str,
) -> dict[str, Any]:
    model.eval()
    if not windows:
        return {"n_steps": 0}

    pred_tok_all = []
    true_tok_all = []
    pred_res_all = []
    true_res_all = []
    raw_act_all = []
    recon_act_all = []
    pred_act_all = []
    unmasked_tok_all = []
    subphases_all = []
    stage_all = []  # "entry", "middle", "exit"

    for start in range(0, len(windows), 8):
        chunk = windows[start : start + 8]
        obs, prev, tokens, residuals, skill_ids, mask = collate_windows(chunk, device, max_pos=CTX)
        if arm == "B":
            logits, pred_res, _ = model(obs, prev, skill_ids=skill_ids)
        else:
            logits, pred_res, _ = model(obs, prev)

        unmasked_tok = torch.argmax(logits, dim=-1)
        logits_m = logits.clone()
        logits_m[..., HANDOFF] = float("-inf")
        masked_tok = torch.argmax(logits_m, dim=-1)

        for i, w in enumerate(chunk):
            act = mask[i]
            n_w = int(w["n_window_steps"])
            ctx_start = int(w["ctx_start"])
            tid = w["traj_id"]
            bounds = seg_bounds_by_traj_skill[(tid, skill_name)]

            pt = masked_tok[i][:n_w][act[:n_w]].cpu().numpy()
            ut = unmasked_tok[i][:n_w][act[:n_w]].cpu().numpy()
            tt = w["tokens"][act[:n_w].cpu().numpy()]
            pr = pred_res[i][:n_w][act[:n_w]].cpu().numpy()
            tr = w["residuals"][act[:n_w].cpu().numpy()]
            ra = w["raw_actions"][act[:n_w].cpu().numpy()]
            rc = w["recon_actions"][act[:n_w].cpu().numpy()]
            pa = np.clip(book[pt] + pr, -1.0, 1.0)

            active_local_idxs = np.nonzero(act[:n_w].cpu().numpy())[0]
            for local_idx in active_local_idxs:
                t_ep = ctx_start + int(local_idx)
                subphases_all.append(str(w["subphases"][local_idx]))
                # Find segment containing t_ep
                st_label = "middle"
                for a, b in bounds:
                    if a <= t_ep < b:
                        k_edge = min(10, max(1, (b - a) // 5))
                        if (t_ep - a) < k_edge:
                            st_label = "entry"
                        elif (b - t_ep) <= k_edge:
                            st_label = "exit"
                        else:
                            st_label = "middle"
                        break
                stage_all.append(st_label)

            pred_tok_all.append(pt)
            unmasked_tok_all.append(ut)
            true_tok_all.append(tt)
            pred_res_all.append(pr)
            true_res_all.append(tr)
            raw_act_all.append(ra)
            recon_act_all.append(rc)
            pred_act_all.append(pa)

    pt = np.concatenate(pred_tok_all)
    ut = np.concatenate(unmasked_tok_all)
    tt = np.concatenate(true_tok_all)
    pr = np.concatenate(pred_res_all, axis=0)
    tr = np.concatenate(true_res_all, axis=0)
    ra = np.concatenate(raw_act_all, axis=0)
    rc = np.concatenate(recon_act_all, axis=0)
    pa = np.concatenate(pred_act_all, axis=0)
    stages = np.asarray(stage_all)
    subphases = np.asarray(subphases_all)

    n = int(len(tt))
    err_raw = np.abs(pa - ra)
    err_recon = np.abs(pa - rc)
    wlinf_raw = np.max(err_raw * weights[None, :], axis=1)
    wlinf_recon = np.max(err_recon * weights[None, :], axis=1)
    res_mse_step = np.mean((pr - tr) ** 2, axis=1)

    # Rare token recall (among global train rare tokens present in this skill's val)
    rare_mask = np.asarray([int(t) in rare_tokens_global for t in tt], dtype=np.bool_)
    rare_recall = float(np.mean(pt[rare_mask] == tt[rare_mask])) if rare_mask.any() else None

    # Active-channel MAE (two definitions: nonzero |raw|>0.05 across all channels, and skill primary channels)
    nz_mask = np.abs(ra) > 0.05
    active_ch_mae_nz = float(np.mean(err_raw[nz_mask])) if nz_mask.any() else None
    prim_idx = SKILL_PRIMARY_CHANNELS.get(skill_name, list(range(7)))
    primary_ch_mae = float(np.mean(err_raw[:, prim_idx]))

    # Correction-direction accuracy: sign match where |raw_action| > 0.05
    dir_per_dim = {}
    all_dir_matches = []
    for d_i, d_name in enumerate(DIMS):
        sel = np.abs(ra[:, d_i]) > 0.05
        if sel.any():
            m = np.sign(pa[sel, d_i]) == np.sign(ra[sel, d_i])
            dir_per_dim[d_name] = {"acc": float(np.mean(m)), "n": int(sel.sum())}
            all_dir_matches.append(m)
        else:
            dir_per_dim[d_name] = {"acc": None, "n": 0}
    overall_dir_acc = (
        float(np.mean(np.concatenate(all_dir_matches))) if all_dir_matches else None
    )
    prim_dir_matches = [
        (np.sign(pa[np.abs(ra[:, d_i]) > 0.05, d_i]) == np.sign(ra[np.abs(ra[:, d_i]) > 0.05, d_i]))
        for d_i in prim_idx
        if (np.abs(ra[:, d_i]) > 0.05).any()
    ]
    primary_dir_acc = (
        float(np.mean(np.concatenate(prim_dir_matches))) if prim_dir_matches else None
    )

    # Segment stage breakdown (entry, middle, exit)
    stage_metrics = {}
    for st in ("entry", "middle", "exit"):
        sel = stages == st
        if sel.any():
            stage_metrics[st] = {
                "n": int(sel.sum()),
                "token_acc": float(np.mean(pt[sel] == tt[sel])),
                "resid_mse": float(np.mean(res_mse_step[sel])),
                "wlinf_vs_raw_mean": float(np.mean(wlinf_raw[sel])),
                "primary_ch_mae": float(np.mean(err_raw[sel][:, prim_idx])),
            }
        else:
            stage_metrics[st] = {"n": 0}

    # Contact-sensitive subset
    cs_mask = np.asarray(
        [(sp in CONTACT_SENSITIVE_SUBPHASES) or (abs(float(ra[k, 6])) > 0.15) for k, sp in enumerate(subphases)],
        dtype=np.bool_,
    )
    contact_sensitive = (
        {
            "n": int(cs_mask.sum()),
            "token_acc": float(np.mean(pt[cs_mask] == tt[cs_mask])),
            "resid_mse": float(np.mean(res_mse_step[cs_mask])),
            "wlinf_vs_raw_mean": float(np.mean(wlinf_raw[cs_mask])),
            "grip_mae": float(np.mean(err_raw[cs_mask, 6])),
            "vz_mae": float(np.mean(err_raw[cs_mask, 2])),
            "wx_mae": float(np.mean(err_raw[cs_mask, 3])),
        }
        if cs_mask.any()
        else {"n": 0}
    )

    # Submode breakdown (especially for CORRECT_DZ_INWARD)
    submode_metrics = {}
    if skill_name == "CORRECT_DZ_INWARD":
        submodes = np.asarray([dz_submode(sp) for sp in subphases])
        for sm in sorted(set(submodes.tolist())):
            sel = submodes == sm
            submode_metrics[sm] = {
                "n": int(sel.sum()),
                "token_acc": float(np.mean(pt[sel] == tt[sel])),
                "resid_mse": float(np.mean(res_mse_step[sel])),
                "wlinf_vs_raw_mean": float(np.mean(wlinf_raw[sel])),
                "per_channel_mae_vs_raw": {d: float(np.mean(err_raw[sel, i])) for i, d in enumerate(DIMS)},
            }
    else:
        for sp in sorted(set(subphases.tolist())):
            sel = subphases == sp
            submode_metrics[sp] = {
                "n": int(sel.sum()),
                "token_acc": float(np.mean(pt[sel] == tt[sel])),
                "resid_mse": float(np.mean(res_mse_step[sel])),
                "wlinf_vs_raw_mean": float(np.mean(wlinf_raw[sel])),
            }

    return {
        "n_steps": n,
        "token_acc": float(np.mean(pt == tt)),
        "rare_token_recall_global": rare_recall,
        "n_rare_steps_global": int(rare_mask.sum()),
        "resid_mse": float(np.mean(res_mse_step)),
        "wlinf_vs_raw_mean": float(np.mean(wlinf_raw)),
        "wlinf_vs_raw_p95": float(np.percentile(wlinf_raw, 95)),
        "wlinf_vs_recon_mean": float(np.mean(wlinf_recon)),
        "active_channel_mae_nz": active_ch_mae_nz,
        "primary_channel_mae": primary_ch_mae,
        "correction_direction_acc_all_nz": overall_dir_acc,
        "correction_direction_acc_primary": primary_dir_acc,
        "correction_direction_by_dim": dir_per_dim,
        "per_channel_mae_vs_raw": {d: float(np.mean(err_raw[:, i])) for i, d in enumerate(DIMS)},
        "per_channel_mae_vs_recon": {d: float(np.mean(err_recon[:, i])) for i, d in enumerate(DIMS)},
        "stage_metrics": stage_metrics,
        "contact_sensitive_metrics": contact_sensitive,
        "submode_metrics": submode_metrics,
        "unmasked_handoff_fp_rate": float(np.mean(ut == HANDOFF)),
    }


@torch.no_grad()
def eval_unmasked_handoff(model, arm: str, full_windows: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    model.eval()
    fp = n_mot = 0
    tp = n_hand = 0
    for start in range(0, len(full_windows), 8):
        chunk = full_windows[start : start + 8]
        obs, prev, tokens, _res, skill_ids, mask = collate_windows(chunk, device, max_pos=CTX)
        if arm == "B":
            logits, _, _ = model(obs, prev, skill_ids=skill_ids)
        else:
            logits, _, _ = model(obs, prev)
        pred = torch.argmax(logits, dim=-1)
        for i in range(len(chunk)):
            act = mask[i]
            tt = tokens[i][act]
            pp = pred[i][act]
            mot = tt != HANDOFF
            hand = tt == HANDOFF
            fp += int(((pp == HANDOFF) & mot).sum().item())
            n_mot += int(mot.sum().item())
            tp += int(((pp == HANDOFF) & hand).sum().item())
            n_hand += int(hand.sum().item())
    return {
        "handoff_fp_rate_on_motion": float(fp / max(1, n_mot)),
        "handoff_fp_count": int(fp),
        "n_motion_steps": int(n_mot),
        "terminal_handoff_recall": float(tp / max(1, n_hand)),
        "terminal_handoff_tp": int(tp),
        "n_terminal_handoff": int(n_hand),
    }


def _aggregate_seed_dicts(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys_num = [
        "token_acc",
        "rare_token_recall_global",
        "resid_mse",
        "wlinf_vs_raw_mean",
        "wlinf_vs_raw_p95",
        "wlinf_vs_recon_mean",
        "active_channel_mae_nz",
        "primary_channel_mae",
        "correction_direction_acc_all_nz",
        "correction_direction_acc_primary",
        "unmasked_handoff_fp_rate",
    ]
    out: dict[str, Any] = {}
    for k in keys_num:
        vals = [d[k] for d in per_seed.values() if d.get(k) is not None]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
        else:
            out[k] = None
    # Per-channel MAE
    out["per_channel_mae_vs_raw"] = {
        dim: {
            "mean": float(np.mean([d["per_channel_mae_vs_raw"][dim] for d in per_seed.values()])),
            "std": float(np.std([d["per_channel_mae_vs_raw"][dim] for d in per_seed.values()])),
        }
        for dim in DIMS
    }
    # Stage metrics
    out["stage_metrics"] = {}
    for st in ("entry", "middle", "exit"):
        if all(d["stage_metrics"][st].get("n", 0) > 0 for d in per_seed.values()):
            out["stage_metrics"][st] = {
                m: {
                    "mean": float(np.mean([d["stage_metrics"][st][m] for d in per_seed.values()])),
                    "std": float(np.std([d["stage_metrics"][st][m] for d in per_seed.values()])),
                }
                for m in ("token_acc", "resid_mse", "wlinf_vs_raw_mean", "primary_ch_mae")
            }
    # Contact-sensitive
    if all(d["contact_sensitive_metrics"].get("n", 0) > 0 for d in per_seed.values()):
        out["contact_sensitive_metrics"] = {
            m: {
                "mean": float(np.mean([d["contact_sensitive_metrics"][m] for d in per_seed.values()])),
                "std": float(np.std([d["contact_sensitive_metrics"][m] for d in per_seed.values()])),
            }
            for m in ("token_acc", "resid_mse", "wlinf_vs_raw_mean", "grip_mae", "vz_mae", "wx_mae")
        }
    # Submodes
    first = next(iter(per_seed.values()))
    out["submode_metrics"] = {}
    for sm in first["submode_metrics"]:
        out["submode_metrics"][sm] = {
            "n": first["submode_metrics"][sm]["n"],
            "token_acc_mean": float(np.mean([d["submode_metrics"][sm]["token_acc"] for d in per_seed.values()])),
            "token_acc_std": float(np.std([d["submode_metrics"][sm]["token_acc"] for d in per_seed.values()])),
            "resid_mse_mean": float(np.mean([d["submode_metrics"][sm]["resid_mse"] for d in per_seed.values()])),
            "wlinf_vs_raw_mean": float(np.mean([d["submode_metrics"][sm]["wlinf_vs_raw_mean"] for d in per_seed.values()])),
        }
    return out


def run_part_d() -> dict[str, Any]:
    bundle = torch.load(OUT / "dataset" / "d15_windows_ctx160.pt", weights_only=False)
    sk_va = bundle["skill_windows"]["val"]
    full_va = bundle["full_windows"]["val"]
    rare_tokens_global = set(int(t) for t in bundle["train_rare_tokens_global"])

    seg_bounds_by_traj_skill: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for s in bundle["segments"]:
        if s["split"] == "val":
            seg_bounds_by_traj_skill[(s["traj_id"], s["skill"])].append((int(s["start_step"]), int(s["end_step"])))

    codec = M111Codec.load(rho=RHO)
    weights = np.asarray(codec.weights, dtype=np.float32)
    book = np.asarray(codec.book, dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compare upd=1600 (primary converged), upd=800 (D12 budget), and upd=400 (Arm C small-skill convergence check)
    eval_results: dict[str, Any] = {
        "provenance": {
            "eval_split": "val (donor-disjoint, 9 episodes, 5 donors)",
            "handoff_masked_for_motion_metrics": True,
            "weights_for_wlinf": weights.tolist(),
            "dims": list(DIMS),
            "non_observed_production_skills": {
                "CORRECT_DX": {"observed": False, "val_steps": 0, "reason": "All clean corpus ICs satisfy |dx|<=6mm <= ex_tol=12mm"},
                "CORRECT_DZ_OUTWARD": {"observed": False, "val_steps": 0, "reason": "All DZ ICs have dz>=+10mm"},
                "ENTRY_GRIP_SETTLE": {"observed": False, "val_steps": 0, "reason": "All ICs enter with stable_instant=True"},
                "RESTORE_DOWN_STANDALONE": {"observed": False, "val_steps": 0, "reason": "Never triggered outside CORRECT_DTHETA"},
                "RECONFIGURE_A_B_C": {"observed": False, "val_steps": 0, "reason": "Disabled by PrecisionConfig.allow_mid_precision_reconfigure=False"},
            },
            "data_limited_val_note": {
                "CORRECT_DTHETA": "ONLY 1 donor (p34_ball_train_0019), 1 episode, 35 steps (dtheta_pivot+dtheta_settle only; 0 restore_down steps)"
            },
        },
        "budgets": {},
    }

    budget_specs = [
        ("upd_1600_primary", {"ArmA": 1600, "ArmB": 1600, "ArmC": {s: 1600 for s in SKILL_NAMES}}),
        ("upd_0800_d12_matched", {"ArmA": 800, "ArmB": 800, "ArmC": {s: 800 for s in SKILL_NAMES}}),
        ("upd_0400_small_spec_conv", {"ArmA": 1600, "ArmB": 1600, "ArmC": {"CORRECT_DZ_INWARD": 1600, "CORRECT_DTHETA": 400, "FINAL_DOWN_AND_SETTLE": 400}}),
    ]

    for b_name, b_cfg in budget_specs:
        by_arm_skill_seed: dict[str, dict[str, dict[str, Any]]] = {
            "ArmA_Flat": {sk: {} for sk in SKILL_NAMES},
            "ArmB_SkillCond": {sk: {} for sk in SKILL_NAMES},
            "ArmC_Specialists": {sk: {} for sk in SKILL_NAMES},
        }
        handoff_diag: dict[str, dict[str, Any]] = {"ArmA_Flat": {}, "ArmB_SkillCond": {}}

        for seed in SEEDS:
            s_key = str(seed)
            ckpt_a = OUT / "checkpoints" / f"seed_{seed}" / "ArmA_Flat" / f"checkpoint_upd_{b_cfg['ArmA']:04d}.pt"
            ckpt_b = OUT / "checkpoints" / f"seed_{seed}" / "ArmB_SkillCond" / f"checkpoint_upd_{b_cfg['ArmB']:04d}.pt"
            mod_a, _, _ = load_d15_checkpoint(ckpt_a, device)
            mod_b, _, _ = load_d15_checkpoint(ckpt_b, device)

            handoff_diag["ArmA_Flat"][s_key] = eval_unmasked_handoff(mod_a, "A", full_va, device)
            handoff_diag["ArmB_SkillCond"][s_key] = eval_unmasked_handoff(mod_b, "B", full_va, device)

            for sk in SKILL_NAMES:
                ckpt_c = OUT / "checkpoints" / f"seed_{seed}" / f"ArmC_{sk}" / f"checkpoint_upd_{b_cfg['ArmC'][sk]:04d}.pt"
                mod_c, _, _ = load_d15_checkpoint(ckpt_c, device)

                by_arm_skill_seed["ArmA_Flat"][sk][s_key] = eval_skill_windows(
                    mod_a, "A", sk_va[sk], seg_bounds_by_traj_skill, rare_tokens_global, book, weights, device, sk
                )
                by_arm_skill_seed["ArmB_SkillCond"][sk][s_key] = eval_skill_windows(
                    mod_b, "B", sk_va[sk], seg_bounds_by_traj_skill, rare_tokens_global, book, weights, device, sk
                )
                by_arm_skill_seed["ArmC_Specialists"][sk][s_key] = eval_skill_windows(
                    mod_c, "C", sk_va[sk], seg_bounds_by_traj_skill, rare_tokens_global, book, weights, device, sk
                )

        summary = {
            arm_name: {sk: _aggregate_seed_dicts(per_seed) for sk, per_seed in sk_dict.items()}
            for arm_name, sk_dict in by_arm_skill_seed.items()
        }
        eval_results["budgets"][b_name] = {
            "config": b_cfg,
            "summary_mean_std_across_seeds": summary,
            "per_seed": by_arm_skill_seed,
            "unmasked_handoff_diagnostics_ArmA_ArmB": handoff_diag,
        }

        print(f"=== [D15 Part D] {b_name} ===", flush=True)
        for sk in SKILL_NAMES:
            for arm_name in ("ArmA_Flat", "ArmB_SkillCond", "ArmC_Specialists"):
                sm = summary[arm_name][sk]
                print(
                    f"  {sk:<22} {arm_name:<16} acc={sm['token_acc']['mean']:.4f}±{sm['token_acc']['std']:.4f} "
                    f"resMSE={sm['resid_mse']['mean']:.5f} wLinf={sm['wlinf_vs_raw_mean']['mean']:.4f} "
                    f"primMAE={sm['primary_channel_mae']['mean']:.4f} dirAcc={sm['correction_direction_acc_primary']['mean']:.4f}",
                    flush=True,
                )

    write_json(OUT / "OFFLINE_SKILL_METRICS.json", eval_results)
    print(f"[D15 Part D] Wrote {OUT / 'OFFLINE_SKILL_METRICS.json'}", flush=True)
    return eval_results


if __name__ == "__main__":
    run_part_d()
