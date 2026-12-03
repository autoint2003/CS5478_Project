"""Part D — Offline submode evaluation (D1), previous-action sensitivity (D2), and feedback sensitivity (D3).

Produces:
  - results/experiments/d16_dz_submode_feedback/OFFLINE_SUBMODE_METRICS.json
  - results/experiments/d16_dz_submode_feedback/ACTION_HISTORY_SENSITIVITY.json
  - results/experiments/d16_dz_submode_feedback/FEEDBACK_SENSITIVITY.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.finger_vertical import U_OPEN_HAND
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d16_dz_submode_feedback.d16_models import load_d16_checkpoint
from experiments.precision.d16_dz_submode_feedback.io_util import write_json
from experiments.precision.d16_dz_submode_feedback.part_c_train import collate_windows, forward_arm
from experiments.precision.d16_dz_submode_feedback.paths import (
    CRITICAL_SUBMODES,
    CTX,
    D16_OUT,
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
    rare_dz_set: set[int],
    rare_d15_set: set[int],
) -> dict[str, Any]:
    n = len(tt)
    if n == 0:
        return {"n_steps": 0}
    tok_acc = float((pt == tt).mean())
    fp_handoff = float((ut == HANDOFF).mean())

    rare_dz_mask = np.isin(tt, list(rare_dz_set))
    rare_d15_mask = np.isin(tt, list(rare_d15_set))
    rare_dz_recall = float((pt[rare_dz_mask] == tt[rare_dz_mask]).mean()) if rare_dz_mask.any() else None
    rare_d15_recall = float((pt[rare_d15_mask] == tt[rare_d15_mask]).mean()) if rare_d15_mask.any() else None

    resid_mse = float(np.mean((pr - tr) ** 2))
    abs_err = np.abs(pa - ra)
    wlinf = (abs_err * weights[None, :]).max(axis=1)
    ch_mae = abs_err.mean(axis=0)

    # Correction-direction sign accuracy across active channels (|raw[c]| > 0.05)
    act_mask = np.abs(ra) > 0.05
    if act_mask.any():
        dir_acc = float((np.sign(pa[act_mask]) == np.sign(ra[act_mask])).mean())
    else:
        dir_acc = None

    return {
        "n_steps": int(n),
        "tok_acc": tok_acc,
        "rare_dz_recall": rare_dz_recall,
        "n_rare_dz": int(rare_dz_mask.sum()),
        "rare_d15_recall": rare_d15_recall,
        "n_rare_d15": int(rare_d15_mask.sum()),
        "resid_mse": resid_mse,
        "wlinf_mean": float(wlinf.mean()),
        "wlinf_p95": float(np.percentile(wlinf, 95)),
        "grip_mae": float(ch_mae[6]),
        "v_mae": float(ch_mae[0:3].mean()),
        "w_mae": float(ch_mae[3:6].mean()),
        "vx_mae": float(ch_mae[0]),
        "vy_mae": float(ch_mae[1]),
        "vz_mae": float(ch_mae[2]),
        "wx_mae": float(ch_mae[3]),
        "wy_mae": float(ch_mae[4]),
        "wz_mae": float(ch_mae[5]),
        "dir_acc": dir_acc,
        "fp_handoff_rate": fp_handoff,
    }


def _agg_seed_dicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    out: dict[str, Any] = {}
    keys = [k for k in rows[0].keys() if k not in ("n_steps", "n_rare_dz", "n_rare_d15")]
    out["n_steps"] = rows[0]["n_steps"]
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "per_seed": [float(v) for v in vals]}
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
) -> dict[str, Any]:
    """Run batched inference over val_windows and reconstruct aligned episode-order predictions."""
    model.eval()
    ep_map = {e["traj_id"]: e for e in episodes}
    ep_preds: dict[str, dict[str, np.ndarray]] = {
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
        obs, prev, tokens, residuals, submode_ids, mask = collate_windows(chunk, device, max_pos=CTX)
        logits, pred_res, _ = forward_arm(model, arm, obs, prev, submode_ids)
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


def run_d1_offline(
    bundle: dict[str, Any],
    ckpt_manifest: dict[str, Any],
    codec: M111Codec,
    device: torch.device,
) -> dict[str, Any]:
    val_windows = bundle["windows"]["val"]
    val_eps = bundle["episodes"]["val"]
    rare_dz_set = set(int(t) for t in bundle["dz_rare_tokens_lt_1pct"])
    rare_d15_set = set(int(t) for t in bundle["d15_global_rare_tokens"])
    book = codec.book
    weights = codec.weights

    # Concatenate ground truth + metadata in episode order
    tt_all, tr_all, ra_all, sm_all, donor_all, stage_all, trans_pair_all = [], [], [], [], [], [], []
    for e in val_eps:
        n = int(e["n_dz"])
        sm_ids = e["submode_ids"]
        entry = e["submode_entry"]
        exit_ = e["submode_exit"]

        # Transition proximity & exact transition boundary tagging
        b_idx = np.unique(np.concatenate([np.where(entry)[0], np.where(exit_)[0]]))
        dist = np.min(np.abs(np.arange(n)[:, None] - b_idx[None, :]), axis=1)
        stages = []
        pairs = []
        # Compute boundary pair label for every step belonging to a submode
        # For each step, track prev_submode -> cur_submode (at entry) and cur_submode -> next_submode (at exit)
        seg_prev = ["START"] * n
        seg_next = ["END"] * n
        a = 0
        while a < n:
            b = a + 1
            while b < n and sm_ids[b] == sm_ids[a]:
                b += 1
            p_name = SUBMODE_NAMES[int(sm_ids[a - 1])] if a > 0 else "EP_START"
            n_name = SUBMODE_NAMES[int(sm_ids[b])] if b < n else "FINAL_DOWN_AND_SETTLE"
            for t in range(a, b):
                seg_prev[t] = p_name
                seg_next[t] = n_name
            a = b

        for t in range(n):
            if entry[t]:
                stages.append("submode_entry")
            elif exit_[t]:
                stages.append("submode_exit")
            elif dist[t] <= 3:
                stages.append("near_transition")
            else:
                stages.append("steady_state")

            # Special transition bucket tag
            cur_name = SUBMODE_NAMES[int(sm_ids[t])]
            if (seg_prev[t] == "pre_slip_hold" and cur_name == "slip_dualloop" and t - np.where(entry[: t + 1])[0][-1] <= 3) or (
                cur_name == "pre_slip_hold" and seg_next[t] == "slip_dualloop" and np.where(exit_[t:])[0][0] <= 3
            ):
                pairs.append("pre_slip_hold->slip_dualloop")
            elif (seg_prev[t] == "slip_dualloop" and cur_name == "contact_brake_regrip" and t - np.where(entry[: t + 1])[0][-1] <= 3) or (
                cur_name == "slip_dualloop" and seg_next[t] == "contact_brake_regrip" and np.where(exit_[t:])[0][0] <= 3
            ):
                pairs.append("slip_dualloop->contact_brake_regrip")
            elif (seg_prev[t] == "contact_brake_regrip" and cur_name == "exit_hold" and t - np.where(entry[: t + 1])[0][-1] <= 3) or (
                cur_name == "contact_brake_regrip" and seg_next[t] == "exit_hold" and np.where(exit_[t:])[0][0] <= 3
            ):
                pairs.append("contact_brake_regrip->exit_hold")
            else:
                pairs.append("other")

        tt_all.append(e["tokens"])
        tr_all.append(e["residuals"])
        ra_all.append(e["raw_actions"])
        sm_all.append(sm_ids)
        donor_all.extend([e["donor_id"]] * n)
        stage_all.extend(stages)
        trans_pair_all.extend(pairs)

    tt = np.concatenate(tt_all)
    tr = np.concatenate(tr_all, axis=0)
    ra = np.concatenate(ra_all, axis=0)
    sm = np.concatenate(sm_all)
    stage_arr = np.asarray(stage_all)
    pair_arr = np.asarray(trans_pair_all)
    donor_arr = np.asarray(donor_all)

    # Index checkpoints by (arm, seed, update)
    ckpt_map: dict[tuple[str, int, int], str] = {}
    for r in ckpt_manifest["runs"]:
        for upd_s, p in r["snapshots"].items():
            ckpt_map[(r["arm"], int(r["seed"]), int(upd_s))] = p

    out: dict[str, Any] = {"by_update": {}}
    for upd in (1600, 800):
        upd_block: dict[str, Any] = {}
        for arm in ARMS:
            seed_overall = []
            seed_by_submode: dict[str, list[dict[str, Any]]] = defaultdict(list)
            seed_by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
            seed_by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
            seed_ret_by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
            seed_by_donor: dict[str, list[dict[str, Any]]] = defaultdict(list)

            for seed in SEEDS:
                model, _, _ = load_d16_checkpoint(Path(ckpt_map[(arm, seed, upd)]), device, arm_override=arm)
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
                        rare_dz_set=rare_dz_set,
                        rare_d15_set=rare_d15_set,
                    )

                seed_overall.append(_m(np.ones(len(tt), dtype=bool)))
                for sid, sm_name in enumerate(SUBMODE_NAMES):
                    m = sm == sid
                    if m.any():
                        seed_by_submode[sm_name].append(_m(m))
                for st_name in ("steady_state", "submode_entry", "submode_exit", "near_transition"):
                    m = stage_arr == st_name
                    if m.any():
                        seed_by_stage[st_name].append(_m(m))
                # Also aggregate all non-steady boundary/near-transition steps
                m_nt_all = stage_arr != "steady_state"
                seed_by_stage["all_entry_exit_near"].append(_m(m_nt_all))

                for pr_name in (
                    "pre_slip_hold->slip_dualloop",
                    "slip_dualloop->contact_brake_regrip",
                    "contact_brake_regrip->exit_hold",
                ):
                    m = pair_arr == pr_name
                    if m.any():
                        seed_by_pair[pr_name].append(_m(m))

                ret_id = SUBMODE_TO_ID["return_DOWN"]
                for st_name in ("steady_state", "submode_entry", "submode_exit", "near_transition"):
                    m = (sm == ret_id) & (stage_arr == st_name)
                    if m.any():
                        seed_ret_by_stage[st_name].append(_m(m))

                for d_id in sorted(set(donor_all)):
                    m = donor_arr == d_id
                    seed_by_donor[d_id].append(_m(m))

            # Macro-averages across supported submodes and critical submodes
            macro_supported = {}
            macro_critical = {}
            for key in ("tok_acc", "resid_mse", "wlinf_mean", "grip_mae", "v_mae", "w_mae", "dir_acc"):
                vals_sup = [
                    np.mean([r[key] for r in seed_by_submode[sm_name] if r.get(key) is not None])
                    for sm_name in SUPPORTED_SUBMODES
                    if seed_by_submode[sm_name]
                ]
                vals_crit = [
                    np.mean([r[key] for r in seed_by_submode[sm_name] if r.get(key) is not None])
                    for sm_name in CRITICAL_SUBMODES
                    if seed_by_submode[sm_name]
                ]
                macro_supported[key] = float(np.mean(vals_sup)) if vals_sup else None
                macro_critical[key] = float(np.mean(vals_crit)) if vals_crit else None

            upd_block[arm] = {
                "step_weighted_overall": _agg_seed_dicts(seed_overall),
                "macro_averaged_supported_submodes": macro_supported,
                "macro_averaged_critical_submodes": macro_critical,
                "per_submode": {k: _agg_seed_dicts(v) for k, v in seed_by_submode.items()},
                "by_transition_stage": {k: _agg_seed_dicts(v) for k, v in seed_by_stage.items()},
                "key_transition_windows_pm3": {k: _agg_seed_dicts(v) for k, v in seed_by_pair.items()},
                "return_DOWN_by_stage": {k: _agg_seed_dicts(v) for k, v in seed_ret_by_stage.items()},
                "per_val_donor": {k: _agg_seed_dicts(v) for k, v in seed_by_donor.items()},
            }
        out["by_update"][str(upd)] = upd_block

    write_json(D16_OUT / "OFFLINE_SUBMODE_METRICS.json", out)
    return out


@torch.no_grad()
def _eval_batch_single_last_step(
    model,
    arm: str,
    obs_list: list[np.ndarray],
    prev_list: list[np.ndarray],
    sm_list: list[np.ndarray],
    book: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate causal prefixes and return (tokens[-1], actions[-1]) for each sample."""
    n = len(obs_list)
    max_t = max(len(o) for o in obs_list)
    obs_b = torch.zeros(n, max_t, 39, dtype=torch.float32, device=device)
    prev_b = torch.zeros(n, max_t, 7, dtype=torch.float32, device=device)
    sm_b = torch.zeros(n, max_t, dtype=torch.long, device=device)
    lens = [len(o) for o in obs_list]
    for i in range(n):
        L = lens[i]
        obs_b[i, :L] = torch.as_tensor(obs_list[i], dtype=torch.float32, device=device)
        prev_b[i, :L] = torch.as_tensor(prev_list[i], dtype=torch.float32, device=device)
        sm_b[i, :L] = torch.as_tensor(sm_list[i], dtype=torch.long, device=device)

    toks_all = np.zeros(n, np.int64)
    acts_all = np.zeros((n, 7), np.float32)
    for s in range(0, n, 32):
        e = min(n, s + 32)
        logits, pred_res, _ = forward_arm(model, arm, obs_b[s:e], prev_b[s:e], sm_b[s:e])
        logits[..., HANDOFF] = float("-inf")
        pt = torch.argmax(logits, dim=-1)
        for j in range(e - s):
            L = lens[s + j] - 1
            tk = int(pt[j, L].item())
            rs = pred_res[j, L].cpu().numpy()
            toks_all[s + j] = tk
            acts_all[s + j] = np.clip(book[tk] + rs, -1.0, 1.0)
    return toks_all, acts_all


def run_d2_action_history_sensitivity(
    bundle: dict[str, Any],
    ckpt_manifest: dict[str, Any],
    codec: M111Codec,
    device: torch.device,
) -> dict[str, Any]:
    """D2: Counterfactual prev_action interventions on trained Arms A and B (upd=1600)."""
    val_eps = bundle["episodes"]["val"]
    ckpt_map = {
        (r["arm"], int(r["seed"])): r["snapshots"]["1600"]
        for r in ckpt_manifest["runs"]
        if r["arm"] in ("A", "B")
    }

    # Compute empirical in-support grip ranges per submode on val (and train)
    grip_bounds: dict[str, tuple[float, float]] = {}
    for sm_name in SUBMODE_NAMES:
        sid = SUBMODE_TO_ID[sm_name]
        gs = np.concatenate([e["raw_actions"][e["submode_ids"] == sid, 6] for e in val_eps if (e["submode_ids"] == sid).any()])
        grip_bounds[sm_name] = (float(gs.min()), float(gs.max()))

    # 1) Transition stale-history counterfactuals (k = 1, 2, 5 steps after entering target submode)
    target_transitions = [
        ("pre_slip_hold", "slip_dualloop"),
        ("slip_dualloop", "contact_brake_regrip"),
        ("contact_brake_regrip", "exit_hold"),
        ("exit_hold", "return_DOWN"),
    ]
    stale_samples: list[dict[str, Any]] = []
    for e in val_eps:
        sm = e["submode_ids"]
        n = int(e["n_dz"])
        # segment boundaries
        segs = []
        a = 0
        while a < n:
            b = a + 1
            while b < n and sm[b] == sm[a]:
                b += 1
            segs.append((SUBMODE_NAMES[int(sm[a])], a, b))
            a = b
        for idx in range(1, len(segs)):
            prev_name, pa_start, pa_end = segs[idx - 1]
            cur_name, cur_start, cur_end = segs[idx]
            if (prev_name, cur_name) not in target_transitions:
                continue
            for k in (1, 2, 5):
                t = cur_start + k
                if t >= cur_end:
                    continue
                cs = max(0, t + 1 - CTX)
                obs_ctx = e["observations"][cs : t + 1]
                prev_gen = e["prev_actions"][cs : t + 1].copy()
                sm_ctx = e["submode_ids"][cs : t + 1]
                # Replace post-entry prev_actions [cur_start..t] with genuine prior-submode tail actions
                prev_stale = prev_gen.copy()
                tail = e["raw_actions"][max(pa_start, pa_end - (k + 1)) : pa_end]
                # Tile if prior submode shorter than k+1 (e.g. 10-step pre_slip_hold easily covers k<=5)
                loc_entry = cur_start - cs
                for j in range(k + 1):
                    prev_stale[loc_entry + j] = tail[j % len(tail)]
                stale_samples.append(
                    {
                        "transition": f"{prev_name}->{cur_name}",
                        "k_after_entry": k,
                        "obs": obs_ctx,
                        "prev_genuine": prev_gen,
                        "prev_stale": prev_stale,
                        "sm": sm_ctx,
                    }
                )
            # Also at k=0 (exact entry), genuine prev is ALREADY stale; test counterfactual in-mode prev!
            t0 = cur_start
            if cur_end - cur_start >= 3:
                cs = max(0, t0 + 1 - CTX)
                obs_ctx = e["observations"][cs : t0 + 1]
                prev_gen0 = e["prev_actions"][cs : t0 + 1].copy()
                prev_inmode0 = prev_gen0.copy()
                # Replace the last step's prev_action with the episode's own in-mode action at cur_start+1 (counterfactual)
                prev_inmode0[-1] = e["raw_actions"][cur_start + 1]
                stale_samples.append(
                    {
                        "transition": f"{prev_name}->{cur_name}",
                        "k_after_entry": 0,
                        "obs": obs_ctx,
                        "prev_genuine": prev_gen0,
                        "prev_stale": prev_inmode0,  # comparing entry_with_prior_prev vs counterfactual_inmode_prev
                        "sm": e["submode_ids"][cs : t0 + 1],
                    }
                )

    # 2) Steady-state grip perturbations (in-support vs OOD stress)
    steady_samples: list[dict[str, Any]] = []
    for sm_name in ("pre_slip_hold", "slip_dualloop", "contact_brake_regrip", "return_DOWN"):
        sid = SUBMODE_TO_ID[sm_name]
        g_lo, g_hi = grip_bounds[sm_name]
        for e in val_eps:
            idxs = np.where(e["submode_ids"] == sid)[0]
            if len(idxs) == 0:
                continue
            step = 1 if len(idxs) <= 40 else max(1, len(idxs) // 12)
            for t in idxs[::step]:
                if t < 5:
                    continue
                cs = max(0, int(t) + 1 - CTX)
                obs_ctx = e["observations"][cs : int(t) + 1]
                prev_gen = e["prev_actions"][cs : int(t) + 1].copy()
                sm_ctx = e["submode_ids"][cs : int(t) + 1]
                # Perturb last 5 steps of prev_actions[:, 6]
                for tag, delta, clip_support in (
                    ("in_support_minus_0.15", -0.15, True),
                    ("in_support_plus_0.15", +0.15, True),
                    ("ood_stress_minus_0.50", -0.50, False),
                    ("ood_stress_plus_0.50", +0.50, False),
                ):
                    p_cf = prev_gen.copy()
                    sl = slice(max(0, len(p_cf) - 5), len(p_cf))
                    if clip_support:
                        p_cf[sl, 6] = np.clip(p_cf[sl, 6] + delta, g_lo, g_hi)
                        actual_shift = float(np.mean(np.abs(p_cf[sl, 6] - prev_gen[sl, 6])))
                    else:
                        p_cf[sl, 6] = np.clip(p_cf[sl, 6] + delta, -1.0, 1.0)
                        actual_shift = float(np.mean(np.abs(p_cf[sl, 6] - prev_gen[sl, 6])))
                    if actual_shift < 0.02:
                        continue
                    steady_samples.append(
                        {
                            "submode": sm_name,
                            "perturbation": tag,
                            "in_support": clip_support,
                            "actual_prev_grip_shift": actual_shift,
                            "obs": obs_ctx,
                            "prev_genuine": prev_gen,
                            "prev_cf": p_cf,
                            "sm": sm_ctx,
                        }
                    )

    results: dict[str, Any] = {"stale_submode_counterfactuals": {}, "grip_perturbations": {}}
    for arm in ("A", "B"):
        stale_by_bucket: dict[str, list[dict[str, float]]] = defaultdict(list)
        pert_by_bucket: dict[str, list[dict[str, float]]] = defaultdict(list)

        for seed in SEEDS:
            model, _, _ = load_d16_checkpoint(Path(ckpt_map[(arm, seed)]), device, arm_override=arm)

            # Evaluate stale counterfactuals
            t_gen, a_gen = _eval_batch_single_last_step(
                model, arm, [s["obs"] for s in stale_samples], [s["prev_genuine"] for s in stale_samples], [s["sm"] for s in stale_samples], codec.book, device
            )
            t_st, a_st = _eval_batch_single_last_step(
                model, arm, [s["obs"] for s in stale_samples], [s["prev_stale"] for s in stale_samples], [s["sm"] for s in stale_samples], codec.book, device
            )
            for idx, s in enumerate(stale_samples):
                key = f"{s['transition']}__k{s['k_after_entry']}"
                wld = float(np.max(np.abs(a_st[idx] - a_gen[idx]) * codec.weights))
                l2d = float(np.linalg.norm(a_st[idx] - a_gen[idx]))
                g_delta = float(a_st[idx, 6] - a_gen[idx, 6])
                g_flip = float((a_st[idx, 6] > 0) != (a_gen[idx, 6] > 0))
                m_flip = float(np.any((np.abs(a_gen[idx, :6]) > 0.05) & (np.sign(a_st[idx, :6]) != np.sign(a_gen[idx, :6]))))
                stale_by_bucket[key].append(
                    {
                        "tok_changed": float(t_st[idx] != t_gen[idx]),
                        "grip_delta_signed": g_delta,
                        "grip_delta_abs": abs(g_delta),
                        "grip_sign_flip": g_flip,
                        "motion_dir_change": m_flip,
                        "l2_diff": l2d,
                        "wlinf_diff": wld,
                    }
                )

            # Evaluate steady grip perturbations
            t_pg, a_pg = _eval_batch_single_last_step(
                model, arm, [s["obs"] for s in steady_samples], [s["prev_genuine"] for s in steady_samples], [s["sm"] for s in steady_samples], codec.book, device
            )
            t_pc, a_pc = _eval_batch_single_last_step(
                model, arm, [s["obs"] for s in steady_samples], [s["prev_cf"] for s in steady_samples], [s["sm"] for s in steady_samples], codec.book, device
            )
            for idx, s in enumerate(steady_samples):
                key = f"{s['submode']}__{s['perturbation']}"
                wld = float(np.max(np.abs(a_pc[idx] - a_pg[idx]) * codec.weights))
                l2d = float(np.linalg.norm(a_pc[idx] - a_pg[idx]))
                g_delta = float(a_pc[idx, 6] - a_pg[idx, 6])
                g_flip = float((a_pc[idx, 6] > 0) != (a_pg[idx, 6] > 0))
                pert_by_bucket[key].append(
                    {
                        "n_eval": 1,
                        "in_support": float(s["in_support"]),
                        "prev_grip_shift_mag": s["actual_prev_grip_shift"],
                        "tok_changed": float(t_pc[idx] != t_pg[idx]),
                        "grip_delta_signed": g_delta,
                        "grip_delta_abs": abs(g_delta),
                        "grip_gain_ratio": abs(g_delta) / max(1e-6, s["actual_prev_grip_shift"]),
                        "grip_sign_flip": g_flip,
                        "l2_diff": l2d,
                        "wlinf_diff": wld,
                    }
                )
            del model

        results["stale_submode_counterfactuals"][arm] = {
            k: {
                "n": len(v),
                "tok_change_rate": float(np.mean([r["tok_changed"] for r in v])),
                "grip_delta_signed_mean": float(np.mean([r["grip_delta_signed"] for r in v])),
                "grip_delta_abs_mean": float(np.mean([r["grip_delta_abs"] for r in v])),
                "grip_sign_flip_rate": float(np.mean([r["grip_sign_flip"] for r in v])),
                "motion_dir_change_rate": float(np.mean([r["motion_dir_change"] for r in v])),
                "l2_diff_mean": float(np.mean([r["l2_diff"] for r in v])),
                "wlinf_diff_mean": float(np.mean([r["wlinf_diff"] for r in v])),
            }
            for k, v in sorted(stale_by_bucket.items())
        }
        results["grip_perturbations"][arm] = {
            k: {
                "n": len(v),
                "in_support": bool(v[0]["in_support"] > 0.5),
                "prev_grip_shift_mag_mean": float(np.mean([r["prev_grip_shift_mag"] for r in v])),
                "tok_change_rate": float(np.mean([r["tok_changed"] for r in v])),
                "grip_delta_signed_mean": float(np.mean([r["grip_delta_signed"] for r in v])),
                "grip_delta_abs_mean": float(np.mean([r["grip_delta_abs"] for r in v])),
                "grip_gain_ratio_mean": float(np.mean([r["grip_gain_ratio"] for r in v])),
                "grip_sign_flip_rate": float(np.mean([r["grip_sign_flip"] for r in v])),
                "l2_diff_mean": float(np.mean([r["l2_diff"] for r in v])),
                "wlinf_diff_mean": float(np.mean([r["wlinf_diff"] for r in v])),
            }
            for k, v in sorted(pert_by_bucket.items())
        }

    results["methodology_notes"] = {
        "purpose": "Controlled input-sensitivity diagnostic at fixed held-out observations & submode conditioning.",
        "caution": "Sensitivity alone does not prove closed-loop failure causation; must be interpreted jointly with Part E rollouts.",
        "in_support_vs_ood": "in_support_* perturbations clip perturbed prev_action[6] inside the submode's observed val grip range; ood_stress_* tests +/-0.50 perturbations.",
    }
    write_json(D16_OUT / "ACTION_HISTORY_SENSITIVITY.json", results)
    return results


@torch.no_grad()
def run_d3_feedback_sensitivity(
    bundle: dict[str, Any],
    ckpt_manifest: dict[str, Any],
    codec: M111Codec,
    device: torch.device,
) -> dict[str, Any]:
    """D3: Matched recorded-state feedback sensitivity & synthetic single-step obs sensitivity vs Oracle."""
    val_windows = bundle["windows"]["val"]
    val_eps = bundle["episodes"]["val"]
    ckpt_map = {(r["arm"], int(r["seed"])): r["snapshots"]["1600"] for r in ckpt_manifest["runs"]}

    # Concatenate ground truth episode order
    obs_all = np.concatenate([e["observations"] for e in val_eps], axis=0)
    ra_all = np.concatenate([e["raw_actions"] for e in val_eps], axis=0)
    sm_all = np.concatenate([e["submode_ids"] for e in val_eps], axis=0)
    fn_all = np.concatenate([e["fn_tot"] for e in val_eps], axis=0)
    dz_all = np.concatenate([e["e_signed_mm"][:, 2] for e in val_eps], axis=0)
    al_all = np.concatenate([e["alpha_up_deg"] for e in val_eps], axis=0)
    v_along_all = (obs_all[:, 30:33] * 2.0) @ U_OPEN_HAND

    # Pre-collect model predictions for all 4 arms x 3 seeds on valid states
    preds_by_arm_seed: dict[tuple[str, int], np.ndarray] = {}
    for arm in ARMS:
        for seed in SEEDS:
            model, _, _ = load_d16_checkpoint(Path(ckpt_map[(arm, seed)]), device, arm_override=arm)
            ep_preds = _predict_windows_stepwise(model, arm, val_windows, val_eps, codec.book, device)
            preds_by_arm_seed[(arm, seed)] = np.concatenate([ep_preds[e["traj_id"]]["pa"] for e in val_eps], axis=0)
            del model

    def _compare_bins(mask_lo: np.ndarray, mask_hi: np.ndarray, feature_vals: np.ndarray, ch: int, fn_stat=np.mean):
        x_lo = float(np.mean(feature_vals[mask_lo]))
        x_hi = float(np.mean(feature_vals[mask_hi]))
        dx = x_hi - x_lo
        y_orc_lo = float(fn_stat(ra_all[mask_lo, ch]))
        y_orc_hi = float(fn_stat(ra_all[mask_hi, ch]))
        out = {
            "n_lo": int(mask_lo.sum()),
            "n_hi": int(mask_hi.sum()),
            "feature_mean_lo": x_lo,
            "feature_mean_hi": x_hi,
            "oracle": {
                "mean_lo": y_orc_lo,
                "mean_hi": y_orc_hi,
                "delta": y_orc_hi - y_orc_lo,
                "slope": float((y_orc_hi - y_orc_lo) / dx) if abs(dx) > 1e-9 else None,
            },
        }
        for arm in ARMS:
            lo_s = [float(fn_stat(preds_by_arm_seed[(arm, s)][mask_lo, ch])) for s in SEEDS]
            hi_s = [float(fn_stat(preds_by_arm_seed[(arm, s)][mask_hi, ch])) for s in SEEDS]
            d_s = [h - l for l, h in zip(lo_s, hi_s)]
            out[arm] = {
                "mean_lo": float(np.mean(lo_s)),
                "mean_hi": float(np.mean(hi_s)),
                "delta_mean": float(np.mean(d_s)),
                "delta_std": float(np.std(d_s)),
                "slope_mean": float(np.mean(d_s) / dx) if abs(dx) > 1e-9 else None,
            }
        return out

    sm_slip = sm_all == SUBMODE_TO_ID["slip_dualloop"]
    sm_brk = sm_all == SUBMODE_TO_ID["contact_brake_regrip"]
    sm_ret = sm_all == SUBMODE_TO_ID["return_DOWN"]

    matched_recorded = {
        "contact_force_in_slip_dualloop": _compare_bins(
            sm_slip & (fn_all < 5.5) & (np.abs(v_along_all) < 0.002) & (dz_all > 10.0),
            sm_slip & (fn_all > 8.5) & (np.abs(v_along_all) < 0.002) & (dz_all > 10.0),
            fn_all,
            ch=6,
        ),
        "contact_force_in_brake_regrip": _compare_bins(
            sm_brk & (fn_all < 13.5),
            sm_brk & (fn_all > 14.5),
            fn_all,
            ch=6,
        ),
        "slip_velocity_in_slip_dualloop": _compare_bins(
            # Lo: sticking/positive v_along > -0.0003; Hi: fast inward slip v_along < -0.0015 (matched fn_tot in [5, 8.5])
            sm_slip & (v_along_all > -0.0003) & (fn_all >= 5.0) & (fn_all <= 8.5),
            sm_slip & (v_along_all < -0.0015) & (fn_all >= 5.0) & (fn_all <= 8.5),
            v_along_all * 1000.0,  # mm/s
            ch=6,
        ),
        "vertical_error_across_8mm_stop_threshold": _compare_bins(
            sm_slip & (dz_all > 8.0) & (dz_all <= 10.5),
            sm_brk & (dz_all >= 5.5) & (dz_all <= 8.0),
            dz_all,
            ch=6,
        ),
        "angular_error_in_return_DOWN_omega_norm": {
            # Compare |w_body| at large angle from DOWN (alpha_up in [20, 60]) vs near DOWN (alpha_up in [165, 178])
            "alpha_20_60_vs_165_178": _compare_bins(
                sm_ret & (al_all >= 20.0) & (al_all <= 60.0),
                sm_ret & (al_all >= 165.0) & (al_all <= 178.0),
                al_all,
                ch=3,
                fn_stat=lambda x: float(np.mean(np.abs(x))),
            ),
        },
    }

    # Secondary synthetic single-step obs sensitivity (finite differences on last step obs[-1])
    # Select deterministic held-out prefixes from slip_dualloop, contact_brake_regrip, return_DOWN
    probe_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sm_name in ("slip_dualloop", "contact_brake_regrip", "return_DOWN"):
        sid = SUBMODE_TO_ID[sm_name]
        for e in val_eps:
            idxs = np.where(e["submode_ids"] == sid)[0]
            if len(idxs) == 0:
                continue
            stride = max(1, len(idxs) // 8)
            for t in idxs[::stride][:8]:
                cs = max(0, int(t) + 1 - CTX)
                probe_samples[sm_name].append(
                    {
                        "obs": e["observations"][cs : int(t) + 1].copy(),
                        "prev": e["prev_actions"][cs : int(t) + 1].copy(),
                        "sm": e["submode_ids"][cs : int(t) + 1].copy(),
                    }
                )

    def _rotate_gh_alpha(gh_norm: np.ndarray, delta_deg: float) -> np.ndarray:
        """Rotate normalized gravity vector toward/away from -U_OPEN_HAND by delta_deg (keeps norm intact)."""
        g = np.asarray(gh_norm, np.float64)
        gn = float(np.linalg.norm(g))
        if gn < 1e-6:
            return g.astype(np.float32)
        gh_u = g / gn
        u = np.asarray(U_OPEN_HAND, np.float64)
        # component orthogonal to u
        perp = -gh_u - float(np.dot(-gh_u, u)) * u
        pn = float(np.linalg.norm(perp))
        if pn < 1e-6:
            return g.astype(np.float32)
        perp_u = perp / pn
        cur_a = float(np.arccos(np.clip(np.dot(-gh_u, u), -1.0, 1.0)))
        new_a = float(np.clip(cur_a + np.radians(delta_deg), 0.0, np.pi))
        new_neg_g = np.cos(new_a) * u + np.sin(new_a) * perp_u
        return (-gn * new_neg_g).astype(np.float32)

    synth_results: dict[str, Any] = {}
    probe_specs = [
        ("slip_dualloop_fn_plus_4N", "slip_dualloop", "fn_tot + 4N (obs[10:12]+=0.10)", 6),
        ("slip_dualloop_v_along_minus_4mmps", "slip_dualloop", "v_along - 4mm/s (obs[30]-=0.002)", 6),
        ("slip_dualloop_dz_minus_4mm", "slip_dualloop", "dz - 4mm (obs[29]-=0.016)", 6),
        ("brake_regrip_fn_plus_4N", "contact_brake_regrip", "fn_tot + 4N (obs[10:12]+=0.10)", 6),
        ("return_DOWN_alpha_plus_15deg", "return_DOWN", "alpha_up + 15deg (rotate obs[15:18])", 3),
    ]

    for arm in ARMS:
        arm_s: dict[str, list[dict[str, float]]] = defaultdict(list)
        for seed in SEEDS:
            model, _, _ = load_d16_checkpoint(Path(ckpt_map[(arm, seed)]), device, arm_override=arm)
            for pname, sm_name, _desc, ch in probe_specs:
                plist = probe_samples[sm_name]
                obs_base = [p["obs"] for p in plist]
                prev_base = [p["prev"] for p in plist]
                sm_base = [p["sm"] for p in plist]
                obs_mod = []
                for o in obs_base:
                    om = o.copy()
                    if pname in ("slip_dualloop_fn_plus_4N", "brake_regrip_fn_plus_4N"):
                        om[-1, 10:12] = np.clip(om[-1, 10:12] + 0.10, 0.0, 1.0)
                    elif pname == "slip_dualloop_v_along_minus_4mmps":
                        om[-1, 30:33] = np.clip(om[-1, 30:33] - 0.002 * U_OPEN_HAND, -1.0, 1.0)
                    elif pname == "slip_dualloop_dz_minus_4mm":
                        om[-1, 29] = float(np.clip(om[-1, 29] - 0.004 / 0.25, -1.0, 1.0))
                    elif pname == "return_DOWN_alpha_plus_15deg":
                        om[-1, 15:18] = _rotate_gh_alpha(om[-1, 15:18], +15.0)
                    obs_mod.append(om)
                t0, a0 = _eval_batch_single_last_step(model, arm, obs_base, prev_base, sm_base, codec.book, device)
                t1, a1 = _eval_batch_single_last_step(model, arm, obs_mod, prev_base, sm_base, codec.book, device)
                arm_s[pname].append(
                    {
                        "tok_change_rate": float((t0 != t1).mean()),
                        "target_ch_delta_mean": float((a1[:, ch] - a0[:, ch]).mean()),
                        "target_ch_abs_delta_mean": float(np.abs(a1[:, ch] - a0[:, ch]).mean()),
                        "l2_diff_mean": float(np.linalg.norm(a1 - a0, axis=1).mean()),
                    }
                )
            del model
        synth_results[arm] = {
            pname: {
                "desc": desc,
                "tok_change_rate_mean": float(np.mean([r["tok_change_rate"] for r in arm_s[pname]])),
                "target_ch_delta_mean": float(np.mean([r["target_ch_delta_mean"] for r in arm_s[pname]])),
                "target_ch_abs_delta_mean": float(np.mean([r["target_ch_abs_delta_mean"] for r in arm_s[pname]])),
                "l2_diff_mean": float(np.mean([r["l2_diff_mean"] for r in arm_s[pname]])),
            }
            for pname, _sm, desc, _ch in probe_specs
        }

    out = {
        "matched_recorded_state_sensitivity": matched_recorded,
        "oracle_analytical_reference_slopes": {
            "slip_dualloop_ForceP_d_grip_d_fn": -0.08 * 0.35,  # -0.028 per N instantaneous
            "brake_regrip_ForceP_d_grip_d_fn": -0.22 * 0.35,  # -0.077 per N instantaneous
            "evaluate_slip_goal_8mm_step_jump": "+1.24 grip jump from ~-0.29 to +0.95 when dz crosses axis_tol<=8.0mm",
        },
        "synthetic_single_step_obs_sensitivity": synth_results,
        "limitations": [
            "Synthetic single-step perturbations alter one obs[-1] feature while keeping prior obs[-15:-1] and prev_actions fixed, breaking physical contact-force/velocity coupling.",
            "Local sensitivity does not imply global closed-loop stability.",
        ],
    }
    write_json(D16_OUT / "FEEDBACK_SENSITIVITY.json", out)
    return out


def run_part_d() -> None:
    bundle = torch.load(D16_OUT / "dataset" / "d16_dz_inward_ctx160.pt", weights_only=False)
    ckpt_manifest = json.loads((D16_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    codec = M111Codec.load(rho=RHO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[D16 Part D1] Computing offline submode & transition-stage metrics...", flush=True)
    d1 = run_d1_offline(bundle, ckpt_manifest, codec, device)
    print("[D16 Part D2] Computing previous-action dependence audit (Arms A & B)...", flush=True)
    d2 = run_d2_action_history_sensitivity(bundle, ckpt_manifest, codec, device)
    print("[D16 Part D3] Computing feedback sensitivity diagnostics (Arms A/B/C/D vs Oracle)...", flush=True)
    d3 = run_d3_feedback_sensitivity(bundle, ckpt_manifest, codec, device)

    u1600 = d1["by_update"]["1600"]
    for arm in ARMS:
        ov = u1600[arm]["step_weighted_overall"]
        mc = u1600[arm]["macro_averaged_critical_submodes"]
        print(
            f"  [Part D1 upd=1600] Arm {arm}: step_acc={ov['tok_acc']['mean']:.4f}, grip_mae={ov['grip_mae']['mean']:.4f}, "
            f"crit_macro_acc={mc['tok_acc']:.4f}, crit_macro_grip_mae={mc['grip_mae']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    run_part_d()
