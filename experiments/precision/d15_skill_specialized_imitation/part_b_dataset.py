"""Part B — Build skill-aligned causal context datasets (CTX=160) and DATASET_MANIFEST.json.

All inputs come strictly from D15 clean on-policy NPZ episodes:
  - 39D observable observation + 7D prior actually-executed action (causal)
  - No hidden Oracle FSM inputs in specialist or flat model inputs
  - Arm B receives only current high-level motion skill ID in {0, 1, 2}
    (staying at 2=FINAL_DOWN_AND_SETTLE on the final HANDOFF step to avoid leaking HANDOFF)
  - Preceding observable history (up to CTX=160) is preserved across skill entry
  - Non-overlapping supervision via exact loss_mask (every step supervised once)
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d1_m111_fidelity_attribution.codec import dim_names
from experiments.precision.d15_skill_specialized_imitation.io_util import write_json
from experiments.precision.d15_skill_specialized_imitation.paths import (
    CTX,
    MANIFEST_045,
    OUT,
    RHO,
    SKILL_NAMES,
    SKILL_TO_ID,
)
from models.m111_checkpoint import HANDOFF, MOTION_K

DIMS = dim_names()
STRIDE = CTX // 2  # 80-step stride with up to 80..160 steps of causal prefix context


def load_clean_episodes() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ext_path = OUT / "episodes" / "EXTRACTION_SUMMARY.json"
    ext = __import__("json").loads(ext_path.read_text(encoding="utf-8"))
    episodes = []
    for meta in ext["episodes"]:
        z = np.load(OUT / meta["npz_relpath"], allow_pickle=True)
        n = int(z["observations"].shape[0])
        skills = [str(s) for s in z["skills"]]
        subphases = [str(s) for s in z["subphases"]]
        skill_entry = np.asarray(z["skill_entry"], np.bool_)
        skill_exit = np.asarray(z["skill_exit"], np.bool_)
        episodes.append(
            {
                "traj_id": str(meta["traj_id"]),
                "donor_id": str(meta["donor_id"]),
                "family": str(meta["family"]),
                "split": str(meta["split"]),
                "n_motion": n,
                "observations": np.asarray(z["observations"], np.float32),
                "prev_actions": np.asarray(z["prev_actions"], np.float32),
                "raw_actions": np.asarray(z["raw_actions"], np.float32),
                "recon_actions": np.asarray(z["recon_actions"], np.float32),
                "tokens": np.asarray(z["tokens"], np.int64),
                "residuals": np.asarray(z["residuals"], np.float32),
                "wlinf": np.asarray(z["wlinf"], np.float32),
                "outside_all_balls": np.asarray(z["outside_all_balls"], np.bool_),
                "skills": skills,
                "subphases": subphases,
                "skill_entry": skill_entry,
                "skill_exit": skill_exit,
                "bilateral": np.asarray(z["bilateral"], np.bool_),
                "contact_mode": [str(c) for c in z["contact_mode"]],
                "support_side": [str(s) for s in z["support_side"]],
                "fn_L": np.asarray(z["fn_L"], np.float32),
                "fn_R": np.asarray(z["fn_R"], np.float32),
                "fn_tot": np.asarray(z["fn_tot"], np.float32),
                "e_signed_mm": np.asarray(z["e_signed_mm"], np.float32),
                "e_pos_mm": np.asarray(z["e_pos_mm"], np.float32),
                "dtheta_deg": np.asarray(z["dtheta_deg"], np.float32),
                "terminal_obs": np.asarray(z["terminal_obs"], np.float32),
                "terminal_prev_action": np.asarray(z["terminal_prev_action"], np.float32),
                "terminal_handoff_id": int(z["terminal_handoff_id"]),
            }
        )
    return ext, episodes


def extract_skill_segments(ep: dict[str, Any]) -> list[dict[str, Any]]:
    """Split episode motion sequence [0, n_motion) into contiguous skill segments."""
    n = ep["n_motion"]
    skills = ep["skills"]
    subphases = ep["subphases"]
    segs: list[dict[str, Any]] = []
    a = 0
    seg_idx = 0
    while a < n:
        sk = skills[a]
        b = a + 1
        while b < n and skills[b] == sk:
            b += 1
        if not bool(ep["skill_entry"][a]):
            raise RuntimeError(f"{ep['traj_id']}: segment start {a} missing skill_entry")
        if not bool(ep["skill_exit"][b - 1]):
            raise RuntimeError(f"{ep['traj_id']}: segment end {b-1} missing skill_exit")
        if b - a > 2 and (bool(ep["skill_entry"][a + 1 : b].any()) or bool(ep["skill_exit"][a : b - 1].any())):
            raise RuntimeError(f"{ep['traj_id']}: internal entry/exit flag in [{a},{b})")
        next_skill = skills[b] if b < n else "TERMINAL_HANDOFF"
        segs.append(
            {
                "traj_id": ep["traj_id"],
                "donor_id": ep["donor_id"],
                "family": ep["family"],
                "split": ep["split"],
                "seg_idx": seg_idx,
                "skill": sk,
                "skill_id": SKILL_TO_ID[sk],
                "start_step": int(a),
                "end_step": int(b),
                "length": int(b - a),
                "entry_subphase": subphases[a],
                "exit_subphase": subphases[b - 1],
                "next_skill": next_skill,
            }
        )
        seg_idx += 1
        a = b
    return segs


def episode_arrays_with_handoff(ep: dict[str, Any]) -> dict[str, np.ndarray | list[str]]:
    """Append the single terminal HANDOFF step to episode tensors (length n_motion + 1)."""
    n = ep["n_motion"]
    if ep["terminal_handoff_id"] != HANDOFF:
        raise RuntimeError(f"{ep['traj_id']}: unexpected terminal_handoff_id={ep['terminal_handoff_id']}")
    obs = np.concatenate([ep["observations"], ep["terminal_obs"][None, :]], axis=0)
    prev = np.concatenate([ep["prev_actions"], ep["terminal_prev_action"][None, :]], axis=0)
    tok = np.concatenate([ep["tokens"], np.asarray([HANDOFF], np.int64)], axis=0)
    res = np.concatenate([ep["residuals"], np.zeros((1, 7), np.float32)], axis=0)
    skill_names = list(ep["skills"]) + ["TERMINAL_HANDOFF"]
    # For Arm B, keep skill_id at FINAL_DOWN_AND_SETTLE (2) on the final HANDOFF step
    # so skill_id never acts as a 100%-leaky HANDOFF oracle flag.
    skill_ids = np.asarray([SKILL_TO_ID[s] for s in ep["skills"]] + [SKILL_TO_ID[ep["skills"][-1]]], np.int64)
    subphases = list(ep["subphases"]) + ["HANDOFF"]
    raw = np.concatenate([ep["raw_actions"], np.zeros((1, 7), np.float32)], axis=0)
    recon = np.concatenate([ep["recon_actions"], np.zeros((1, 7), np.float32)], axis=0)
    return {
        "observations": obs.astype(np.float32),
        "prev_actions": prev.astype(np.float32),
        "tokens": tok.astype(np.int64),
        "residuals": res.astype(np.float32),
        "skill_ids": skill_ids,
        "skill_names": skill_names,
        "subphases": subphases,
        "raw_actions": raw.astype(np.float32),
        "recon_actions": recon.astype(np.float32),
        "n_total": int(n + 1),
        "n_motion": int(n),
    }


def _make_window(
    ep: dict[str, Any],
    arr: dict[str, Any],
    *,
    ctx_start: int,
    sup_start: int,
    sup_end: int,
    target_skill: str,
) -> dict[str, Any]:
    assert 0 <= ctx_start <= sup_start < sup_end <= int(arr["n_total"])
    assert (sup_end - ctx_start) <= CTX
    w_len = sup_end - ctx_start
    mask = np.zeros(w_len, dtype=np.bool_)
    mask[sup_start - ctx_start : sup_end - ctx_start] = True
    return {
        "traj_id": ep["traj_id"],
        "donor_id": ep["donor_id"],
        "family": ep["family"],
        "split": ep["split"],
        "target_skill": target_skill,
        "ctx_start": int(ctx_start),
        "sup_start": int(sup_start),
        "sup_end": int(sup_end),
        "observations": arr["observations"][ctx_start:sup_end],
        "prev_actions": arr["prev_actions"][ctx_start:sup_end],
        "tokens": arr["tokens"][ctx_start:sup_end],
        "residuals": arr["residuals"][ctx_start:sup_end],
        "skill_ids": arr["skill_ids"][ctx_start:sup_end],
        "skill_names": arr["skill_names"][ctx_start:sup_end],
        "subphases": arr["subphases"][ctx_start:sup_end],
        "raw_actions": arr["raw_actions"][ctx_start:sup_end],
        "recon_actions": arr["recon_actions"][ctx_start:sup_end],
        "loss_mask": mask,
        "n_window_steps": int(w_len),
        "n_supervised_steps": int(sup_end - sup_start),
    }


def build_full_episode_windows(ep: dict[str, Any], arr: dict[str, Any]) -> list[dict[str, Any]]:
    """Build causal CTX=160 windows covering [0, n_total) exactly once (for Arms A & B)."""
    n_total = int(arr["n_total"])
    windows: list[dict[str, Any]] = []
    s1 = min(CTX, n_total)
    windows.append(
        _make_window(ep, arr, ctx_start=0, sup_start=0, sup_end=s1, target_skill="ALL")
    )
    covered = np.zeros(n_total, dtype=np.bool_)
    covered[0:s1] = True
    while s1 < n_total:
        s0 = s1
        s1 = min(s0 + STRIDE, n_total)
        ctx_start = max(0, s1 - CTX)
        windows.append(
            _make_window(ep, arr, ctx_start=ctx_start, sup_start=s0, sup_end=s1, target_skill="ALL")
        )
        covered[s0:s1] = True
    if not bool(covered.all()):
        raise RuntimeError(f"{ep['traj_id']}: incomplete coverage in full_episode_windows")
    return windows


def build_segment_windows(
    ep: dict[str, Any],
    arr: dict[str, Any],
    seg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build causal CTX=160 windows covering [seg_a, seg_b) exactly once.

    Includes up to CTX steps of preceding observable (obs, prev_action) history
    at skill entry (no history reset at skill entry), with loss_mask=False on
    pre-skill context steps and loss_mask=True strictly on [seg_a, seg_b).
    Never includes terminal HANDOFF in specialist targets.
    """
    a = int(seg["start_step"])
    b = int(seg["end_step"])
    sk = str(seg["skill"])
    windows: list[dict[str, Any]] = []
    covered = np.zeros(b - a, dtype=np.bool_)

    if (b - a) <= CTX:
        ctx_start = max(0, b - CTX)
        windows.append(_make_window(ep, arr, ctx_start=ctx_start, sup_start=a, sup_end=b, target_skill=sk))
        covered[:] = True
    else:
        # First chunk: if starting mid-episode (a > 0), preserve up to STRIDE pre-skill context steps
        first_sup = CTX if a == 0 else min(STRIDE, b - a)
        s0 = a
        s1 = a + first_sup
        ctx_start = max(0, s1 - CTX)
        windows.append(_make_window(ep, arr, ctx_start=ctx_start, sup_start=s0, sup_end=s1, target_skill=sk))
        covered[s0 - a : s1 - a] = True
        while s1 < b:
            s0 = s1
            s1 = min(s0 + STRIDE, b)
            ctx_start = max(0, s1 - CTX)
            windows.append(_make_window(ep, arr, ctx_start=ctx_start, sup_start=s0, sup_end=s1, target_skill=sk))
            covered[s0 - a : s1 - a] = True

    if not bool(covered.all()):
        raise RuntimeError(f"{ep['traj_id']} seg {sk}: incomplete coverage")
    return windows


def _qstats(vals: np.ndarray | list[float]) -> dict[str, float | int]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "min": float(np.min(a)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "max": float(np.max(a)),
    }


def _skill_b3_stats(
    episodes: list[dict[str, Any]],
    segs_by_traj: dict[str, list[dict[str, Any]]],
    skill: str,
    train_rare_tokens_global: set[int] | None = None,
) -> dict[str, Any]:
    donors = sorted({ep["donor_id"] for ep in episodes if any(s["skill"] == skill for s in segs_by_traj[ep["traj_id"]])})
    ep_ids = [ep["traj_id"] for ep in episodes if any(s["skill"] == skill for s in segs_by_traj[ep["traj_id"]])]
    segs = [s for ep in episodes for s in segs_by_traj[ep["traj_id"]] if s["skill"] == skill]
    if not segs:
        return {
            "n_donors": 0,
            "n_episodes": 0,
            "n_segments": 0,
            "n_supervised_steps": 0,
            "data_limited": True,
            "data_limited_reason": "Zero samples observed in this split",
        }

    tok_list, res_list, err_list, wlinf_list, out_list = [], [], [], [], []
    bilat_list, cm_cnt, ss_cnt = [], Counter(), Counter()
    fnL_list, fnR_list, fnT_list = [], [], []
    entry_sub_cnt, exit_sub_cnt, next_sk_cnt = Counter(), Counter(), Counter()

    ep_map = {ep["traj_id"]: ep for ep in episodes}
    for s in segs:
        ep = ep_map[s["traj_id"]]
        a, b = s["start_step"], s["end_step"]
        tok_list.append(ep["tokens"][a:b])
        res_list.append(ep["residuals"][a:b])
        err_list.append(np.abs(ep["recon_actions"][a:b] - ep["raw_actions"][a:b]))
        wlinf_list.append(ep["wlinf"][a:b])
        out_list.append(ep["outside_all_balls"][a:b])
        bilat_list.append(ep["bilateral"][a:b])
        fnL_list.append(ep["fn_L"][a:b])
        fnR_list.append(ep["fn_R"][a:b])
        fnT_list.append(ep["fn_tot"][a:b])
        for c in ep["contact_mode"][a:b]:
            cm_cnt[c] += 1
        for ss in ep["support_side"][a:b]:
            ss_cnt[ss] += 1
        entry_sub_cnt[s["entry_subphase"]] += 1
        exit_sub_cnt[s["exit_subphase"]] += 1
        next_sk_cnt[s["next_skill"]] += 1

    toks = np.concatenate(tok_list)
    res = np.concatenate(res_list, axis=0)
    err = np.concatenate(err_list, axis=0)
    wl = np.concatenate(wlinf_list)
    out = np.concatenate(out_list)
    bilat = np.concatenate(bilat_list)
    fnL = np.concatenate(fnL_list)
    fnR = np.concatenate(fnR_list)
    fnT = np.concatenate(fnT_list)

    tok_hist = Counter(int(t) for t in toks.tolist())
    n_tok = len(toks)
    probs = np.array([c / n_tok for c in tok_hist.values()], dtype=np.float64)
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    rare_local = {t for t, c in tok_hist.items() if c <= max(1, int(0.01 * n_tok))}

    data_limited = len(donors) < 3 or len(ep_ids) < 3 or n_tok < 500
    reasons = []
    if len(donors) < 3:
        reasons.append(f"only {len(donors)} donor(s)")
    if len(ep_ids) < 3:
        reasons.append(f"only {len(ep_ids)} episode(s)")
    if n_tok < 500:
        reasons.append(f"only {n_tok} supervised steps")

    out_dict: dict[str, Any] = {
        "n_donors": len(donors),
        "donors": donors,
        "n_episodes": len(ep_ids),
        "n_segments": len(segs),
        "n_supervised_steps": int(n_tok),
        "data_limited": bool(data_limited),
        "data_limited_reason": "; ".join(reasons) if reasons else None,
        "segment_length_distribution": _qstats([s["length"] for s in segs]),
        "token_distribution": {
            "n_unique_tokens": len(tok_hist),
            "entropy_nats": entropy,
            "top_10_tokens": [{"token": k, "count": v, "frac": v / n_tok} for k, v in tok_hist.most_common(10)],
            "n_rare_tokens_lt_1pct_local": len(rare_local),
            "rare_tokens_local": sorted(rare_local),
            "full_histogram": {str(k): int(v) for k, v in sorted(tok_hist.items())},
        },
        "residual_distribution": {
            d: {
                "mean": float(res[:, i].mean()),
                "std": float(res[:, i].std()),
                "abs_mean": float(np.abs(res[:, i]).mean()),
                "abs_p95": float(np.percentile(np.abs(res[:, i]), 95)),
                "max_abs": float(np.abs(res[:, i]).max()),
            }
            for i, d in enumerate(DIMS)
        },
        "outside_ball_fraction": float(out.mean()),
        "wlinf_stats": {
            "mean": float(wl.mean()),
            "p95": float(np.percentile(wl, 95)),
            "max": float(wl.max()),
        },
        "per_channel_recon_error": {
            d: {
                "mae": float(err[:, i].mean()),
                "rmse": float(np.sqrt(np.mean(err[:, i] ** 2))),
                "p95_abs": float(np.percentile(err[:, i], 95)),
                "max_abs": float(err[:, i].max()),
            }
            for i, d in enumerate(DIMS)
        },
        "contact_state_distribution": {
            "bilateral_frac": float(bilat.mean()),
            "contact_mode_counts": dict(cm_cnt),
            "support_side_counts": dict(ss_cnt),
            "fn_L_N": _qstats(fnL),
            "fn_R_N": _qstats(fnR),
            "fn_tot_N": _qstats(fnT),
        },
        "skill_entry_counts": {
            "total_entries": len(segs),
            "by_entry_subphase": dict(entry_sub_cnt),
        },
        "skill_exit_counts": {
            "total_exits": len(segs),
            "by_exit_subphase": dict(exit_sub_cnt),
            "by_next_skill": dict(next_sk_cnt),
        },
    }
    if train_rare_tokens_global is not None:
        rare_g_steps = int(sum(int(t in train_rare_tokens_global) for t in toks.tolist()))
        out_dict["rare_global_steps"] = rare_g_steps
    return out_dict


def run_part_b() -> dict[str, Any]:
    ext, episodes = load_clean_episodes()
    by_split_eps = {"train": [e for e in episodes if e["split"] == "train"], "val": [e for e in episodes if e["split"] == "val"]}

    segs_by_traj: dict[str, list[dict[str, Any]]] = {}
    arr_by_traj: dict[str, dict[str, Any]] = {}
    full_windows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    skill_windows_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {
        "train": {sk: [] for sk in SKILL_NAMES},
        "val": {sk: [] for sk in SKILL_NAMES},
    }

    for ep in episodes:
        tid = ep["traj_id"]
        sp = ep["split"]
        segs = extract_skill_segments(ep)
        segs_by_traj[tid] = segs
        arr = episode_arrays_with_handoff(ep)
        arr_by_traj[tid] = arr

        fw = build_full_episode_windows(ep, arr)
        full_windows_by_split[sp].extend(fw)

        for seg in segs:
            sw = build_segment_windows(ep, arr, seg)
            skill_windows_by_split[sp][seg["skill"]].extend(sw)

    # Global rare tokens defined strictly from train motion tokens (<1% of train motion steps)
    train_motion_tok_hist = Counter()
    for ep in by_split_eps["train"]:
        for t in ep["tokens"].tolist():
            train_motion_tok_hist[int(t)] += 1
    n_train_motion = sum(train_motion_tok_hist.values())
    train_rare_tokens_global = {t for t, c in train_motion_tok_hist.items() if c <= max(1, int(0.01 * n_train_motion))}

    # Verify exact timestep conservation across Arm A/B vs Arm C
    conservation = {}
    for sp in ("train", "val"):
        eps = by_split_eps[sp]
        expected_motion = sum(ep["n_motion"] for ep in eps)
        expected_with_handoff = expected_motion + len(eps)
        got_full = sum(int(w["loss_mask"].sum()) for w in full_windows_by_split[sp])
        got_handoff = sum(int(np.sum(w["tokens"][w["loss_mask"]] == HANDOFF)) for w in full_windows_by_split[sp])
        got_skills = {sk: sum(int(w["loss_mask"].sum()) for w in skill_windows_by_split[sp][sk]) for sk in SKILL_NAMES}
        got_skill_handoff = {
            sk: sum(int(np.sum(w["tokens"][w["loss_mask"]] == HANDOFF)) for w in skill_windows_by_split[sp][sk])
            for sk in SKILL_NAMES
        }
        assert got_full == expected_with_handoff, f"{sp}: got_full={got_full} != {expected_with_handoff}"
        assert got_handoff == len(eps), f"{sp}: got_handoff={got_handoff} != {len(eps)}"
        assert sum(got_skills.values()) == expected_motion, f"{sp}: sum(skills) != {expected_motion}"
        assert all(v == 0 for v in got_skill_handoff.values()), f"{sp}: HANDOFF leaked into specialist targets!"
        conservation[sp] = {
            "n_episodes": len(eps),
            "expected_motion_steps": expected_motion,
            "expected_total_with_handoff": expected_with_handoff,
            "arm_ab_supervised_steps": got_full,
            "arm_ab_handoff_targets": got_handoff,
            "arm_ab_windows": len(full_windows_by_split[sp]),
            "arm_c_supervised_steps_by_skill": got_skills,
            "arm_c_windows_by_skill": {sk: len(skill_windows_by_split[sp][sk]) for sk in SKILL_NAMES},
            "arm_c_handoff_targets": got_skill_handoff,
        }

    # C1 token support check: do train tokens per skill cover val tokens per skill?
    token_support_audit = {}
    for sk in SKILL_NAMES:
        tr_toks = {
            int(t)
            for ep in by_split_eps["train"]
            for s in segs_by_traj[ep["traj_id"]]
            if s["skill"] == sk
            for t in ep["tokens"][s["start_step"] : s["end_step"]].tolist()
        }
        va_toks_all = [
            int(t)
            for ep in by_split_eps["val"]
            for s in segs_by_traj[ep["traj_id"]]
            if s["skill"] == sk
            for t in ep["tokens"][s["start_step"] : s["end_step"]].tolist()
        ]
        va_tok_set = set(va_toks_all)
        unseen = sorted(va_tok_set - tr_toks)
        unseen_steps = sum(1 for t in va_toks_all if t in unseen)
        token_support_audit[sk] = {
            "train_unique_tokens": sorted(tr_toks),
            "n_train_unique": len(tr_toks),
            "val_unique_tokens": sorted(va_tok_set),
            "n_val_unique": len(va_tok_set),
            "val_tokens_unseen_in_train_skill": unseen,
            "n_val_steps_with_unseen_skill_token": unseen_steps,
            "frac_val_steps_excluded_if_restricted_to_train_skill_vocab": float(unseen_steps / max(1, len(va_toks_all))),
            "c1_decision": (
                "Keep full global 111-token motion vocab unpruned; restricting to train-observed skill tokens would exclude "
                f"{unseen_steps}/{len(va_toks_all)} held-out expert steps ({len(unseen)} unseen tokens)."
                if unseen
                else "Keep full global 111-token motion vocab unpruned per C1 (no token remapping)."
            ),
        }

    # Per-split & per-skill B3 statistics
    b3_stats = {}
    for sp in ("train", "val"):
        b3_stats[sp] = {
            sk: _skill_b3_stats(
                by_split_eps[sp],
                segs_by_traj,
                sk,
                train_rare_tokens_global=train_rare_tokens_global,
            )
            for sk in SKILL_NAMES
        }

    # Donor disjoint check
    tr_donors = sorted({ep["donor_id"] for ep in by_split_eps["train"]})
    va_donors = sorted({ep["donor_id"] for ep in by_split_eps["val"]})
    exact_overlap = sorted(set(tr_donors) & set(va_donors))
    if exact_overlap:
        raise RuntimeError(f"Donor leakage detected: {exact_overlap}")

    # Save cached window bundle for Parts C & D
    cache_path = OUT / "dataset" / "d15_windows_ctx160.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "skill_names": SKILL_NAMES,
            "skill_to_id": SKILL_TO_ID,
            "ctx": CTX,
            "stride": STRIDE,
            "rho": RHO,
            "train_rare_tokens_global": sorted(train_rare_tokens_global),
            "full_windows": full_windows_by_split,
            "skill_windows": skill_windows_by_split,
            "segments": [s for segs in segs_by_traj.values() for s in segs],
        },
        cache_path,
    )

    manifest = {
        "provenance": {
            "extraction_summary": "results/experiments/d15_skill_specialized_imitation/episodes/EXTRACTION_SUMMARY.json",
            "source_manifest": str(MANIFEST_045).replace("\\", "/"),
            "rho": RHO,
            "context_length": CTX,
            "window_stride": STRIDE,
            "m111_motion_vocab": MOTION_K,
            "handoff_token": HANDOFF,
            "skill_names": list(SKILL_NAMES),
            "skill_to_id": SKILL_TO_ID,
            "arm_b_terminal_skill_id_policy": (
                "Terminal HANDOFF step keeps skill_id=2 (FINAL_DOWN_AND_SETTLE) so skill_id never leaks HANDOFF."
            ),
            "reset_student_history_at_skill_entry": False,
            "oracle_fsm_flags_in_student_input": False,
            "sealed_p64_accessed": False,
            "test_split_accessed": False,
        },
        "donor_splits": {
            "train_donors": tr_donors,
            "val_donors": va_donors,
            "n_train_donors": len(tr_donors),
            "n_val_donors": len(va_donors),
            "exact_donor_overlap": exact_overlap,
            "known_shared_scene_suffix_caveat": {"400490": ["p33_slide_quota_400490 (train)", "p34_slide_quota_400490 (val)"]},
        },
        "step_conservation": conservation,
        "rare_tokens_global_train_lt_1pct": {
            "threshold_count": max(1, int(0.01 * n_train_motion)),
            "n_train_motion_steps": n_train_motion,
            "n_rare_tokens": len(train_rare_tokens_global),
            "rare_tokens": sorted(train_rare_tokens_global),
        },
        "c1_token_support_audit": token_support_audit,
        "per_split_per_skill_stats": b3_stats,
        "cached_windows_path": str(cache_path).replace("\\", "/"),
    }
    write_json(OUT / "DATASET_MANIFEST.json", manifest)
    print(f"[D15 Part B] Wrote {OUT / 'DATASET_MANIFEST.json'} and {cache_path}", flush=True)
    for sp in ("train", "val"):
        c = conservation[sp]
        print(
            f"  split={sp}: eps={c['n_episodes']}, armAB_windows={c['arm_ab_windows']} ({c['arm_ab_supervised_steps']} steps), "
            f"armC_windows={c['arm_c_windows_by_skill']}, armC_steps={c['arm_c_supervised_steps_by_skill']}",
            flush=True,
        )
    for sk, info in token_support_audit.items():
        print(
            f"  token_support[{sk}]: tr_uniq={info['n_train_unique']}, va_uniq={info['n_val_unique']}, "
            f"unseen_in_tr={info['val_tokens_unseen_in_train_skill']} ({info['n_val_steps_with_unseen_skill_token']} val steps)",
            flush=True,
        )
    return manifest


if __name__ == "__main__":
    run_part_b()
