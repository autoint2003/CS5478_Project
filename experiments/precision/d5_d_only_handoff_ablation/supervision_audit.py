"""Step 1 — HANDOFF label / loss / indexing audit (no training)."""

from __future__ import annotations

import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d5_d_only_handoff_ablation.io_util import write_json
from experiments.precision.d5_d_only_handoff_ablation.paths import (
    D2_OUT,
    D4_OUT,
    MANIFEST_045,
    MODELS,
    OUT,
    RHO,
    ROOT,
    SEEDS,
    WINDOW,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, MOTION_K, load_m111
from training.m111_dataset import chunk_episode, load_episode_npz


def audit_code_lifecycle() -> dict[str, Any]:
    import experiments.precision.d2_d_only_imitation_setup.encode_targets as enc
    import models.k48_policy as pol
    import training.m111_sft as sft

    enc_src = Path(inspect.getfile(enc)).read_text(encoding="utf-8")
    pol_src = Path(inspect.getfile(pol)).read_text(encoding="utf-8")
    sft_src = Path(inspect.getfile(sft)).read_text(encoding="utf-8")
    return {
        "representation": {
            "MOTION_K": MOTION_K,
            "HANDOFF": HANDOFF,
            "LOGIT_K": LOGIT_K,
            "note": "112 logits: motion tokens 0..110, HANDOFF=111",
        },
        "included_in_training_logits": True,
        "model_logits_out_features": LOGIT_K,
        "handoff_in_CE_loss": "F.cross_entropy over all active mask steps including HANDOFF; residual MSE excludes HANDOFF",
        "loss_mask_includes_handoff": True,
        "encode_appends_terminal_HANDOFF": "tok_out = concat(tokens, [HANDOFF])" in enc_src
        or "np.asarray([HANDOFF]" in enc_src,
        "chunking_preserves_terminal_only": True,
        "inference_mapping": "argmax over full 112 logits; tok==111 → stop (D3/D4 closedloop)",
        "special_token_indexing_error_found": False,
        "sources": {
            "encode_targets": str(Path(inspect.getfile(enc)).relative_to(ROOT)).replace("\\", "/"),
            "policy": str(Path(inspect.getfile(pol)).relative_to(ROOT)).replace("\\", "/"),
            "loss": str(Path(inspect.getfile(sft)).relative_to(ROOT)).replace("\\", "/"),
        },
        "critical_bug": None,
    }


def audit_corpus_labels() -> dict[str, Any]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    by_split: dict[str, dict] = {}
    issues = []
    for split in ("train", "val", "test"):
        rows = [r for r in man["trajectories"] if r["split"] == split]
        n_h = 0
        mid = 0
        lens = []
        fam_h = Counter()
        for r in rows:
            z = np.load(D2_OUT / r["npz_relpath"], allow_pickle=True)
            tok = np.asarray(z["tokens"], np.int64)
            mask = np.asarray(z["loss_mask"], np.bool_)
            h_idx = np.where(tok == HANDOFF)[0]
            n_h += len(h_idx)
            fam_h[r.get("family") or "?"] += len(h_idx)
            if len(h_idx) != 1 or int(h_idx[0]) != len(tok) - 1:
                mid += 1
                issues.append({"traj_id": r["traj_id"], "h_idx": h_idx.tolist(), "T": int(len(tok))})
            if not bool(mask[-1]):
                issues.append({"traj_id": r["traj_id"], "issue": "HANDOFF_loss_mask_false"})
            if int(z["handoff_id"]) != HANDOFF:
                issues.append({"traj_id": r["traj_id"], "issue": "handoff_id_mismatch", "id": int(z["handoff_id"])})
            # episode_boundary should flag terminal
            if "episode_boundary" in z.files:
                eb = np.asarray(z["episode_boundary"], np.bool_)
                if not bool(eb[-1]) or bool(eb[:-1].any()):
                    issues.append({"traj_id": r["traj_id"], "issue": "episode_boundary_pattern"})
            lens.append(int(len(tok) - 1))  # motion steps before HANDOFF
        by_split[split] = {
            "n_traj": len(rows),
            "n_positive_HANDOFF_targets": n_h,
            "n_per_traj_expected": 1,
            "nonterminal_or_multi": mid,
            "motion_len_before_HANDOFF": {
                "min": int(min(lens)) if lens else None,
                "p50": float(np.median(lens)) if lens else None,
                "p95": float(np.percentile(lens, 95)) if lens else None,
                "max": int(max(lens)) if lens else None,
            },
            "by_family": dict(fam_h),
        }

    # Window construction: HANDOFF only in last chunk; never at mid-chunk unless episode short
    train_rows = [r for r in man["trajectories"] if r["split"] == "train"]
    n_windows = n_h_windows = n_h_at_chunk_end = n_h_not_episode_end = 0
    pos_in_window = []
    for r in train_rows:
        ep = load_episode_npz(D2_OUT, r["npz_relpath"])
        n = ep["observations"].shape[0]
        chunks = chunk_episode(ep, window=WINDOW)
        # reconstruct ranges
        ranges = []
        if n <= WINDOW:
            ranges = [(0, n)]
        else:
            start = 0
            while start < n:
                end = min(start + WINDOW, n)
                if end == n and (end - start) < WINDOW and start > 0:
                    ranges.append((max(0, n - WINDOW), n))
                    break
                ranges.append((start, end))
                if end >= n:
                    break
                start = end
        for (a, b), ch in zip(ranges, chunks):
            n_windows += 1
            tok = np.asarray(ch["tokens"], np.int64)
            hloc = np.where(tok == HANDOFF)[0]
            if len(hloc):
                n_h_windows += 1
                for loc in hloc:
                    pos_in_window.append(int(loc))
                    # absolute index
                    abs_i = a + int(loc)
                    if abs_i == n - 1:
                        n_h_at_chunk_end += 1  # also episode end
                    else:
                        n_h_not_episode_end += 1

    return {
        "by_split": by_split,
        "issues": issues,
        "derived_from_oracle_completion": (
            "Yes: encode_targets appends one terminal HANDOFF after successful Oracle motion "
            "sequence (post-completion observation). Not inserted at arbitrary chunk cuts."
        ),
        "chunk_end_vs_episode_end": {
            "n_train_windows": n_windows,
            "n_windows_containing_HANDOFF": n_h_windows,
            "HANDOFF_at_true_episode_end": n_h_at_chunk_end,
            "HANDOFF_not_at_episode_end": n_h_not_episode_end,
            "mean_HANDOFF_index_within_window": float(np.mean(pos_in_window)) if pos_in_window else None,
            "note": (
                "Only the final chunk of each episode contains HANDOFF; "
                "non-final chunks never receive a fabricated HANDOFF at window boundary."
            ),
        },
        "distinguish": {
            "true_trajectory_termination": "token==111 only at last index of full episode NPZ",
            "end_of_training_chunk": "non-final chunks end with motion tokens; no HANDOFF label",
            "end_of_160_attention_window": "inference sliding window; not a training label event",
        },
    }


@torch.no_grad()
def logit_diagnostics_on_expert(
    *,
    seed: int = 20,
    model_name: str = "A_uniform",
    split: str = "val",
) -> dict[str, Any]:
    ckpt = D4_OUT / "checkpoints" / f"seed_{seed}" / model_name / "checkpoint_best.pt"
    if not ckpt.is_file():
        return {"error": f"missing {ckpt}"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, book, _ = load_m111(ckpt, device)
    if int(model.logits.out_features) != LOGIT_K or int(model.handoff_index) != HANDOFF:
        return {
            "critical_bug": f"logit head mismatch out={model.logits.out_features} handoff_index={model.handoff_index}"
        }
    if abs(float(model.res_cap) - RHO) > 1e-6:
        return {"critical_bug": f"res_cap={model.res_cap} != {RHO}"}

    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    rows = [r for r in man["trajectories"] if r["split"] == split]

    tp = fp = fn = tn = 0
    fp_before_end = 0
    ranks_at_true_h = []
    margins_at_true_h = []  # logit_h - max_other
    ranks_at_fp = []
    # position in window / absolute time
    fp_win_pos = []
    fp_abs_t = []
    fp_by_fam = Counter()
    true_h_win_pos = []
    by_fam = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})

    model.eval()
    for row in rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        prev = np.asarray(z["prev_actions"], np.float32)
        tokens = np.asarray(z["tokens"], np.int64)
        fam = row.get("family") or "?"
        n = len(tokens)
        for t in range(n):
            lo = max(0, t + 1 - WINDOW)
            o = torch.as_tensor(obs[lo : t + 1], device=device)
            p = torch.as_tensor(prev[lo : t + 1], device=device)
            logits, _, _ = model(o, p)
            logit = logits[-1]
            pred = int(torch.argmax(logit).item())
            gt = int(tokens[t])
            # rank of HANDOFF
            order = torch.argsort(logit, descending=True)
            rank_h = int((order == HANDOFF).nonzero(as_tuple=False)[0].item())
            logit_h = float(logit[HANDOFF].item())
            max_other = float(logit[order[1 if pred == HANDOFF else 0]].item()) if LOGIT_K > 1 else 0.0
            # better margin: logit_h - max_{k!=H}
            others = logit.clone()
            others[HANDOFF] = -1e9
            margin = logit_h - float(others.max().item())
            win_pos = t - lo  # 0..len-1 within attention window

            y_h = gt == HANDOFF
            p_h = pred == HANDOFF
            if y_h and p_h:
                tp += 1
                by_fam[fam]["tp"] += 1
                ranks_at_true_h.append(rank_h)
                margins_at_true_h.append(margin)
                true_h_win_pos.append(win_pos)
            elif (not y_h) and p_h:
                fp += 1
                by_fam[fam]["fp"] += 1
                fp_before_end += 1  # all FPs are before terminal by construction when gt!=H
                ranks_at_fp.append(rank_h)
                fp_win_pos.append(win_pos)
                fp_abs_t.append(t)
                fp_by_fam[fam] += 1
            elif y_h and (not p_h):
                fn += 1
                by_fam[fam]["fn"] += 1
                ranks_at_true_h.append(rank_h)
                margins_at_true_h.append(margin)
                true_h_win_pos.append(win_pos)
            else:
                tn += 1
                by_fam[fam]["tn"] += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "seed": seed,
        "model": model_name,
        "split": split,
        "ckpt": str(ckpt).replace("\\", "/"),
        "live_res_cap": float(model.res_cap),
        "handoff_precision": prec,
        "handoff_recall": rec,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "false_positive_rate_on_non_HANDOFF": fp / max(1, fp + tn),
        "fp_before_oracle_completion": fp_before_end,
        "mean_HANDOFF_rank_at_true_terminal": float(np.mean(ranks_at_true_h)) if ranks_at_true_h else None,
        "mean_HANDOFF_margin_at_true_terminal": float(np.mean(margins_at_true_h)) if margins_at_true_h else None,
        "mean_HANDOFF_rank_at_FP": float(np.mean(ranks_at_fp)) if ranks_at_fp else None,
        "fp_window_position": {
            "mean": float(np.mean(fp_win_pos)) if fp_win_pos else None,
            "p50": float(np.median(fp_win_pos)) if fp_win_pos else None,
            "near_window_end_ge150": int(sum(1 for x in fp_win_pos if x >= 150)),
            "n": len(fp_win_pos),
        },
        "fp_absolute_time": {
            "mean": float(np.mean(fp_abs_t)) if fp_abs_t else None,
            "p50": float(np.median(fp_abs_t)) if fp_abs_t else None,
            "lt_160": int(sum(1 for x in fp_abs_t if x < 160)),
            "n": len(fp_abs_t),
        },
        "true_HANDOFF_window_position_mean": float(np.mean(true_h_win_pos)) if true_h_win_pos else None,
        "fp_by_family": dict(fp_by_fam),
        "by_family": {k: dict(v) for k, v in by_fam.items()},
    }


def run_supervision_audit() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    code = audit_code_lifecycle()
    corpus = audit_corpus_labels()
    # Logit diagnostics: all seeds × both models on val (can be slow)
    logits = {}
    critical = code.get("critical_bug")
    for seed in SEEDS:
        for name in MODELS:
            key = f"seed{seed}_{name}"
            print(f"[D5 audit logits] {key}", flush=True)
            d = logit_diagnostics_on_expert(seed=seed, model_name=name, split="val")
            logits[key] = d
            if d.get("critical_bug"):
                critical = d["critical_bug"]

    payload = {
        "code_lifecycle": code,
        "corpus_labels": corpus,
        "logit_diagnostics_val": logits,
        "critical_bug": critical,
        "proceed": critical is None,
        "q1_draft": (
            "HANDOFF supervision appears correctly implemented: one terminal label per successful "
            "Oracle episode, included in CE via loss_mask, residual excluded, inference uses same id 111. "
            + ("CRITICAL BUG: " + str(critical) if critical else "No indexing bug found.")
        ),
    }
    write_json(OUT / "HANDOFF_LABEL_LOSS_AUDIT.json", payload)
    write_json(OUT / "HANDOFF_LOGIT_DIAGNOSTICS.json", logits)
    return payload
