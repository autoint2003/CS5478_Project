"""In-sample prediction metrics (encoded + raw floors)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action
from training.m111_dataset import collate_m111
from training.skill_aware_action_vocab import DEFAULT_WEIGHTS, weighted_linf


@torch.no_grad()
def evaluate_samples(
    model,
    book,
    samples: list[dict],
    device,
    *,
    rho: float,
    batch: int = 8,
) -> dict[str, Any]:
    model.eval()
    tok_correct = tok_total = 0
    hand_fp = hand_pred = hand_true = 0
    resid_sse = resid_n = 0.0
    wlinf_enc = []
    wlinf_raw = []
    mae_enc = []
    per_phase_w = defaultdict(list)
    per_phase_acc = defaultdict(lambda: [0, 0])
    per_ch_abs = np.zeros(7, np.float64)
    per_ch_n = 0
    dir_ok = dir_n = 0

    for start in range(0, len(samples), batch):
        chunk = samples[start : start + batch]
        obs, prev, tokens, residuals, mask, _w = collate_m111(chunk, device)
        logits, pred_res, _ = model(obs, prev)
        pred_tok = torch.argmax(logits, dim=-1)
        for i, s in enumerate(chunk):
            active = mask[i]
            idx = torch.where(active)[0]
            for j in idx.tolist():
                tt = int(tokens[i, j].item())
                pt = int(pred_tok[i, j].item())
                tok_total += 1
                tok_correct += int(tt == pt)
                if tt == HANDOFF:
                    hand_true += 1
                if pt == HANDOFF:
                    hand_pred += 1
                    if tt != HANDOFF:
                        hand_fp += 1
                phase = "?"
                # phase from sample annotation if present
                phases = s.get("d7_phase_seq")
                if phases is not None and j < len(phases):
                    phase = str(phases[j])
                per_phase_acc[phase][1] += 1
                per_phase_acc[phase][0] += int(tt == pt)

                if tt == HANDOFF:
                    continue
                pr = pred_res[i, j].float().cpu().numpy()
                tr = residuals[i, j].float().cpu().numpy()
                resid_sse += float(np.mean((pr - tr) ** 2))
                resid_n += 1.0
                # decode
                if pt == HANDOFF or pt >= MOTION_K:
                    # illegal for motion step — large error
                    a_hat = np.zeros(7, np.float32)
                else:
                    a_hat = decode_m111_action(book, pt, pr, rho=rho)
                # encoded recon from true token+residual
                a_enc = decode_m111_action(book, tt, tr, rho=rho)
                wlinf_enc.append(weighted_linf(a_hat, a_enc))
                mae_enc.append(float(np.mean(np.abs(a_hat - a_enc))))
                per_ch_abs += np.abs(a_hat - a_enc)
                per_ch_n += 1
                # raw if available on sample
                raw = s.get("d7_raw_seq")
                if raw is not None and j < len(raw):
                    a_raw = np.asarray(raw[j], np.float32)
                    wlinf_raw.append(weighted_linf(a_hat, a_raw))
                per_phase_w[phase].append(wlinf_enc[-1])
                # direction: sign agreement on vz/wx (indices 2,3) vs encoded
                for ch in (2, 3):
                    if abs(a_enc[ch]) > 1e-4:
                        dir_n += 1
                        dir_ok += int(np.sign(a_hat[ch]) == np.sign(a_enc[ch]))

    return {
        "n_steps": tok_total,
        "token_acc": tok_correct / max(1, tok_total),
        "resid_mse": resid_sse / max(1.0, resid_n),
        "mean_wlinf_vs_encoded": float(np.mean(wlinf_enc)) if wlinf_enc else None,
        "mean_wlinf_vs_raw": float(np.mean(wlinf_raw)) if wlinf_raw else None,
        "mean_mae_vs_encoded": float(np.mean(mae_enc)) if mae_enc else None,
        "handoff_fp_rate": hand_fp / max(1, hand_pred),
        "handoff_pred_frac": hand_pred / max(1, tok_total),
        "handoff_true_frac": hand_true / max(1, tok_total),
        "dir_acc_vz_wx": dir_ok / max(1, dir_n),
        "per_channel_mae_vs_encoded": (per_ch_abs / max(1, per_ch_n)).tolist(),
        "per_phase_token_acc": {k: v[0] / max(1, v[1]) for k, v in per_phase_acc.items()},
        "per_phase_wlinf_enc": {k: float(np.mean(v)) if v else None for k, v in per_phase_w.items()},
        "weights": DEFAULT_WEIGHTS.tolist(),
    }


def annotate_raw_phases(samples: list[dict], d2_out, traj_lookup: dict[str, dict] | None = None) -> None:
    """Attach per-step phase/raw for metrics if traj_id known."""
    # samples from build_samples don't carry traj — subset.py adds d7_* 
    for s in samples:
        tid = s.get("d7_traj_id")
        if not tid or traj_lookup is None or tid not in traj_lookup:
            continue
        row = traj_lookup[tid]
        z = np.load(d2_out / row["npz_relpath"], allow_pickle=True)
        a, b = int(s["d7_start"]), int(s["d7_end"])
        s["d7_phase_seq"] = [str(p) for p in z["phases_coarse"][a:b]]
        s["d7_raw_seq"] = np.asarray(z["raw_actions"][a : min(b, len(z["raw_actions"]))], np.float32)
        # pad raw to window length if HANDOFF row
        if s["d7_raw_seq"].shape[0] < (b - a):
            pad = np.zeros((b - a - s["d7_raw_seq"].shape[0], 7), np.float32)
            s["d7_raw_seq"] = np.concatenate([s["d7_raw_seq"], pad], axis=0)
