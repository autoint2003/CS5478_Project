"""Expert-state open-loop imitation metrics (token + decoded continuous action)."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d3_d_only_m111_sft.io_util import write_json
from experiments.precision.d3_d_only_m111_sft.paths import D2_OUT, OUT, WINDOW
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action, load_m111
from training.skill_aware_action_vocab import ACT_DIMS, DEFAULT_WEIGHTS, weighted_linf


def _predict_episode(model, book, rho, obs, prev, device):
    """Teacher-forced rolling windows; predict every step."""
    n = obs.shape[0]
    tok_pred = np.zeros(n, np.int64)
    resid_pred = np.zeros((n, 7), np.float32)
    act_pred = np.zeros((n, 7), np.float32)
    model.eval()
    with torch.no_grad():
        for t in range(n):
            lo = max(0, t + 1 - WINDOW)
            o = torch.as_tensor(obs[lo : t + 1], device=device)
            p = torch.as_tensor(prev[lo : t + 1], device=device)
            logits, resid, _act = model(o, p)
            tok = int(torch.argmax(logits[-1]).item())
            tok_pred[t] = tok
            r = resid[-1].float().cpu().numpy().astype(np.float32)
            resid_pred[t] = r
            if tok == HANDOFF:
                act_pred[t] = 0.0
            else:
                act_pred[t] = decode_m111_action(book, tok, r, rho=rho)
    return tok_pred, resid_pred, act_pred


def evaluate_openloop(
    *,
    ckpt: Path,
    rho: float,
    split: str,
    label: str,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, book, saved = load_m111(ckpt, device)
    live_cap = float(model.res_cap)
    if abs(live_cap - float(rho)) > 1e-6:
        raise RuntimeError(f"{label}: ckpt live res_cap={live_cap} != rho={rho}")
    ckpt_rho = saved.get("residual_rho", saved.get("res_cap", rho))
    rows = traj_rows(rho, split)

    token_correct = token_total = 0
    motion_correct = motion_total = 0
    abs_err_raw = []
    abs_err_enc = []
    wlinf_raw = []
    wlinf_enc = []
    by_phase: dict[str, list] = defaultdict(list)
    near_trans_err = []
    far_trans_err = []
    pred_tok_hist: Counter = Counter()
    true_tok_hist: Counter = Counter()
    family_stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "tok_ok": 0, "mae_raw": []})

    for row in rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        prev = np.asarray(z["prev_actions"], np.float32)
        tokens = np.asarray(z["tokens"], np.int64)
        residuals = np.asarray(z["residuals"], np.float32)
        recon = np.asarray(z["recon_actions"], np.float32)
        raw = np.asarray(z["raw_actions"], np.float32)
        phases = list(z["phases_coarse"]) if "phases_coarse" in z.files else ["?"] * len(tokens)

        tok_p, res_p, act_p = _predict_episode(model, book, rho, obs, prev, device)
        # Encoded expert continuous action (motion steps)
        Tm = raw.shape[0]
        # tokens/obs include HANDOFF row at end
        for t in range(len(tokens)):
            token_total += 1
            pred_tok_hist[int(tok_p[t])] += 1
            true_tok_hist[int(tokens[t])] += 1
            if tok_p[t] == tokens[t]:
                token_correct += 1
            if tokens[t] != HANDOFF:
                motion_total += 1
                if tok_p[t] == tokens[t]:
                    motion_correct += 1

        # Continuous errors on motion steps only
        fam = row.get("family") or "OTHER"
        for t in range(Tm):
            e_raw = act_p[t] - raw[t]
            e_enc = act_p[t] - recon[t]
            abs_err_raw.append(np.abs(e_raw))
            abs_err_enc.append(np.abs(e_enc))
            wr = weighted_linf(act_p[t], raw[t], DEFAULT_WEIGHTS)
            we = weighted_linf(act_p[t], recon[t], DEFAULT_WEIGHTS)
            wlinf_raw.append(wr)
            wlinf_enc.append(we)
            ph = str(phases[t]) if t < len(phases) else "?"
            by_phase[ph].append((wr, we, np.abs(e_raw)))
            family_stats[fam]["n"] += 1
            family_stats[fam]["mae_raw"].append(float(np.mean(np.abs(e_raw))))
            if tok_p[t] == tokens[t]:
                family_stats[fam]["tok_ok"] += 1

        # Transition neighborhood on coarse phases
        trans = set()
        prev_ph = None
        for t in range(Tm):
            ph = str(phases[t]) if t < len(phases) else "?"
            if prev_ph is not None and ph != prev_ph:
                for u in range(max(0, t - 5), min(Tm, t + 6)):
                    trans.add(u)
            prev_ph = ph
        for t in range(Tm):
            wr = weighted_linf(act_p[t], raw[t], DEFAULT_WEIGHTS)
            if t in trans:
                near_trans_err.append(wr)
            else:
                far_trans_err.append(wr)

    E_raw = np.stack(abs_err_raw, axis=0) if abs_err_raw else np.zeros((0, 7))
    E_enc = np.stack(abs_err_enc, axis=0) if abs_err_enc else np.zeros((0, 7))
    phase_tbl = []
    for ph, items in sorted(by_phase.items(), key=lambda kv: -len(kv[1])):
        aes = np.stack([x[2] for x in items], axis=0)
        phase_tbl.append(
            {
                "phase": ph,
                "n": len(items),
                "mean_wlinf_vs_raw": float(np.mean([x[0] for x in items])),
                "mean_wlinf_vs_encoded": float(np.mean([x[1] for x in items])),
                "mae_vs_raw": {d: float(aes[:, i].mean()) for i, d in enumerate(ACT_DIMS)},
            }
        )

    # Representation-only error on this split (encoded vs raw), independent of network
    rep_w = []
    for row in rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        raw = np.asarray(z["raw_actions"], np.float32)
        recon = np.asarray(z["recon_actions"], np.float32)
        for t in range(len(raw)):
            rep_w.append(weighted_linf(recon[t], raw[t], DEFAULT_WEIGHTS))

    out = {
        "label": label,
        "rho": float(rho),
        "split": split,
        "ckpt": str(ckpt).replace("\\", "/"),
        "live_res_cap": live_cap,
        "n_traj": len(rows),
        "token_acc": token_correct / max(1, token_total),
        "motion_token_acc": motion_correct / max(1, motion_total),
        "n_token_steps": token_total,
        "n_motion_steps": motion_total,
        "mae_vs_raw": {d: float(E_raw[:, i].mean()) for i, d in enumerate(ACT_DIMS)} if len(E_raw) else {},
        "mae_vs_encoded": {d: float(E_enc[:, i].mean()) for i, d in enumerate(ACT_DIMS)} if len(E_enc) else {},
        "mean_wlinf_vs_raw": float(np.mean(wlinf_raw)) if wlinf_raw else None,
        "mean_wlinf_vs_encoded": float(np.mean(wlinf_enc)) if wlinf_enc else None,
        "representation_only_mean_wlinf": float(np.mean(rep_w)) if rep_w else None,
        # Extra error beyond representation-only (pred→encoded minus encoded→raw).
        "neural_extra_wlinf_vs_encoded": (
            float(np.mean(wlinf_enc) - np.mean(rep_w))
            if wlinf_enc and rep_w
            else None
        ),
        "near_transition_mean_wlinf_vs_raw": float(np.mean(near_trans_err)) if near_trans_err else None,
        "far_transition_mean_wlinf_vs_raw": float(np.mean(far_trans_err)) if far_trans_err else None,
        "pred_token_hist_top20": dict(pred_tok_hist.most_common(20)),
        "true_token_hist_top20": dict(true_tok_hist.most_common(20)),
        "n_unique_pred_tokens": len(pred_tok_hist),
        "n_unique_true_tokens": len(true_tok_hist),
        "per_phase": phase_tbl,
        "per_family": {
            fam: {
                "n_motion": st["n"],
                "token_acc": st["tok_ok"] / max(1, st["n"]),
                "mae_vs_raw_mean": float(np.mean(st["mae_raw"])) if st["mae_raw"] else None,
            }
            for fam, st in family_stats.items()
        },
    }
    return out


def run_openloop_for_seed(seed: int, split: str = "val") -> dict[str, Any]:
    seed_dir = OUT / "checkpoints" / f"seed_{seed}"
    a = evaluate_openloop(
        ckpt=seed_dir / "A_rho0.35" / "checkpoint_best.pt",
        rho=0.35,
        split=split,
        label=f"A_seed{seed}",
    )
    b = evaluate_openloop(
        ckpt=seed_dir / "B_rho0.45" / "checkpoint_best.pt",
        rho=0.45,
        split=split,
        label=f"B_seed{seed}",
    )
    payload = {"seed": seed, "split": split, "A": a, "B": b}
    write_json(OUT / "openloop" / f"seed_{seed}_{split}.json", payload)
    return payload
