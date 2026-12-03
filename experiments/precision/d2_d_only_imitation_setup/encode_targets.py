"""Re-encode RAW Oracle actions with frozen prototypes at a chosen residual radius."""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec, dim_names
from models.m111_checkpoint import HANDOFF
from training.skill_aware_action_vocab import hybrid_decode


DIMS = dim_names()


def encode_episode_arrays(
    *,
    observations: np.ndarray,
    prev_actions: np.ndarray,
    raw_actions: np.ndarray,
    phases_coarse: np.ndarray | None,
    codec: M111Codec,
    terminal_obs: np.ndarray | None = None,
    terminal_prev_action: np.ndarray | None = None,
) -> dict[str, Any]:
    """Encode motion steps from raw actions; append terminal HANDOFF target.

    Policy inputs remain observations + prev_actions only. FSM phases are
    stored as diagnostic side channels and must not be fed to the Transformer.
    """
    raw = np.asarray(raw_actions, np.float32).reshape(-1, 7)
    obs = np.asarray(observations, np.float32)
    prev = np.asarray(prev_actions, np.float32)
    T = raw.shape[0]
    tokens = np.zeros(T, np.int64)
    residuals = np.zeros((T, 7), np.float32)
    recon = np.zeros((T, 7), np.float32)
    err = np.zeros((T, 7), np.float32)
    wlinf = np.zeros(T, np.float64)
    outside = np.zeros(T, np.bool_)
    sat = []

    for i in range(T):
        info = codec.encode_decode(raw[i])
        tokens[i] = int(info["token"])
        residuals[i] = info["residual"]
        recon[i] = info["recon"]
        err[i] = info["err"]
        wlinf[i] = float(info["wlinf"])
        outside[i] = bool(info["outside_all_balls"])
        sat.append(list(info["saturated_dims"]))
        decoded = hybrid_decode(codec.book[tokens[i]], residuals[i], codec.rho)
        if float(np.max(np.abs(decoded - recon[i]))) > 1e-5:
            raise RuntimeError(f"decode(encode) mismatch at t={i}")

    if terminal_obs is not None:
        hand_obs = np.asarray(terminal_obs, np.float32).reshape(obs.shape[1])
    else:
        hand_obs = obs[-1].copy()
    if terminal_prev_action is not None:
        hand_prev = np.asarray(terminal_prev_action, np.float32).reshape(7)
    else:
        hand_prev = raw[-1].copy()
    obs_out = np.concatenate([obs, hand_obs[None, :]], axis=0)
    prev_out = np.concatenate([prev, hand_prev[None, :]], axis=0)
    tok_out = np.concatenate([tokens, np.asarray([HANDOFF], np.int64)], axis=0)
    res_out = np.concatenate([residuals, np.zeros((1, 7), np.float32)], axis=0)
    loss_mask = np.ones(T + 1, dtype=np.bool_)
    episode_boundary = np.zeros(T + 1, dtype=np.bool_)
    episode_boundary[-1] = True

    if phases_coarse is not None:
        ph = list(phases_coarse) + ["HANDOFF"]
    else:
        ph = None

    return {
        "observations": obs_out.astype(np.float32),
        "prev_actions": prev_out.astype(np.float32),
        "tokens": tok_out,
        "residuals": res_out.astype(np.float32),
        "loss_mask": loss_mask,
        "episode_boundary": episode_boundary,
        "raw_actions": raw.astype(np.float32),
        "recon_actions": recon.astype(np.float32),
        "recon_err": err.astype(np.float32),
        "wlinf": wlinf,
        "outside_all_balls": outside,
        "saturated_dims": sat,
        "phases_coarse": ph,
        "handoff_id": np.int64(HANDOFF),
        "rho": float(codec.rho_label),
        "n_motion": int(T),
        "n_steps_with_handoff": int(T + 1),
        "handoff_obs_note": (
            "post_terminal_obs"
            if terminal_obs is not None
            else "fallback_duplicate_last_pre_action_obs"
        ),
    }


def encoding_stats(encoded_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not encoded_rows:
        return {"n_traj": 0}
    all_err = []
    all_w = []
    all_out = []
    by_phase: dict[str, list] = {}
    tok_hist: dict[int, int] = {}
    for row in encoded_rows:
        err = np.asarray(row["recon_err"], np.float32)
        w = np.asarray(row["wlinf"], np.float64)
        out = np.asarray(row["outside_all_balls"], np.bool_)
        all_err.append(np.abs(err))
        all_w.append(w)
        all_out.append(out)
        for t in np.asarray(row["tokens"][:-1], np.int64):  # exclude HANDOFF
            tok_hist[int(t)] = tok_hist.get(int(t), 0) + 1
        phases = row.get("phases_coarse")
        if phases is not None:
            for i, ph in enumerate(phases[:-1]):
                by_phase.setdefault(str(ph), []).append((np.abs(err[i]), float(w[i]), bool(out[i])))
    E = np.concatenate(all_err, axis=0)
    W = np.concatenate(all_w, axis=0)
    O = np.concatenate(all_out, axis=0)
    phase_tbl = []
    for ph, items in sorted(by_phase.items(), key=lambda kv: -len(kv[1])):
        aes = np.stack([x[0] for x in items], axis=0)
        phase_tbl.append(
            {
                "phase": ph,
                "n": len(items),
                "mean_wlinf": float(np.mean([x[1] for x in items])),
                "max_wlinf": float(np.max([x[1] for x in items])),
                "frac_outside": float(np.mean([x[2] for x in items])),
                "mae": {d: float(aes[:, i].mean()) for i, d in enumerate(DIMS)},
            }
        )
    return {
        "n_traj": len(encoded_rows),
        "n_motion_steps": int(E.shape[0]),
        "mae": {d: float(E[:, i].mean()) for i, d in enumerate(DIMS)},
        "max_abs": {d: float(E[:, i].max()) for i, d in enumerate(DIMS)},
        "mean_wlinf": float(W.mean()),
        "max_wlinf": float(W.max()),
        "frac_outside_all_balls": float(O.mean()),
        "residual_abs_mean": float(np.mean(np.abs(np.concatenate([r["residuals"][:-1] for r in encoded_rows], axis=0)))),
        "residual_abs_p95": float(
            np.percentile(
                np.abs(np.concatenate([r["residuals"][:-1] for r in encoded_rows], axis=0)),
                95,
            )
        ),
        "n_unique_tokens": len(tok_hist),
        "token_hist_top20": dict(sorted(tok_hist.items(), key=lambda kv: -kv[1])[:20]),
        "per_phase": phase_tbl,
    }
