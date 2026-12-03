"""Part 1 — Expert-state restart diagnostics (HANDOFF-suppressed motion horizons)."""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.residuals import measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.step_legal import step_legal
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d6_d_only_midphase_motion.io_util import write_csv, write_json
from experiments.precision.d6_d_only_midphase_motion.paths import (
    D2_OUT,
    D4_OUT,
    DT,
    HORIZONS,
    MANIFEST_045,
    OUT,
    RESTART_PHASES,
    RHO,
    WINDOW,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action, load_m111


def _geom(sim) -> dict[str, Any]:
    try:
        err = measure_errors(sim)
        return {
            "dtheta_deg": float(err.get("dtheta_deg")),
            "e_pos_mm": float(err.get("e_pos_mm")),
            "bilateral": bool(err.get("bilateral")),
        }
    except Exception as exc:
        return {"error": str(exc)}


def select_restart_states(split: str = "val", max_per_phase: int = 6) -> list[dict]:
    """Stratified entry/mid/late indices within RESTART_PHASES on split trajs."""
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    rows = [r for r in man["trajectories"] if r["split"] == split]
    selected: list[dict] = []
    per_phase = defaultdict(int)

    for row in rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        phases = [str(p) for p in z["phases_coarse"]]
        Tm = int(np.asarray(z["raw_actions"]).shape[0])  # motion steps
        # Build spans on motion indices only (exclude terminal HANDOFF row if present)
        motion_phases = phases[:Tm]
        spans = []
        prev = None
        s = 0
        for i, p in enumerate(motion_phases):
            if p != prev:
                if prev is not None:
                    spans.append((prev, s, i - 1))
                prev = p
                s = i
        if prev is not None:
            spans.append((prev, s, len(motion_phases) - 1))

        for ph, a, b in spans:
            if ph not in RESTART_PHASES:
                continue
            if per_phase[ph] >= max_per_phase:
                continue
            length = b - a + 1
            # entry / mid / late
            idxs = [a]
            if length >= 3:
                idxs.append(a + length // 2)
            if length >= 2:
                idxs.append(b)
            # unique
            for pos_tag, t in zip(
                ("entry", "mid", "late")[: len(dict.fromkeys(idxs))],
                list(dict.fromkeys(idxs)),
            ):
                # map tag by relative location
                if t == a:
                    tag = "entry"
                elif t == b:
                    tag = "late"
                else:
                    tag = "mid"
                if per_phase[ph] >= max_per_phase:
                    break
                selected.append(
                    {
                        "traj_id": row["traj_id"],
                        "family": row.get("family"),
                        "npz_relpath": row["npz_relpath"],
                        "phase": ph,
                        "t": int(t),
                        "phase_pos": tag,
                        "phase_span": [int(a), int(b)],
                    }
                )
                per_phase[ph] += 1
    write_json(OUT / "RESTART_STATE_PANEL.json", {"n": len(selected), "by_phase": dict(per_phase), "states": selected})
    return selected


def replay_to_t(env, blob, actions: np.ndarray, t: int) -> None:
    """Replay actions[0:t] from IC to reach physical state at step t (before action t)."""
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    hist = ObservableObsState(DT)
    env._hist = hist
    env._prev = np.zeros(7, np.float32)
    for i in range(int(t)):
        # warm history sensors
        observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist)
        a = np.asarray(actions[i], np.float32)
        step_legal(env.sim, a)
        env._prev = a.copy()
    # leave env at state after actions[0:t), ready to act at t
    env._d6_defaults = defaults


def build_history_from_npz(z, t: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Oracle history ending at observation index t (pre-action), length <= WINDOW."""
    obs = np.asarray(z["observations"], np.float32)
    prev = np.asarray(z["prev_actions"], np.float32)
    lo = max(0, t + 1 - WINDOW)
    obs_seq = [obs[i].copy() for i in range(lo, t + 1)]
    prev_seq = [prev[i].copy() for i in range(lo, t + 1)]
    return obs_seq, prev_seq


def policy_step_suppressed(model, book, obs_seq, prev_seq, device):
    obs_in = obs_seq[-WINDOW:]
    prev_in = prev_seq[-WINDOW:]
    with torch.no_grad():
        logits, resid, _ = model(
            torch.as_tensor(np.stack(obs_in), device=device),
            torch.as_tensor(np.stack(prev_in), device=device),
        )
    logit = logits[-1].clone()
    shadow_h = float(logit[HANDOFF].item())
    logit[HANDOFF] = float("-inf")
    tok = int(torch.argmax(logit).item())
    if tok < 0 or tok >= MOTION_K:
        raise RuntimeError(f"illegal token {tok}")
    r = resid[-1].float().cpu().numpy().astype(np.float32)
    a = decode_m111_action(book, tok, r, rho=RHO)
    return tok, a, shadow_h


def continue_policy(
    env,
    *,
    model,
    book,
    device,
    obs_seq,
    prev_seq,
    horizon: int,
    expert_actions: np.ndarray | None = None,
    t0: int = 0,
) -> dict[str, Any]:
    """HANDOFF-suppressed continuation for `horizon` steps from current env state."""
    hist = env._hist
    g0 = _geom(env.sim)
    tokens = []
    shadow_h = []
    contact_loss = 0
    prev_bilat = bool(g0.get("bilateral", True))
    action_err = []

    for k in range(int(horizon)):
        # refresh obs at current state for live rollout (append live obs)
        obs = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
            np.float32,
        )
        # For first step, history already ends with expert obs at t; replace last with live if needed
        if k == 0 and obs_seq:
            obs_seq = list(obs_seq)
            obs_seq[-1] = obs
        else:
            obs_seq.append(obs)
            prev_seq.append(env._prev.copy())

        tok, action, sh = policy_step_suppressed(model, book, obs_seq, prev_seq, device)
        tokens.append(tok)
        shadow_h.append(sh)
        if expert_actions is not None and (t0 + k) < len(expert_actions):
            action_err.append(float(np.mean(np.abs(action - expert_actions[t0 + k]))))

        step_legal(env.sim, action)
        env._prev = np.asarray(action, np.float32).copy()
        g = _geom(env.sim)
        bil = bool(g.get("bilateral", True))
        if prev_bilat and not bil:
            contact_loss += 1
        prev_bilat = bil

    g1 = _geom(env.sim)
    th0, th1 = g0.get("dtheta_deg"), g1.get("dtheta_deg")
    ep0, ep1 = g0.get("e_pos_mm"), g1.get("e_pos_mm")
    return {
        "horizon": horizon,
        "geom0": g0,
        "geom1": g1,
        "theta_delta": None if th0 is None or th1 is None else float(th1) - float(th0),
        "epos_delta": None if ep0 is None or ep1 is None else float(ep1) - float(ep0),
        "theta_improved": th0 is not None and th1 is not None and float(th1) < float(th0) - 0.25,
        "epos_improved": ep0 is not None and ep1 is not None and float(ep1) < float(ep0) - 0.25,
        "contact_loss_events": contact_loss,
        "bilateral_final": g1.get("bilateral"),
        "mean_abs_action_err_vs_expert": float(np.mean(action_err)) if action_err else None,
        "shadow_HANDOFF_logit_mean": float(np.mean(shadow_h)) if shadow_h else None,
        "n_steps": len(tokens),
        # NOT autonomous success — HANDOFF suppressed
        "autonomous_SUCCESS_NEW": 0,
    }


def continue_expert(
    env,
    *,
    actions: np.ndarray,
    t0: int,
    horizon: int,
) -> dict[str, Any]:
    g0 = _geom(env.sim)
    hist = env._hist
    contact_loss = 0
    prev_bilat = bool(g0.get("bilateral", True))
    for k in range(int(horizon)):
        observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist)
        idx = t0 + k
        if idx >= len(actions):
            break
        a = np.asarray(actions[idx], np.float32)
        step_legal(env.sim, a)
        env._prev = a.copy()
        g = _geom(env.sim)
        bil = bool(g.get("bilateral", True))
        if prev_bilat and not bil:
            contact_loss += 1
        prev_bilat = bil
    g1 = _geom(env.sim)
    th0, th1 = g0.get("dtheta_deg"), g1.get("dtheta_deg")
    ep0, ep1 = g0.get("e_pos_mm"), g1.get("e_pos_mm")
    return {
        "horizon": horizon,
        "geom0": g0,
        "geom1": g1,
        "theta_delta": None if th0 is None or th1 is None else float(th1) - float(th0),
        "epos_delta": None if ep0 is None or ep1 is None else float(ep1) - float(ep0),
        "theta_improved": th0 is not None and th1 is not None and float(th1) < float(th0) - 0.25,
        "epos_improved": ep0 is not None and ep1 is not None and float(ep1) < float(ep0) - 0.25,
        "contact_loss_events": contact_loss,
        "bilateral_final": g1.get("bilateral"),
        "arm": "encoded_oracle",
    }


def run_restart_for_ckpt(
    *,
    seed: int = 20,
    model_name: str = "A_uniform",
    split: str = "val",
    states: list[dict] | None = None,
) -> list[dict]:
    path_map = load_ic_path_map()
    states = states or select_restart_states(split=split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = D4_OUT / "checkpoints" / f"seed_{seed}" / model_name / "checkpoint_best.pt"
    model, book, _ = load_m111(ckpt, device)
    if abs(float(model.res_cap) - RHO) > 1e-6:
        raise RuntimeError(f"res_cap={model.res_cap}")
    env = make_env()
    out = []
    print(f"[D6 restart] seed={seed} model={model_name} n_states={len(states)}", flush=True)

    for i, st in enumerate(states):
        blob = pickle.loads(Path(path_map[st["traj_id"]]).read_bytes())
        z = np.load(D2_OUT / st["npz_relpath"], allow_pickle=True)
        recon = np.asarray(z["recon_actions"], np.float32)
        t = int(st["t"])
        print(f"  [{i+1}/{len(states)}] {st['phase']}@{t} {st['traj_id'][:40]}", flush=True)

        for H in HORIZONS:
            # Transformer continuation
            replay_to_t(env, blob, recon, t)
            obs_seq, prev_seq = build_history_from_npz(z, t)
            # sync hist length roughly: rebuild ObservableObsState already warmed by replay
            tf_res = continue_policy(
                env,
                model=model,
                book=book,
                device=device,
                obs_seq=obs_seq,
                prev_seq=prev_seq,
                horizon=H,
                expert_actions=recon,
                t0=t,
            )
            restore_default_dynamics(env.sim, env._d6_defaults)

            # Encoded Oracle continuation from same physical restart
            replay_to_t(env, blob, recon, t)
            ora_res = continue_expert(env, actions=recon, t0=t, horizon=H)
            restore_default_dynamics(env.sim, env._d6_defaults)

            row = {
                **st,
                "seed": seed,
                "model": model_name,
                "horizon": H,
                "transformer": tf_res,
                "encoded_oracle": ora_res,
                "tf_better_theta_than_ora": (
                    tf_res.get("theta_delta") is not None
                    and ora_res.get("theta_delta") is not None
                    and float(tf_res["theta_delta"]) < float(ora_res["theta_delta"])
                ),
                "useful_local_control": bool(
                    tf_res.get("theta_improved") or tf_res.get("epos_improved")
                )
                and (tf_res.get("contact_loss_events") or 0) == 0,
            }
            out.append(row)

    write_json(OUT / "restart" / f"seed{seed}_{model_name}_{split}.json", out)
    write_csv(OUT / "restart" / f"seed{seed}_{model_name}_{split}.csv", out)
    return out


def summarize_restarts(rows: list[dict]) -> dict[str, Any]:
    by_phase = defaultdict(list)
    for r in rows:
        by_phase[r["phase"]].append(r)
    # Focus on horizon=160 for primary local-control claim
    def _stats(rs):
        rs160 = [r for r in rs if r["horizon"] == 160]
        if not rs160:
            rs160 = rs
        return {
            "n": len(rs160),
            "frac_useful_local": float(np.mean([r["useful_local_control"] for r in rs160])),
            "frac_theta_improved": float(np.mean([r["transformer"]["theta_improved"] for r in rs160])),
            "frac_epos_improved": float(np.mean([r["transformer"]["epos_improved"] for r in rs160])),
            "mean_theta_delta_tf": float(
                np.nanmean([r["transformer"]["theta_delta"] for r in rs160 if r["transformer"]["theta_delta"] is not None])
            ),
            "mean_theta_delta_ora": float(
                np.nanmean([r["encoded_oracle"]["theta_delta"] for r in rs160 if r["encoded_oracle"]["theta_delta"] is not None])
            ),
            "mean_action_err": float(
                np.nanmean(
                    [
                        r["transformer"]["mean_abs_action_err_vs_expert"]
                        for r in rs160
                        if r["transformer"]["mean_abs_action_err_vs_expert"] is not None
                    ]
                )
            ),
            "frac_contact_loss": float(
                np.mean([1.0 if (r["transformer"]["contact_loss_events"] or 0) > 0 else 0.0 for r in rs160])
            ),
        }

    payload = {
        "overall": _stats(rows),
        "by_phase": {ph: _stats(rs) for ph, rs in by_phase.items()},
        "by_horizon": {
            str(H): _stats([r for r in rows if r["horizon"] == H]) for H in HORIZONS
        },
    }
    write_json(OUT / "RESTART_SUMMARY.json", payload)
    return payload
