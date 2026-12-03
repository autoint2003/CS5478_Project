"""Steps 2–4 — Frozen-checkpoint HANDOFF inference ablation on D2 val ICs."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.residuals import measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.simulation.capture import restore_capture, take_capture
from envs.step_legal import step_legal
from evaluation.handoff_from_state import evaluate_handoff_from_state
from evaluation.success_criteria import WORKING_POS_MM, WORKING_THETA_DEG
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d5_d_only_handoff_ablation.io_util import write_csv, write_json
from experiments.precision.d5_d_only_handoff_ablation.paths import (
    D4_OUT,
    DT,
    MAX_STEPS,
    MODELS,
    OUT,
    RHO,
    SEEDS,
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
            "dz_mm": float(err.get("dz_mm")) if err.get("dz_mm") is not None else None,
            "dx_mm": float(err.get("dx_mm")) if err.get("dx_mm") is not None else None,
        }
    except Exception as exc:
        return {"error": str(exc)}


def _geom_ready(g: dict[str, Any]) -> bool:
    """Cheap non-mutating readiness: working pose + bilateral (not SUCCESS_NEW)."""
    th = g.get("dtheta_deg")
    ep = g.get("e_pos_mm")
    bil = g.get("bilateral")
    if th is None or ep is None:
        return False
    return (
        float(th) <= WORKING_THETA_DEG
        and float(ep) <= WORKING_POS_MM
        and bool(bil)
    )


def _probe_handoff_ready(env, ref) -> dict[str, Any]:
    """Non-mutating SUCCESS_NEW probe via capture restore (expensive; call sparsely)."""
    cap = take_capture(env)
    try:
        pack = evaluate_handoff_from_state(env.sim, ref, stabilize_n=0)
        return {
            "SUCCESS_NEW": bool(pack.get("SUCCESS_NEW")),
            "SUCCESS_12S": bool(pack.get("SUCCESS_12S")),
            "reason": pack.get("reason") or pack.get("std_reason"),
        }
    except Exception as exc:
        return {"SUCCESS_NEW": False, "error": str(exc)}
    finally:
        restore_capture(env, cap)


def policy_logits(model, obs_seq, prev_seq, device, *, suppress_handoff: bool):
    obs_in = obs_seq[-WINDOW:]
    prev_in = prev_seq[-WINDOW:]
    with torch.no_grad():
        logits, resid, _ = model(
            torch.as_tensor(np.stack(obs_in), device=device),
            torch.as_tensor(np.stack(prev_in), device=device),
        )
    logit = logits[-1].clone()
    shadow_h = float(logit[HANDOFF].item())
    # rank of HANDOFF before suppression
    order = torch.argsort(logit, descending=True)
    rank_h = int((order == HANDOFF).nonzero(as_tuple=False)[0].item())
    if suppress_handoff:
        logit[HANDOFF] = float("-inf")
    tok = int(torch.argmax(logit).item())
    r = resid[-1].float().cpu().numpy().astype(np.float32)
    return tok, r, shadow_h, rank_h


def rollout_arm(
    env,
    *,
    traj_id: str,
    blob: dict,
    model,
    book,
    device,
    suppress_handoff: bool,
    max_steps: int = MAX_STEPS,
    full_probe_every: int = 500,
) -> dict[str, Any]:
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    hist = ObservableObsState(DT)
    env._hist = hist
    env._prev = np.zeros(7, np.float32)
    obs_seq: list[np.ndarray] = []
    prev_seq: list[np.ndarray] = []
    tokens: list[int] = []
    shadow_h_series: list[float] = []
    shadow_rank_series: list[int] = []
    geom_series: list[dict] = []
    probe_series: list[dict] = []
    contact_loss_events = 0
    prev_bilat = True
    stop_reason = "budget"
    first_handoff_pred_t = None
    first_handoff_geom = None
    first_handoff_probe = None
    first_ready_t = None
    first_ready_stable_t = None
    ready_then_lost = False
    ever_ready = False
    last_ready = False
    ever_full_new = False
    geom_ready_streak = 0

    for t in range(int(max_steps)):
        obs = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
            np.float32,
        )
        obs_seq.append(obs)
        prev_seq.append(env._prev.copy())
        tok, resid, shadow_h, rank_h = policy_logits(
            model, obs_seq, prev_seq, device, suppress_handoff=suppress_handoff
        )
        tokens.append(tok)
        shadow_h_series.append(shadow_h)
        shadow_rank_series.append(rank_h)

        # Would-have-HANDOFF under normal argmax (shadow)
        would_h = (not suppress_handoff and tok == HANDOFF) or (
            suppress_handoff and rank_h == 0
        )
        if would_h and first_handoff_pred_t is None:
            first_handoff_pred_t = t
            first_handoff_geom = _geom(env.sim)
            first_handoff_probe = _probe_handoff_ready(env, blob["ref"])
            probe_series.append({"t": t, "kind": "first_HANDOFF_pred", **first_handoff_probe})
            if first_handoff_probe.get("SUCCESS_NEW"):
                ever_full_new = True

        if not suppress_handoff and tok == HANDOFF:
            stop_reason = "policy_handoff"
            break

        if tok == HANDOFF:
            raise RuntimeError("HANDOFF selected despite suppression")
        if tok < 0 or tok >= MOTION_K:
            raise RuntimeError(f"illegal motion token {tok}")

        action = decode_m111_action(book, tok, resid, rho=RHO)
        step_legal(env.sim, action)
        env._prev = np.asarray(action, np.float32).copy()

        g = _geom(env.sim)
        geom_series.append(g)
        bil = bool(g.get("bilateral", True))
        if prev_bilat and not bil:
            contact_loss_events += 1
        prev_bilat = bil

        # Cheap continuous readiness (geometry only; not SUCCESS_NEW)
        ready = _geom_ready(g)
        if ready:
            ever_ready = True
            geom_ready_streak += 1
            if first_ready_t is None:
                first_ready_t = t
            if geom_ready_streak >= 25 and first_ready_stable_t is None:
                first_ready_stable_t = t
            last_ready = True
        else:
            if ever_ready and last_ready:
                ready_then_lost = True
            last_ready = False
            geom_ready_streak = 0

        # Sparse expensive SUCCESS_NEW probes (non-mutating)
        if t > 0 and t % int(full_probe_every) == 0:
            pr = _probe_handoff_ready(env, blob["ref"])
            probe_series.append({"t": t, "kind": "periodic", **pr})
            if pr.get("SUCCESS_NEW"):
                ever_full_new = True

    final_geom = _geom(env.sim)
    final_probe = _probe_handoff_ready(env, blob["ref"])
    probe_series.append({"t": len(geom_series), "kind": "final", **final_probe})
    if final_probe.get("SUCCESS_NEW"):
        ever_full_new = True
    autonomous_success = False
    if not suppress_handoff and stop_reason == "policy_handoff":
        autonomous_success = bool(final_probe.get("SUCCESS_NEW"))
    restore_default_dynamics(env.sim, defaults)

    # Motion summary after first would-handoff (arm B continuation)
    post = {}
    if first_handoff_pred_t is not None and geom_series:
        start = min(first_handoff_pred_t, len(geom_series) - 1)
        slice_g = geom_series[start:]
        if slice_g:
            th0 = slice_g[0].get("dtheta_deg")
            th1 = slice_g[-1].get("dtheta_deg")
            ep0 = slice_g[0].get("e_pos_mm")
            ep1 = slice_g[-1].get("e_pos_mm")
            post = {
                "n_steps_after_first_HANDOFF_pred": len(slice_g),
                "theta_at_first_pred": th0,
                "theta_at_end": th1,
                "theta_improved": (
                    th0 is not None and th1 is not None and float(th1) < float(th0) - 0.5
                ),
                "epos_at_first_pred": ep0,
                "epos_at_end": ep1,
                "epos_improved": (
                    ep0 is not None and ep1 is not None and float(ep1) < float(ep0) - 0.5
                ),
                "contact_loss_after": contact_loss_events,  # whole-ep; refined below
                "shadow_HANDOFF_argmax_frac_after": (
                    float(np.mean([1.0 if r == 0 else 0.0 for r in shadow_rank_series[first_handoff_pred_t:]]))
                    if first_handoff_pred_t < len(shadow_rank_series)
                    else None
                ),
            }

    return {
        "traj_id": traj_id,
        "arm": "handoff_suppressed" if suppress_handoff else "normal",
        "suppress_handoff": bool(suppress_handoff),
        "status": stop_reason,
        "n_actions": len(geom_series),
        "autonomous_SUCCESS_NEW": int(autonomous_success),
        "diagnostic_final_SUCCESS_NEW": int(bool(final_probe.get("SUCCESS_NEW"))),
        "diagnostic_final_reason": final_probe.get("reason"),
        "final_geom": final_geom,
        "first_HANDOFF_pred_t": first_handoff_pred_t,
        "first_HANDOFF_geom": first_handoff_geom,
        "first_HANDOFF_probe": first_handoff_probe,
        "first_ready_t": first_ready_t,
        "first_ready_stable_t": first_ready_stable_t,
        "ever_geom_ready": int(ever_ready),
        "ever_diagnostic_ready": int(ever_full_new),  # full SUCCESS_NEW probe hit
        "ready_then_lost": int(ready_then_lost),
        "contact_loss_events": contact_loss_events,
        "token_hist": dict(sorted(Counter(tokens).items())),
        "n_unique_tokens": len(set(tokens)),
        "shadow_HANDOFF_argmax_frac": float(np.mean([1.0 if r == 0 else 0.0 for r in shadow_rank_series]))
        if shadow_rank_series
        else None,
        "post_first_HANDOFF_motion": post,
        "n_probes": len(probe_series),
        "reachability": (
            "autonomous_success"
            if autonomous_success
            else (
                "handoff_ready_stable"
                if first_ready_stable_t is not None and ever_full_new
                else (
                    "first_passage_geom_ready"
                    if ever_ready and not ready_then_lost
                    else (
                        "ready_then_lost"
                        if ready_then_lost
                        else (
                            "diagnostic_SUCCESS_NEW_only"
                            if ever_full_new
                            else "never_ready"
                        )
                    )
                )
            )
        ),
    }


def evaluate_seed_model(seed: int, model_name: str, split: str = "val") -> list[dict]:
    path_map = load_ic_path_map()
    rows = traj_rows(RHO, split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = D4_OUT / "checkpoints" / f"seed_{seed}" / model_name / "checkpoint_best.pt"
    model, book, _ = load_m111(ckpt, device)
    if abs(float(model.res_cap) - RHO) > 1e-6:
        raise RuntimeError(f"{model_name} res_cap={model.res_cap}")
    env = make_env()
    out = []
    print(f"[D5 abl] seed={seed} model={model_name} split={split}", flush=True)
    for i, row in enumerate(rows):
        blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
        print(f"  [{i+1}/{len(rows)}] {row['traj_id'][:48]}", flush=True)
        for suppress in (False, True):
            r = rollout_arm(
                env,
                traj_id=row["traj_id"],
                blob=blob,
                model=model,
                book=book,
                device=device,
                suppress_handoff=suppress,
            )
            r["family"] = row.get("family")
            r["split"] = split
            r["seed"] = seed
            r["model"] = model_name
            out.append(r)
            print(
                f"    arm={'supp' if suppress else 'norm'} status={r['status']} "
                f"autoNEW={r['autonomous_SUCCESS_NEW']} diagNEW={r['diagnostic_final_SUCCESS_NEW']} "
                f"firstH={r['first_HANDOFF_pred_t']} ready={r['ever_diagnostic_ready']} "
                f"steps={r['n_actions']}",
                flush=True,
            )
    return out


def run_ablation(*, seeds=SEEDS, models=MODELS, split: str = "val") -> dict[str, Any]:
    (OUT / "rollouts").mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed in seeds:
        for name in models:
            rows = evaluate_seed_model(int(seed), name, split=split)
            write_json(OUT / "rollouts" / f"seed{seed}_{name}_{split}.json", rows)
            write_csv(OUT / "rollouts" / f"seed{seed}_{name}_{split}.csv", rows)
            all_rows.extend(rows)
    write_json(OUT / "ABLATION_ALL_VAL.json", all_rows)
    write_csv(OUT / "ABLATION_ALL_VAL.csv", all_rows)
    return {"n": len(all_rows), "rows": all_rows}
