"""D2_D_ONLY_EVAL_v1 closed-loop rollouts for Oracle / encoded / Transformer arms."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.residuals import measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.simulation.capture import restore_capture
from envs.step_legal import step_legal
from evaluation.grasp_geometry import measure
from evaluation.handoff_from_state import evaluate_handoff_from_state
from evaluation.success_criteria import P_TGT, U_TGT, WORKING_POS_MM, WORKING_THETA_DEG
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d1_m111_fidelity_attribution.policies import InterventionPolicy
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import (
    production_cfg,
    run_d_oracle,
)
from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d3_d_only_m111_sft.io_util import write_csv, write_json
from experiments.precision.d3_d_only_m111_sft.paths import (
    D2_OUT,
    DT,
    MAX_STEPS,
    OUT,
    WINDOW,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action, load_m111


def load_ic_path_map() -> dict[str, str]:
    p = OUT / "IC_PATH_MAP.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    corpus = json.loads((D2_OUT / "CORPUS_CANDIDATES.json").read_text(encoding="utf-8"))
    return {r["traj_id"]: r["path"] for r in corpus["ics"]}


def _handoff_success_new(sim, ref) -> dict[str, Any]:
    """External SUCCESS_NEW monitor via legal handoff + 12s nominal."""
    try:
        pack = evaluate_handoff_from_state(sim, ref, stabilize_n=0)
        return {
            "SUCCESS_NEW": bool(pack.get("SUCCESS_NEW")),
            "SUCCESS_12S": bool(pack.get("SUCCESS_12S")),
            "reason": pack.get("reason") or pack.get("std_reason"),
        }
    except Exception as exc:
        m = measure(sim, U_TGT, P_TGT)
        ok = float(m["e_theta_deg"]) <= WORKING_THETA_DEG and float(m["e_pos_mm"]) <= WORKING_POS_MM
        return {
            "SUCCESS_NEW": bool(ok),
            "SUCCESS_12S": False,
            "fallback": True,
            "error": str(exc),
            "dtheta_deg": float(m["e_theta_deg"]),
            "e_pos_mm": float(m["e_pos_mm"]),
        }


def policy_step(model, book, rho, obs_seq, prev_seq, device):
    obs_in = obs_seq[-WINDOW:]
    prev_in = prev_seq[-WINDOW:]
    with torch.no_grad():
        logits, resid, _ = model(
            torch.as_tensor(np.stack(obs_in), device=device),
            torch.as_tensor(np.stack(prev_in), device=device),
        )
    tok = int(torch.argmax(logits[-1]).item())
    if tok == HANDOFF:
        return tok, np.zeros(7, np.float32), None
    if tok < 0 or tok >= MOTION_K:
        raise RuntimeError(f"illegal token {tok}")
    r = resid[-1].float().cpu().numpy().astype(np.float32)
    a = decode_m111_action(book, tok, r, rho=rho)
    return tok, r, a


def rollout_transformer(
    env,
    *,
    traj_id: str,
    blob: dict,
    model,
    book,
    rho: float,
    device,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    hist = ObservableObsState(DT)
    env._hist = hist
    env._prev = np.zeros(7, np.float32)
    obs_seq: list[np.ndarray] = []
    prev_seq: list[np.ndarray] = []
    tokens: list[int] = []
    actions: list[np.ndarray] = []
    bilateral_series: list[bool] = []
    contact_loss_events = 0
    prev_bilat = True
    stop_reason = "budget"
    handoff_t = None

    for t in range(int(max_steps)):
        obs = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
            np.float32,
        )
        obs_seq.append(obs)
        prev_seq.append(env._prev.copy())
        tok, _r, action = policy_step(model, book, rho, obs_seq, prev_seq, device)
        tokens.append(tok)
        if action is None:
            stop_reason = "policy_handoff"
            handoff_t = t
            break
        step_legal(env.sim, action)
        env._prev = np.asarray(action, np.float32).copy()
        actions.append(env._prev.copy())
        try:
            err = measure_errors(env.sim)
            bil = bool(err.get("bilateral"))
        except Exception:
            bil = True
        bilateral_series.append(bil)
        if prev_bilat and not bil:
            contact_loss_events += 1
        prev_bilat = bil

    # Geometry before destructive handoff probe
    try:
        err_exit = measure_errors(env.sim)
    except Exception:
        err_exit = {}
    hand = _handoff_success_new(env.sim, blob["ref"])
    restore_default_dynamics(env.sim, defaults)
    from collections import Counter

    return {
        "traj_id": traj_id,
        "arm": f"transformer_rho_{rho:.2f}",
        "status": stop_reason,
        "SUCCESS_NEW": int(bool(hand.get("SUCCESS_NEW"))),
        "SUCCESS_12S": int(bool(hand.get("SUCCESS_12S"))),
        "n_actions": len(actions),
        "handoff_t": handoff_t,
        "contact_loss_events": contact_loss_events,
        "dtheta_deg": None if not err_exit else err_exit.get("dtheta_deg"),
        "e_pos_mm": None if not err_exit else err_exit.get("e_pos_mm"),
        "bilateral_final": None if not err_exit else err_exit.get("bilateral"),
        "token_hist": dict(sorted(Counter(tokens).items())),
        "n_unique_tokens": len(set(tokens)),
        "failures": [] if hand.get("SUCCESS_NEW") else [stop_reason],
        "handoff_reason": hand.get("reason"),
    }


def eval_oracle_arm(
    env,
    *,
    traj_id: str,
    blob: dict,
    family: str,
    arm: str,
    codec: M111Codec | None,
) -> dict[str, Any]:
    if arm == "raw_oracle":
        pol = InterventionPolicy(name="A_raw", use_raw=True, use_m111=False, log_physics=True)
    elif arm.startswith("encoded_rho_"):
        rho = float(arm.split("_")[-1])
        pol = InterventionPolicy(name=arm, use_m111=True, rho=rho, log_physics=True)
    else:
        raise ValueError(arm)
    run = run_d_oracle(traj_id=traj_id, blob=blob, policy=pol, codec=codec, env=env)
    return {
        "traj_id": traj_id,
        "family": family,
        "arm": arm,
        "status": run.status,
        "SUCCESS_NEW": int(bool(run.success_new)),
        "SUCCESS_12S": int(bool(run.success_12s)),
        "n_actions": run.n_result_actions,
        "contact_loss_events": run.contact_loss_events,
        "dtheta_deg": run.dtheta_deg,
        "e_pos_mm": run.e_pos_mm,
        "phase_seq": " > ".join(run.phase_seq),
        "failures": "|".join(run.failures or []),
        "oracle_intrinsic_status": run.status,
    }


def evaluate_split_oracles(split: str) -> list[dict]:
    path_map = load_ic_path_map()
    rows = traj_rows(0.45, split)  # identical traj set
    codec = M111Codec.load()
    env = make_env()
    out = []
    arms = ["raw_oracle", "encoded_rho_0.35", "encoded_rho_0.45"]
    for i, row in enumerate(rows):
        blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
        print(f"[CL-oracle {split} {i+1}/{len(rows)}] {row['traj_id']}", flush=True)
        for arm in arms:
            r = eval_oracle_arm(
                env,
                traj_id=row["traj_id"],
                blob=blob,
                family=row.get("family") or "OTHER",
                arm=arm,
                codec=codec,
            )
            r["split"] = split
            out.append(r)
            print(
                f"  {arm} NEW={r['SUCCESS_NEW']} status={r['status']} steps={r['n_actions']}",
                flush=True,
            )
    write_csv(OUT / "closedloop" / f"oracle_{split}.csv", out)
    write_json(OUT / "closedloop" / f"oracle_{split}.json", out)
    return out


def evaluate_split_transformers(
    split: str,
    *,
    seed: int,
    models: tuple[str, ...] = ("A_rho0.35", "B_rho0.45"),
) -> list[dict]:
    path_map = load_ic_path_map()
    rows = traj_rows(0.45, split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()
    out = []
    for name in models:
        rho = 0.35 if "0.35" in name else 0.45
        ckpt = OUT / "checkpoints" / f"seed_{seed}" / name / "checkpoint_best.pt"
        model, book, saved = load_m111(ckpt, device)
        live = float(model.res_cap)
        if abs(live - rho) > 1e-6:
            raise RuntimeError(f"{name} live res_cap {live} != {rho}")
        print(f"[CL-tf {split} seed={seed} {name}] res_cap={live}", flush=True)
        for i, row in enumerate(rows):
            blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
            r = rollout_transformer(
                env,
                traj_id=row["traj_id"],
                blob=blob,
                model=model,
                book=book,
                rho=rho,
                device=device,
            )
            r["family"] = row.get("family")
            r["split"] = split
            r["seed"] = seed
            r["model"] = name
            out.append(r)
            print(
                f"  {row['traj_id'][:40]} NEW={r['SUCCESS_NEW']} steps={r['n_actions']} "
                f"theta={r['dtheta_deg']}",
                flush=True,
            )
    write_csv(OUT / "closedloop" / f"transformer_seed{seed}_{split}.csv", out)
    write_json(OUT / "closedloop" / f"transformer_seed{seed}_{split}.json", out)
    return out
