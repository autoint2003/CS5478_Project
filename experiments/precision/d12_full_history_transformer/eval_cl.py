"""Part E — closed-loop val evaluation for context arms."""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.step_legal import step_legal
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d5_d_only_handoff_ablation.ablation import (
    _geom,
    _geom_ready,
    _probe_handoff_ready,
)
from experiments.precision.d12_full_history_transformer.io_util import write_csv, write_json
from experiments.precision.d12_full_history_transformer.paths import CTX_A, CTX_B, CTX_FULL_CAP, OUT, RHO
from experiments.precision.d12_full_history_transformer.train import load_d12_m111
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action


def policy_step(model, obs_seq, prev_seq, device, *, max_pos: int, suppress_handoff: bool):
    obs_in = obs_seq[-max_pos:]
    prev_in = prev_seq[-max_pos:]
    with torch.no_grad():
        logits, resid, _ = model(
            torch.as_tensor(np.stack(obs_in), device=device),
            torch.as_tensor(np.stack(prev_in), device=device),
        )
    logit = logits[-1].clone()
    if suppress_handoff:
        logit[HANDOFF] = float("-inf")
    tok = int(torch.argmax(logit).item())
    r = resid[-1].float().cpu().numpy().astype(np.float32)
    return tok, r


def rollout(
    env,
    *,
    traj_id: str,
    blob: dict,
    model,
    book,
    device,
    max_pos: int,
    suppress_handoff: bool,
    max_steps: int = 800,
) -> dict[str, Any]:
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    hist = ObservableObsState(0.02)
    env._hist = hist
    env._prev = np.zeros(7, np.float32)
    obs_seq: list[np.ndarray] = []
    prev_seq: list[np.ndarray] = []
    contact_loss = 0
    prev_bil = True
    stop = "budget"
    first_hand = None
    ever_ready = False
    geom_series = []

    for t in range(max_steps):
        obs = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
            np.float32,
        )
        obs_seq.append(obs)
        prev_seq.append(env._prev.copy())
        tok, resid = policy_step(
            model, obs_seq, prev_seq, device, max_pos=max_pos, suppress_handoff=suppress_handoff
        )
        if tok == HANDOFF:
            if first_hand is None:
                first_hand = t
            if not suppress_handoff:
                stop = "policy_handoff"
                break
            raise RuntimeError("HANDOFF despite suppression")
        if tok < 0 or tok >= MOTION_K:
            raise RuntimeError(f"bad token {tok}")
        action = decode_m111_action(book, tok, resid, rho=RHO)
        step_legal(env.sim, action)
        env._prev = np.asarray(action, np.float32).copy()
        g = _geom(env.sim)
        geom_series.append(g)
        bil = bool(g.get("bilateral", True))
        if prev_bil and not bil:
            contact_loss += 1
        prev_bil = bil
        if _geom_ready(g):
            ever_ready = True

    final_probe = _probe_handoff_ready(env, blob["ref"])
    auto = bool((not suppress_handoff) and stop == "policy_handoff" and final_probe.get("SUCCESS_NEW"))
    restore_default_dynamics(env.sim, defaults)
    return {
        "traj_id": traj_id,
        "suppress_handoff": suppress_handoff,
        "status": stop,
        "n_actions": len(geom_series),
        "autonomous_SUCCESS_NEW": int(auto),
        "diagnostic_final_SUCCESS_NEW": int(bool(final_probe.get("SUCCESS_NEW"))),
        "ever_geom_ready": int(ever_ready),
        "contact_loss_events": contact_loss,
        "first_HANDOFF_pred_t": first_hand,
    }


def evaluate_seed(seed: int) -> list[dict]:
    path_map = load_ic_path_map()
    rows = traj_rows(RHO, "val")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()
    arms = (
        ("A_ctx160", CTX_A),
        ("B_ctx640", CTX_B),
        ("C_full", CTX_FULL_CAP),
    )
    out = []
    for label, max_pos in arms:
        ckpt = OUT / "checkpoints" / f"seed_{seed}" / label / "checkpoint_best.pt"
        if not ckpt.is_file():
            continue
        model, book = load_d12_m111(ckpt, device, max_pos=max_pos)
        print(f"[D12 CL] seed={seed} {label}", flush=True)
        for row in rows:
            blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
            for suppress in (False, True):
                r = rollout(
                    env,
                    traj_id=row["traj_id"],
                    blob=blob,
                    model=model,
                    book=book,
                    device=device,
                    max_pos=max_pos,
                    suppress_handoff=suppress,
                )
                r["arm"] = f"d12_{label}_{'supp' if suppress else 'norm'}"
                r["model"] = label
                r["family"] = row.get("family")
                r["seed"] = seed
                out.append(r)
                print(
                    f"  {row['traj_id'][:36]} {r['arm']} auto={r['autonomous_SUCCESS_NEW']} "
                    f"geom={r['ever_geom_ready']} steps={r['n_actions']}",
                    flush=True,
                )
    (OUT / "closedloop").mkdir(parents=True, exist_ok=True)
    write_json(OUT / "closedloop" / f"seed{seed}_val.json", out)
    write_csv(OUT / "closedloop" / f"seed{seed}_val.csv", out)
    return out


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    return {
        arm: {
            "n": len(rs),
            "autonomous_SUCCESS_NEW": int(sum(r.get("autonomous_SUCCESS_NEW") or 0 for r in rs)),
            "ever_geom_ready": int(sum(r.get("ever_geom_ready") or 0 for r in rs)),
            "mean_steps": float(np.mean([r.get("n_actions") or 0 for r in rs])),
        }
        for arm, rs in by.items()
    }
