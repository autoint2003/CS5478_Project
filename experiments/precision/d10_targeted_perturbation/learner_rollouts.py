"""Part A1–A2 — train-donor learner rollouts + first-divergence audit."""

from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.step_legal import step_legal
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d5_d_only_handoff_ablation.ablation import (
    _probe_handoff_ready,
    policy_logits,
)
from experiments.precision.d10_targeted_perturbation.io_util import write_json
from experiments.precision.d10_targeted_perturbation.paths import (
    LEARNER_CKPTS,
    LEARNER_MAX_STEPS,
    MANIFEST_045,
    N_ICS_PER_FAMILY,
    OUT,
    RHO,
    SUPPRESS_MAX_STEPS,
    WINDOW,
)
from experiments.precision.d10_targeted_perturbation.phys import phys_to_vec, sample_phys
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action, load_m111


def select_train_panel(n_per_fam: int = N_ICS_PER_FAMILY) -> list[dict]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by: dict[str, list] = defaultdict(list)
    for r in train:
        by[str(r.get("family"))].append(r)
    chosen = []
    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        pool = sorted(by.get(fam) or [], key=lambda r: int(r.get("n_motion") or 10**9))
        # Prefer mid-length over shortest-only (DTHETA short) and longest
        mid = pool[len(pool) // 4 : max(len(pool) // 4 + n_per_fam, n_per_fam)]
        for r in (mid or pool)[:n_per_fam]:
            chosen.append(r)
    return chosen


def _first_events(phys: list[dict], actions: list[np.ndarray], tokens: list[int]) -> dict[str, Any]:
    """Identify first divergence-like events from physical trajectory alone.

    Without paired expert actions in-loop, action deviation vs expert is deferred
    to offline comparison. Here we mark first physical deterioration events.
    """
    out: dict[str, Any] = {
        "first_contact_loss_t": None,
        "first_theta_increase_t": None,
        "first_epos_increase_t": None,
        "first_premature_handoff_t": None,
        "first_irreversible_t": None,
        "peak_dtheta_deg": None,
        "peak_e_pos_mm": None,
    }
    if not phys:
        return out
    th0 = float(phys[0].get("dtheta_deg") or 0)
    ep0 = float(phys[0].get("e_pos_mm") or 0)
    out["peak_dtheta_deg"] = th0
    out["peak_e_pos_mm"] = ep0
    prev_bil = bool(phys[0].get("bilateral"))
    for t, p in enumerate(phys):
        th = float(p.get("dtheta_deg") or 0)
        ep = float(p.get("e_pos_mm") or 0)
        out["peak_dtheta_deg"] = max(out["peak_dtheta_deg"], th)
        out["peak_e_pos_mm"] = max(out["peak_e_pos_mm"], ep)
        bil = bool(p.get("bilateral"))
        if prev_bil and not bil and out["first_contact_loss_t"] is None:
            out["first_contact_loss_t"] = t
        if t > 5 and th > th0 + 2.0 and out["first_theta_increase_t"] is None:
            out["first_theta_increase_t"] = t
        if t > 5 and ep > ep0 + 2.0 and out["first_epos_increase_t"] is None:
            out["first_epos_increase_t"] = t
        # irreversible heuristic: contact loss + large errors sustained
        if (
            out["first_irreversible_t"] is None
            and not bil
            and (th > 25 or ep > 25)
            and t > 20
        ):
            out["first_irreversible_t"] = t
        prev_bil = bil
    # premature HANDOFF: early token==HANDOFF is recorded by caller
    return out


def rollout_learner(
    env,
    *,
    traj_id: str,
    blob: dict,
    model,
    book,
    device,
    suppress_handoff: bool,
    max_steps: int,
) -> dict[str, Any]:
    defaults = snapshot_default_dynamics(env.sim)
    restore_ic(env, blob["capture"], defaults=defaults)
    hist = ObservableObsState(0.02)
    env._hist = hist
    env._prev = np.zeros(7, np.float32)
    obs_seq: list[np.ndarray] = []
    prev_seq: list[np.ndarray] = []
    tokens: list[int] = []
    actions: list[np.ndarray] = []
    phys_rows: list[dict] = []
    stop_reason = "budget"
    first_handoff_t = None

    for t in range(int(max_steps)):
        obs = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
            np.float32,
        )
        obs_seq.append(obs)
        prev_seq.append(env._prev.copy())
        tok, resid, _, _ = policy_logits(
            model, obs_seq, prev_seq, device, suppress_handoff=suppress_handoff
        )
        tokens.append(tok)
        if tok == HANDOFF:
            if first_handoff_t is None:
                first_handoff_t = t
            if not suppress_handoff:
                stop_reason = "policy_handoff"
                break
            raise RuntimeError("HANDOFF despite suppression")
        if tok < 0 or tok >= MOTION_K:
            raise RuntimeError(f"illegal token {tok}")
        action = decode_m111_action(book, tok, resid, rho=RHO)
        step_legal(env.sim, action)
        env._prev = np.asarray(action, np.float32).copy()
        actions.append(env._prev.copy())
        try:
            phys_rows.append(sample_phys(env.sim))
        except Exception as exc:
            phys_rows.append({"error": str(exc), "dtheta_deg": None, "e_pos_mm": None})

    final_probe = _probe_handoff_ready(env, blob["ref"])
    events = _first_events(phys_rows, actions, tokens)
    events["first_premature_handoff_t"] = (
        first_handoff_t
        if first_handoff_t is not None and first_handoff_t < 40
        else None
    )
    events["first_handoff_t"] = first_handoff_t
    # subsample phys for storage (every 5th + events)
    keep_idx = set(range(0, len(phys_rows), 5))
    for k in (
        "first_contact_loss_t",
        "first_theta_increase_t",
        "first_epos_increase_t",
        "first_irreversible_t",
        "first_handoff_t",
    ):
        if events.get(k) is not None:
            keep_idx.add(int(events[k]))
    phys_compact = [{"t": i, **phys_rows[i]} for i in sorted(keep_idx) if i < len(phys_rows)]
    vecs = np.stack([phys_to_vec(p) for p in phys_rows], axis=0) if phys_rows else np.zeros((0, 9))
    # action history fingerprint (last 8 mean/std)
    act = np.stack(actions, axis=0) if actions else np.zeros((0, 7))
    restore_default_dynamics(env.sim, defaults)
    return {
        "traj_id": traj_id,
        "suppress_handoff": bool(suppress_handoff),
        "status": stop_reason,
        "n_steps": len(actions),
        "autonomous_SUCCESS_NEW": int(
            (not suppress_handoff)
            and stop_reason == "policy_handoff"
            and bool(final_probe.get("SUCCESS_NEW"))
        ),
        "diagnostic_SUCCESS_NEW": int(bool(final_probe.get("SUCCESS_NEW"))),
        "events": events,
        "phys_compact": phys_compact,
        "phys_vecs": vecs,  # full; stripped before JSON
        "actions": act,
        "token_hist": dict(sorted(Counter(tokens).items())),
        "final_probe": final_probe,
    }


def collect_learner_deviations() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    path_map = load_ic_path_map()
    panel = select_train_panel()
    write_json(OUT / "TRAIN_PANEL.json", {"trajectories": panel, "n": len(panel)})
    env = make_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    phys_by_traj: dict[str, list] = defaultdict(list)
    action_hist_by_traj: dict[str, list] = defaultdict(list)

    for ckpt_name, ckpt_path in LEARNER_CKPTS:
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(ckpt_path)
        model, book, _ = load_m111(ckpt_path, device)
        if abs(float(model.res_cap) - RHO) > 1e-6:
            raise RuntimeError(f"{ckpt_name} res_cap={model.res_cap}")
        print(f"[D10 A] learner ckpt={ckpt_name}", flush=True)
        for row in panel:
            tid = row["traj_id"]
            fam = str(row.get("family"))
            blob = pickle.loads(Path(path_map[tid]).read_bytes())
            for suppress, mx in ((False, LEARNER_MAX_STEPS), (True, SUPPRESS_MAX_STEPS)):
                tag = "supp" if suppress else "norm"
                print(f"  {tid[:40]} {tag}", flush=True)
                r = rollout_learner(
                    env,
                    traj_id=tid,
                    blob=blob,
                    model=model,
                    book=book,
                    device=device,
                    suppress_handoff=suppress,
                    max_steps=mx,
                )
                r["ckpt"] = ckpt_name
                r["family"] = fam
                r["donor_id"] = row.get("donor_id")
                # store vecs separately
                vecs = r.pop("phys_vecs")
                acts = r.pop("actions")
                stem = f"{ckpt_name}__{tid}__{tag}"
                roll_dir = OUT / "learner_rollouts"
                roll_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    roll_dir / f"{stem}.npz",
                    phys_vecs=vecs.astype(np.float32),
                    actions=acts.astype(np.float32),
                )
                r["npz_relpath"] = f"learner_rollouts/{stem}.npz"
                all_rows.append({k: v for k, v in r.items() if k != "phys_compact"})
                # keep compact phys in side file per row via events only for JSON size
                if not suppress:
                    phys_by_traj[tid].append(
                        {
                            "ckpt": ckpt_name,
                            "n_steps": r["n_steps"],
                            "events": r["events"],
                            "npz": r["npz_relpath"],
                        }
                    )
                    if len(acts) >= 8:
                        action_hist_by_traj[tid].append(acts[-8:].mean(axis=0).tolist())

    # Aggregate first-divergence stats (trajectory-level, not step-iid)
    event_counts = Counter()
    by_fam = defaultdict(lambda: Counter())
    for r in all_rows:
        if r.get("suppress_handoff"):
            continue
        ev = r.get("events") or {}
        for k, v in ev.items():
            if k.startswith("first_") and v is not None:
                event_counts[k] += 1
                by_fam[r["family"]][k] += 1

    audit = {
        "n_rollouts": len(all_rows),
        "n_norm": sum(1 for r in all_rows if not r.get("suppress_handoff")),
        "n_supp": sum(1 for r in all_rows if r.get("suppress_handoff")),
        "n_auto_success": sum(int(r.get("autonomous_SUCCESS_NEW") or 0) for r in all_rows),
        "event_counts_norm_only": dict(event_counts),
        "event_counts_by_family": {k: dict(v) for k, v in by_fam.items()},
        "ckpts": [c[0] for c in LEARNER_CKPTS],
        "panel_n": len(panel),
        "note": (
            "Oracle FSM phases are NOT assigned to learner trajectories. "
            "First-divergence events are physical/heuristic."
        ),
    }
    write_json(OUT / "LEARNER_ROLLOUT_ROWS.json", {"rows": all_rows})
    write_json(OUT / "LEARNER_DEVIATION_AUDIT.json", audit)
    write_json(OUT / "LEARNER_PHYS_INDEX.json", dict(phys_by_traj))
    return {"panel": panel, "rows": all_rows, "audit": audit}
