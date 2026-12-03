"""Collect Oracle physical-state clouds (clean / D9 / targeted) on train panel."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d2_d_only_imitation_setup.record_expert import ExpertEpisode
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d9_perturbed_oracle_imitation.perturb import PerturbationSpec
from experiments.precision.d9_perturbed_oracle_imitation.runner import run_oracle_episode
from experiments.precision.d10_targeted_perturbation.io_util import write_json
from experiments.precision.d10_targeted_perturbation.paths import OUT
from experiments.precision.d10_targeted_perturbation.phys import phys_to_vec
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env


def _episode_phys_vecs(ep: ExpertEpisode) -> np.ndarray:
    rows = []
    for s in ep.steps:
        p = s.physics or {}
        if "error" in p or p.get("dtheta_deg") is None:
            continue
        # map ExpertStep.physics (from _phys) into phys_to_vec fields
        e_signed = p.get("e_signed_mm") or [0, 0, 0]
        fn_l = float(p.get("fn_L") or 0)
        fn_r = float(p.get("fn_R") or 0)
        fn_tot = max(1e-6, float(p.get("fn_tot") or 0))
        mapped = {
            "dtheta_deg": p.get("dtheta_deg"),
            "e_pos_mm": p.get("e_pos_mm"),
            "e_signed_mm": e_signed,
            "bilateral": p.get("bilateral"),
            "fn_asym": abs(fn_l - fn_r) / fn_tot,
            "v_rel_norm": p.get("v_rel_norm"),
            "w_rel_norm": p.get("w_rel_norm"),
        }
        rows.append(phys_to_vec(mapped))
    if not rows:
        return np.zeros((0, 9), np.float32)
    return np.stack(rows, axis=0).astype(np.float32)


def _episode_actions(ep: ExpertEpisode) -> np.ndarray:
    if not ep.steps:
        return np.zeros((0, 7), np.float32)
    return np.stack([s.raw_action for s in ep.steps], axis=0).astype(np.float32)


def collect_oracle_bank(
    panel: list[dict],
    *,
    label: str,
    spec_fn,
) -> dict[str, Any]:
    """Run Oracle on each panel IC with optional perturbation from spec_fn(family, row)."""
    path_map = load_ic_path_map()
    env = make_env()
    out_dir = OUT / "oracle_banks" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in panel:
        tid = row["traj_id"]
        fam = str(row.get("family"))
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        spec = spec_fn(fam, row) if spec_fn else None
        print(f"[D10 oracle:{label}] {tid[:42]} spec={None if spec is None else spec.label}", flush=True)
        ep, plog, geom = run_oracle_episode(
            env,
            blob,
            traj_id=f"{tid}__{label}",
            family=fam,
            donor_id=row.get("donor_id") or "?",
            split="train",
            spec=spec,
        )
        vecs = _episode_phys_vecs(ep)
        acts = _episode_actions(ep)
        stem = f"{label}__{tid}"
        np.savez_compressed(out_dir / f"{stem}.npz", phys_vecs=vecs, actions=acts)
        n_app = 0 if plog is None else len(plog.applied_steps)
        rows.append(
            {
                "traj_id": tid,
                "family": fam,
                "label": label,
                "npz_relpath": f"oracle_banks/{label}/{stem}.npz",
                "n_steps": int(vecs.shape[0]),
                "success_new": bool(ep.success_new),
                "status": ep.status,
                "n_applied": n_app,
                "trigger_t": None if plog is None else plog.trigger_legal_t,
                "phases_at_apply": None if plog is None else list(plog.phases_at_apply),
                "exit_e_pos_mm": geom.get("exit_e_pos_mm"),
                "exit_dtheta_deg": geom.get("exit_dtheta_deg"),
                "failures": list(ep.failures or []),
                "spec": None if spec is None else spec.to_dict(),
            }
        )
    summary = {
        "label": label,
        "n": len(rows),
        "n_success": sum(1 for r in rows if r["success_new"]),
        "n_with_apply": sum(1 for r in rows if (r.get("n_applied") or 0) > 0),
        "rows": rows,
    }
    write_json(OUT / f"ORACLE_BANK_{label.upper()}.json", summary)
    return summary
