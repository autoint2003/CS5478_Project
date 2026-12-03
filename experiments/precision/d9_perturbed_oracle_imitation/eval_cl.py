"""Part C2 — closed-loop eval for clean vs perturbed augmentation arms."""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d5_d_only_handoff_ablation.ablation import rollout_arm
from experiments.precision.d9_perturbed_oracle_imitation.io_util import write_csv, write_json
from experiments.precision.d9_perturbed_oracle_imitation.paths import OUT, RHO
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from models.m111_checkpoint import load_m111


def evaluate_seed(seed: int, split: str = "val") -> list[dict]:
    path_map = load_ic_path_map()
    rows = traj_rows(RHO, split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()
    out = []
    models = (
        ("A_clean_aug", OUT / "checkpoints" / f"seed_{seed}" / "A_clean_aug" / "checkpoint_best.pt"),
        ("B_perturbed_aug", OUT / "checkpoints" / f"seed_{seed}" / "B_perturbed_aug" / "checkpoint_best.pt"),
    )
    for name, ckpt in models:
        model, book, _ = load_m111(ckpt, device)
        if abs(float(model.res_cap) - RHO) > 1e-6:
            raise RuntimeError(f"{name} res_cap={model.res_cap}")
        print(f"[D9 CL] seed={seed} {name} res_cap={model.res_cap}", flush=True)
        for row in rows:
            blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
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
                r["arm"] = f"d9_{name}_{'supp' if suppress else 'norm'}"
                r["family"] = row.get("family")
                r["split"] = split
                r["seed"] = seed
                r["model"] = name
                out.append(r)
                print(
                    f"  {row['traj_id'][:36]} {r['arm']} auto={r['autonomous_SUCCESS_NEW']} "
                    f"diag={r['diagnostic_final_SUCCESS_NEW']} geom={r.get('ever_geom_ready')} "
                    f"steps={r['n_actions']}",
                    flush=True,
                )
    (OUT / "closedloop").mkdir(parents=True, exist_ok=True)
    write_json(OUT / "closedloop" / f"transformer_seed{seed}_{split}.json", out)
    write_csv(OUT / "closedloop" / f"transformer_seed{seed}_{split}.csv", out)
    return out


def summarize(rows: list[dict]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    out = {}
    for arm, rs in by.items():
        out[arm] = {
            "n": len(rs),
            "autonomous_SUCCESS_NEW": int(sum(int(r.get("autonomous_SUCCESS_NEW") or 0) for r in rs)),
            "diagnostic_final_SUCCESS_NEW": int(
                sum(int(r.get("diagnostic_final_SUCCESS_NEW") or 0) for r in rs)
            ),
            "ever_geom_ready": int(sum(int(r.get("ever_geom_ready") or 0) for r in rs)),
            "mean_steps": float(np.mean([r.get("n_actions") or 0 for r in rs])),
        }
    return out
