"""Part 5 — Closed-loop normal + HANDOFF-suppressed for D6 A/B."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import torch

from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d5_d_only_handoff_ablation.ablation import rollout_arm
from experiments.precision.d6_d_only_midphase_motion.io_util import write_csv, write_json
from experiments.precision.d6_d_only_midphase_motion.paths import OUT, RHO
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from models.m111_checkpoint import load_m111


def evaluate_transformers(split: str, seed: int) -> list[dict]:
    path_map = load_ic_path_map()
    rows = traj_rows(RHO, split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()
    out = []
    models = (
        ("A_uniform", OUT / "checkpoints" / f"seed_{seed}" / "A_uniform" / "checkpoint_best.pt"),
        ("B_midphase", OUT / "checkpoints" / f"seed_{seed}" / "B_midphase" / "checkpoint_best.pt"),
    )
    for name, ckpt in models:
        model, book, _ = load_m111(ckpt, device)
        if abs(float(model.res_cap) - RHO) > 1e-6:
            raise RuntimeError(f"{name} res_cap={model.res_cap}")
        print(f"[D6 CL] seed={seed} {name} res_cap={model.res_cap}", flush=True)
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
                r["arm"] = f"d6_{name}_{'supp' if suppress else 'norm'}"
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
    write_json(OUT / "closedloop" / f"transformer_seed{seed}_{split}.json", out)
    write_csv(OUT / "closedloop" / f"transformer_seed{seed}_{split}.csv", out)
    return out
