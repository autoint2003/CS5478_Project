"""Closed-loop D2_D_ONLY_EVAL_v1 for D4 A/B (+ reuse D3 oracle rho=0.45 if present)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import torch

from experiments.precision.d3_d_only_m111_sft.closedloop import (
    eval_oracle_arm,
    load_ic_path_map,
    rollout_transformer,
)
from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d4_d_only_transition_sampling.io_util import write_csv, write_json
from experiments.precision.d4_d_only_transition_sampling.paths import D3_OUT, OUT, RHO
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from models.m111_checkpoint import load_m111


def evaluate_oracles(split: str) -> list[dict]:
    """Prefer copying D3 oracle results for identical protocol; else re-run."""
    cached = D3_OUT / "closedloop" / f"oracle_{split}.json"
    if cached.is_file():
        rows = json.loads(cached.read_text(encoding="utf-8"))
        # Keep raw + encoded 0.45 only for D4 primary comparison
        out = [r for r in rows if r["arm"] in ("raw_oracle", "encoded_rho_0.45")]
        write_json(OUT / "closedloop" / f"oracle_{split}.json", out)
        write_csv(OUT / "closedloop" / f"oracle_{split}.csv", out)
        print(f"[D4] reused D3 oracle_{split} ({len(out)} rows)", flush=True)
        return out

    path_map = load_ic_path_map()
    # Ensure IC map exists under D3; fallback via D2
    if not path_map:
        raise RuntimeError("IC_PATH_MAP missing; run D3 validate or copy map")
    rows = traj_rows(RHO, split)
    codec = M111Codec.load()
    env = make_env()
    out = []
    for i, row in enumerate(rows):
        blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
        print(f"[CL-oracle {split} {i+1}/{len(rows)}] {row['traj_id']}", flush=True)
        for arm in ("raw_oracle", "encoded_rho_0.45"):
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
            print(f"  {arm} NEW={r['SUCCESS_NEW']} steps={r['n_actions']}", flush=True)
    write_json(OUT / "closedloop" / f"oracle_{split}.json", out)
    write_csv(OUT / "closedloop" / f"oracle_{split}.csv", out)
    return out


def evaluate_transformers(split: str, seed: int) -> list[dict]:
    path_map = load_ic_path_map()
    rows = traj_rows(RHO, split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()
    out = []
    models = (
        ("A_uniform", OUT / "checkpoints" / f"seed_{seed}" / "A_uniform" / "checkpoint_best.pt"),
        ("B_transition", OUT / "checkpoints" / f"seed_{seed}" / "B_transition" / "checkpoint_best.pt"),
    )
    for name, ckpt in models:
        model, book, _ = load_m111(ckpt, device)
        live = float(model.res_cap)
        if abs(live - RHO) > 1e-6:
            raise RuntimeError(f"{name} res_cap={live} != {RHO}")
        print(f"[CL-tf {split} seed={seed} {name}] res_cap={live}", flush=True)
        for row in rows:
            blob = pickle.loads(Path(path_map[row["traj_id"]]).read_bytes())
            r = rollout_transformer(
                env,
                traj_id=row["traj_id"],
                blob=blob,
                model=model,
                book=book,
                rho=RHO,
                device=device,
            )
            # Rename arm for D4 clarity
            r["arm"] = f"d4_{name}"
            r["family"] = row.get("family")
            r["split"] = split
            r["seed"] = seed
            r["model"] = name
            out.append(r)
            print(
                f"  {row['traj_id'][:40]} NEW={r['SUCCESS_NEW']} status={r['status']} "
                f"steps={r['n_actions']} theta={r['dtheta_deg']}",
                flush=True,
            )
    write_json(OUT / "closedloop" / f"transformer_seed{seed}_{split}.json", out)
    write_csv(OUT / "closedloop" / f"transformer_seed{seed}_{split}.csv", out)
    return out
