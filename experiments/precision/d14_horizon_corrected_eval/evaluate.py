"""Part B — Corrected-horizon evaluation on D12 val panel."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d3_d_only_m111_sft.dataset import traj_rows
from experiments.precision.d12_full_history_transformer.train import load_d12_m111
from experiments.precision.d14_horizon_corrected_eval.io_util import write_csv, write_json
from experiments.precision.d14_horizon_corrected_eval.paths import (
    ARMS,
    CORRECTED_HORIZON,
    D12_HORIZON,
    D12_OUT,
    OUT,
    RHO,
    SEEDS,
)
from experiments.precision.d14_horizon_corrected_eval.rollout import (
    rollout_oracle,
    rollout_student,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env


def val_panel() -> list[dict]:
    return traj_rows(RHO, "val")


def evaluate_oracles() -> list[dict]:
    existing = OUT / "ORACLE_BASELINES.json"
    if existing.is_file():
        rows = json.loads(existing.read_text(encoding="utf-8"))
        if len(rows) >= 18:  # 9 ICs × 2 arms
            print("[D14] reusing ORACLE_BASELINES.json", flush=True)
            return rows

    path_map = load_ic_path_map()
    rows = val_panel()
    codec = M111Codec.load(rho=RHO)
    env = make_env()
    out = []
    for i, row in enumerate(rows):
        tid = row["traj_id"]
        fam = str(row.get("family") or "OTHER")
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D14 Oracle {i+1}/{len(rows)}] {tid}", flush=True)
        for arm in ("raw_oracle", "encoded_rho_0.45"):
            r = rollout_oracle(
                env, traj_id=tid, blob=blob, family=fam, arm=arm, codec=codec
            )
            out.append(r)
            print(
                f"  {arm} SN={r['SUCCESS_NEW']} steps={r['n_actions']} "
                f">800={r['exceeds_d12_horizon']}",
                flush=True,
            )
    write_json(OUT / "ORACLE_BASELINES.json", out)
    write_csv(OUT / "ORACLE_BASELINES.csv", out)
    return out


def _done_key(seed: int, model: str, traj_id: str) -> str:
    return f"{seed}|{model}|{traj_id}"


def evaluate_students(*, horizon: int = CORRECTED_HORIZON) -> list[dict]:
    path_map = load_ic_path_map()
    rows = val_panel()
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()

    out_path = OUT / "CORRECTED_AUTONOMOUS_RESULTS.json"
    out: list[dict] = []
    done: set[str] = set()
    if out_path.is_file():
        out = json.loads(out_path.read_text(encoding="utf-8"))
        for r in out:
            done.add(_done_key(int(r["seed"]), str(r["model"]), str(r["traj_id"])))
        print(f"[D14] resume students: {len(done)} already done", flush=True)

    def _flush():
        write_json(out_path, out)
        write_csv(OUT / "CORRECTED_AUTONOMOUS_RESULTS.csv", out)

    for seed in SEEDS:
        for label, max_pos in ARMS:
            pending = [
                row
                for row in rows
                if _done_key(seed, label, row["traj_id"]) not in done
            ]
            if not pending:
                continue
            ckpt = D12_OUT / "checkpoints" / f"seed_{seed}" / label / "checkpoint_best.pt"
            if not ckpt.is_file():
                print(f"[D14] MISSING {ckpt}", flush=True)
                continue
            model, book = load_d12_m111(ckpt, device, max_pos=max_pos)
            model.eval()
            print(
                f"[D14 Student] seed={seed} {label} H={horizon} pending={len(pending)} "
                f"device={device}",
                flush=True,
            )
            for row in pending:
                tid = row["traj_id"]
                fam = str(row.get("family") or "OTHER")
                blob = pickle.loads(Path(path_map[tid]).read_bytes())
                r = rollout_student(
                    env,
                    traj_id=tid,
                    blob=blob,
                    model=model,
                    book=book,
                    device=device,
                    max_pos=max_pos,
                    max_steps=horizon,
                )
                r["seed"] = seed
                r["model"] = label
                r["family"] = fam
                r["ckpt"] = str(ckpt).replace("\\", "/")
                r["arm"] = f"d12_{label}_H{horizon}"
                out.append(r)
                done.add(_done_key(seed, label, tid))
                _flush()
                print(
                    f"  {tid[:40]} SN={r['SUCCESS_NEW']} cat={r['termination_category']} "
                    f"steps={r['n_actions']} hand={r['first_HANDOFF_prediction_t']}",
                    flush=True,
                )
    _flush()
    return out


def reproduce_d12_horizon_spotcheck() -> dict[str, Any]:
    """Re-run one seed/arm at H=800 to confirm protocol match."""
    existing = OUT / "D12_HORIZON_REPRODUCE_SPOTCHECK.json"
    if existing.is_file():
        spot = json.loads(existing.read_text(encoding="utf-8"))
        if spot.get("all_status_match") is not None:
            print("[D14] reusing D12_HORIZON_REPRODUCE_SPOTCHECK.json", flush=True)
            return spot

    path_map = load_ic_path_map()
    rows = val_panel()
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()
    seed = 20
    label, max_pos = ARMS[0]
    ckpt = D12_OUT / "checkpoints" / f"seed_{seed}" / label / "checkpoint_best.pt"
    model, book = load_d12_m111(ckpt, device, max_pos=max_pos)
    model.eval()
    out_rows = []
    for row in rows:
        tid = row["traj_id"]
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        r = rollout_student(
            env,
            traj_id=tid,
            blob=blob,
            model=model,
            book=book,
            device=device,
            max_pos=max_pos,
            max_steps=D12_HORIZON,
        )
        out_rows.append(
            {
                "traj_id": tid,
                "status": r["terminal_reason"],
                "n_actions": r["n_actions"],
                "SUCCESS_NEW": r["SUCCESS_NEW"],
                "ever_geom_ready": r["ever_geom_ready"],
            }
        )
    d12 = json.loads((D12_OUT / "closedloop" / "seed20_val.json").read_text(encoding="utf-8"))
    d12_norm = {
        r["traj_id"]: r
        for r in d12
        if r.get("model") == label and not r.get("suppress_handoff")
    }
    matches = []
    for r in out_rows:
        ref = d12_norm.get(r["traj_id"]) or {}
        matches.append(
            {
                "traj_id": r["traj_id"],
                "status_match": r["status"] == ref.get("status"),
                "steps_match": r["n_actions"] == ref.get("n_actions"),
                "sn_match": r["SUCCESS_NEW"] == int(ref.get("autonomous_SUCCESS_NEW") or 0),
                "d14_status": r["status"],
                "d12_status": ref.get("status"),
                "d14_steps": r["n_actions"],
                "d12_steps": ref.get("n_actions"),
            }
        )
    summary = {
        "seed": seed,
        "model": label,
        "horizon": D12_HORIZON,
        "n": len(matches),
        "all_status_match": all(m["status_match"] for m in matches),
        "all_steps_match": all(m["steps_match"] for m in matches),
        "all_sn_match": all(m["sn_match"] for m in matches),
        "rows": matches,
    }
    write_json(OUT / "D12_HORIZON_REPRODUCE_SPOTCHECK.json", summary)
    return summary
