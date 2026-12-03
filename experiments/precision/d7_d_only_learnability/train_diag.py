"""In-sample overfit + trajectory memorization trainers (no val selection)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d7_d_only_learnability.io_util import write_json
from experiments.precision.d7_d_only_learnability.metrics import annotate_raw_phases, evaluate_samples
from experiments.precision.d7_d_only_learnability.paths import (
    D2_OUT,
    MANIFEST_045,
    MEMORIZE_BATCH,
    MEMORIZE_LR,
    MEMORIZE_UPDATES,
    OUT,
    OVERFIT_BATCH,
    OVERFIT_LR,
    OVERFIT_RESID_MSE_GATE,
    OVERFIT_TOKEN_ACC_GATE,
    OVERFIT_UPDATES,
    RHO,
    SEED,
)
from models.m111_checkpoint import build_m111, load_m111_book, save_m111
from training.m111_dataset import collate_m111
from training.m111_sft import supervised_loss_m111


def assert_res_cap(model, label: str) -> None:
    if abs(float(model.res_cap) - RHO) > 1e-12:
        raise RuntimeError(f"{label}: res_cap={model.res_cap} != {RHO}")


def _traj_lookup() -> dict[str, dict]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    return {r["traj_id"]: r for r in man["trajectories"] if r["split"] == "train"}


def train_fixed(
    samples: list[dict],
    *,
    out_dir: Path,
    n_updates: int,
    lr: float,
    batch: int,
    label: str,
    log_every: int = 100,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    book, _, _ = load_m111_book()
    model = build_m111(book, device, rho=RHO)
    assert_res_cap(model, label)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(SEED)

    lookup = _traj_lookup()
    annotate_raw_phases(samples, D2_OUT, lookup)

    history = []
    n = len(samples)
    update = 0
    while update < n_updates:
        model.train()
        order = rng.permutation(n)
        for start in range(0, n, batch):
            if update >= n_updates:
                break
            idxs = order[start : start + batch]
            chunk = [samples[int(i)] for i in idxs]
            obs, prev, tokens, residuals, mask, weight = collate_m111(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss, tok_l, res_l = supervised_loss_m111(model, obs, prev, tokens, residuals, weight, mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{label} non-finite loss at update {update}")
            loss.backward()
            opt.step()
            assert_res_cap(model, f"{label}_u{update}")
            update += 1
            if update % log_every == 0 or update == 1 or update == n_updates:
                metrics = evaluate_samples(model, book, samples, device, rho=RHO, batch=batch)
                row = {
                    "update": update,
                    "train_loss": float(loss.detach()),
                    "token_ce": float(tok_l.detach()),
                    "resid_mse_batch": float(res_l.detach()),
                    **{k: metrics[k] for k in (
                        "token_acc",
                        "resid_mse",
                        "mean_wlinf_vs_encoded",
                        "mean_wlinf_vs_raw",
                        "mean_mae_vs_encoded",
                        "handoff_fp_rate",
                        "dir_acc_vz_wx",
                    )},
                    "live_res_cap": float(model.res_cap),
                }
                history.append(row)
                print(
                    f"[D7 {label}] u={update}/{n_updates} loss={row['train_loss']:.5f} "
                    f"acc={row['token_acc']:.4f} resid={row['resid_mse']:.5f} "
                    f"wlinf_enc={row['mean_wlinf_vs_encoded']}",
                    flush=True,
                )

    final = evaluate_samples(model, book, samples, device, rho=RHO, batch=batch)
    ckpt = out_dir / "checkpoint_last.pt"
    save_m111(ckpt, model, book, epoch=update, rho=RHO, extra={"label": label, "updates": update})
    # Also save as best=last (in-sample; no val selection)
    save_m111(
        out_dir / "checkpoint_best.pt",
        model,
        book,
        epoch=update,
        rho=RHO,
        extra={"label": label, "updates": update, "selection": "last_in_sample"},
    )
    payload = {
        "label": label,
        "n_samples": n,
        "n_updates": update,
        "lr": lr,
        "batch": batch,
        "seed": SEED,
        "history": history,
        "final_metrics": final,
        "checkpoint": str(ckpt).replace("\\", "/"),
        "live_res_cap": float(model.res_cap),
    }
    write_json(out_dir / "train_result.json", payload)
    return payload


def run_overfit(samples: list[dict]) -> dict[str, Any]:
    out = OUT / "overfit"
    res = train_fixed(
        samples,
        out_dir=out,
        n_updates=OVERFIT_UPDATES,
        lr=OVERFIT_LR,
        batch=OVERFIT_BATCH,
        label="fixed_minibatch_overfit",
        log_every=200,
    )
    final = res["final_metrics"]
    passed = (
        float(final.get("token_acc") or 0) >= OVERFIT_TOKEN_ACC_GATE
        and float(final.get("resid_mse") or 9) <= OVERFIT_RESID_MSE_GATE
    )
    res["gate"] = {
        "passed": passed,
        "token_acc": final.get("token_acc"),
        "resid_mse": final.get("resid_mse"),
        "token_acc_gate": OVERFIT_TOKEN_ACC_GATE,
        "resid_mse_gate": OVERFIT_RESID_MSE_GATE,
    }
    write_json(out / "OVERFIT_SUMMARY.json", res["gate"] | {"final_metrics": final, "n_updates": res["n_updates"]})
    write_json(OUT / "FIXED_MINIBATCH_OVERFIT.json", res)
    return res


def run_memorize(samples: list[dict]) -> dict[str, Any]:
    out = OUT / "memorize"
    res = train_fixed(
        samples,
        out_dir=out,
        n_updates=MEMORIZE_UPDATES,
        lr=MEMORIZE_LR,
        batch=MEMORIZE_BATCH,
        label="full_traj_memorize",
        log_every=500,
    )
    write_json(OUT / "FULL_TRAJ_MEMORIZATION.json", res)
    return res
