"""D21 Part B/C/D: train structured orientation MLPs (clean SFT only), seeds 20/21/22.

to_UP: reference-conditioned net.  return_DOWN: Arm B (latched refs) and Arm A (no latched refs), matched
initialisation (shared-input first-layer columns + all deeper layers copied from Arm B), identical shared
mini-batch index sequence per seed (same data exposure), identical optimiser schedule.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from experiments.precision.d21_structured_orientation.common import (
    D21_CKPT,
    D21_TMP,
    FEAT_CLIP,
    SEEDS,
    FeedbackMLP,
    design_matrix,
    input_names,
    n_params,
    save_ckpt,
    write_json,
)

LR, BATCH, UPDATES = 1e-3, 256, 6000  # D20 schedule, unchanged
SD_FLOOR = 1e-3


def load_dataset() -> dict:
    return torch.load(D21_TMP / "d21_dataset.pt", weights_only=False)


def select(data: dict, submode: int, split: int) -> np.ndarray:
    return np.where((data["submode"] == submode) & (data["split"] == split))[0]


def rows_at(data: dict, idx: np.ndarray) -> dict:
    return {k: data[k][idx] for k in ("phys", "state", "refs", "y")}


def fit_norm(m: FeedbackMLP, x: np.ndarray, y: np.ndarray) -> None:
    m.x_mu.copy_(torch.as_tensor(x.mean(0)))
    m.x_sd.copy_(torch.as_tensor(np.maximum(x.std(0), SD_FLOOR)))
    m.y_mu.copy_(torch.as_tensor(y.mean(0)))
    # one shared target scale (largest channel std): loss weights the channels in physical action units
    m.y_sd.copy_(torch.as_tensor(np.full(y.shape[1], max(float(y.std(0).max()), 1e-6), np.float32)))


def train_one(m: FeedbackMLP, x: np.ndarray, y: np.ndarray, batches: np.ndarray, log: list) -> None:
    xt = m.normalise_x(torch.as_tensor(x))
    yt = (torch.as_tensor(y) - m.y_mu) / m.y_sd
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    m.train()
    for u in range(UPDATES):
        idx = torch.as_tensor(batches[u])
        loss = torch.mean((m.forward_norm(xt[idx]) - yt[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (u + 1) % 1000 == 0:
            log.append({"update": u + 1, "train_batch_mse_norm": float(loss)})
    m.eval()


def main() -> None:
    D = load_dataset()
    data = D["data"]
    out: dict = {}
    for sub, sname in ((0, "to_UP"), (1, "return_DOWN")):
        tr_idx = select(data, sub, 0)
        va_idx = select(data, sub, 1)
        tr, va = rows_at(data, tr_idx), rows_at(data, va_idx)
        n = len(tr_idx)
        arms = ("ref",) if sname == "to_UP" else ("ref", "noref")
        for seed in SEEDS:
            t0 = time.time()
            rng = np.random.default_rng(seed)
            batches = np.stack([rng.integers(0, n, BATCH) for _ in range(UPDATES)])
            models = {}
            for arm in arms:
                x = design_matrix(tr, arm)
                torch.manual_seed(seed)
                m = FeedbackMLP(x.shape[1], 3)
                models[arm] = m
            if "noref" in models:  # matched init
                mb, ma = models["ref"], models["noref"]
                dA = ma.net[0].in_features
                with torch.no_grad():
                    ma.net[0].weight.copy_(mb.net[0].weight[:, :dA])
                    ma.net[0].bias.copy_(mb.net[0].bias)
                    for li in (2, 4):
                        ma.net[li].weight.copy_(mb.net[li].weight)
                        ma.net[li].bias.copy_(mb.net[li].bias)
            for arm, m in models.items():
                x = design_matrix(tr, arm)
                fit_norm(m, x, tr["y"])
                log: list = []
                train_one(m, x, tr["y"], batches, log)
                xv = design_matrix(va, arm)
                val_mse_report_only = float(np.mean((m.predict(xv) - va["y"]) ** 2))
                meta = {"submode": sname, "arm": arm, "seed": seed, "updates": UPDATES, "batch": BATCH, "lr": LR,
                        "n_train_steps": n, "input_names": input_names(arm), "output": "a[3:6] raw expert",
                        "feat_clip": FEAT_CLIP}
                save_ckpt(D21_CKPT / f"{sname}_{arm}_seed{seed}.pt", m, meta)
                out[f"{sname}/{arm}/{seed}"] = {"params": n_params(m), "d_in": x.shape[1], "train_log": log,
                                                "val_mse_report_only": val_mse_report_only,
                                                "wall_s": time.time() - t0}
                print(sname, arm, seed, "params", n_params(m), "last batch mse", log[-1]["train_batch_mse_norm"],
                      "val mse (report only)", val_mse_report_only, flush=True)
    write_json(D21_TMP / "train_log.json", out)


if __name__ == "__main__":
    main()
