"""D23 Part H training: R2 (all 39 inputs) and R3 (no support-side input) on production-aligned return_DOWN segments.

Identical to D21 return_DOWN training in everything except data and input normalisation: structured MLP 64-64 SiLU,
continuous 3-D rotation output, 6000 updates, batch 256, lr 1e-3, seeds 20/21/22, shared minibatch sequence, matched
first-layer initialisation for the shared columns. Categorical indicators (stage, brake latch, variant, support side,
axis sign) are NOT z-scored (mu=0, sd=1) so an unseen indicator can never be divided by a tiny standard deviation.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d21_structured_orientation.common import FeedbackMLP, n_params, save_ckpt  # noqa: E402
from experiments.precision.d21_structured_orientation.train import BATCH, LR, SD_FLOOR, UPDATES  # noqa: E402
from experiments.precision.d23_production_aligned.paths import D23_CKPT, D23_TMP  # noqa: E402
from experiments.precision.d23_production_aligned.partfg import CAT_DIMS, I_SIDE  # noqa: E402

COLS = {"r2": list(range(39)), "r3": [i for i in range(39) if i not in I_SIDE]}


def train_rows(data: dict, include_rolled_back: bool = False):
    segs = [s for s in data["segs"] if s["split"] == "train" and s["eligible"] and len(s["x"])
            and (s["committed"] or include_rolled_back)]
    X = np.concatenate([s["x"] for s in segs]).astype(np.float32)
    Y = np.concatenate([s["y"] for s in segs]).astype(np.float32)
    return X, Y, segs


def fit_norm(m: FeedbackMLP, x: np.ndarray, y: np.ndarray, cols: list[int]) -> None:
    mu = x.mean(0)
    sd = np.maximum(x.std(0), SD_FLOOR)
    cat = [j for j, c in enumerate(cols) if c in CAT_DIMS]
    mu[cat], sd[cat] = 0.0, 1.0
    m.x_mu.copy_(torch.as_tensor(mu))
    m.x_sd.copy_(torch.as_tensor(sd))
    m.y_mu.copy_(torch.as_tensor(y.mean(0)))
    m.y_sd.copy_(torch.as_tensor(np.full(y.shape[1], max(float(y.std(0).max()), 1e-6), np.float32)))


def train_one(m, x, y, batches):
    xt = m.normalise_x(torch.as_tensor(x))
    yt = (torch.as_tensor(y) - m.y_mu) / m.y_sd
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    m.train()
    last = None
    for u in range(UPDATES):
        idx = torch.as_tensor(batches[u])
        loss = torch.mean((m.forward_norm(xt[idx]) - yt[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss)
    m.eval()
    return last


def main() -> dict:
    data = pickle.loads((D23_TMP / "rd_dataset.pkl").read_bytes())
    X, Y, segs = train_rows(data)
    n = len(X)
    out = {"n_train_steps": int(n), "n_train_segments": len(segs), "n_donors": len({s["donor"] for s in segs})}
    for seed in (20, 21, 22):
        t0 = time.time()
        rng = np.random.default_rng(seed)
        batches = np.stack([rng.integers(0, n, BATCH) for _ in range(UPDATES)])
        nets = {}
        for arm in ("r2", "r3"):
            torch.manual_seed(seed)
            nets[arm] = FeedbackMLP(len(COLS[arm]), 3)
        # matched init: R3 copies R2's first-layer columns for the shared inputs and all deeper layers
        with torch.no_grad():
            a, b = nets["r2"], nets["r3"]
            b.net[0].weight.copy_(a.net[0].weight[:, COLS["r3"]])
            b.net[0].bias.copy_(a.net[0].bias)
            for li in (2, 4):
                b.net[li].weight.copy_(a.net[li].weight)
                b.net[li].bias.copy_(a.net[li].bias)
        for arm, m in nets.items():
            x = X[:, COLS[arm]]
            fit_norm(m, x, Y, COLS[arm])
            last = train_one(m, x, Y, batches)
            meta = {"submode": "return_DOWN", "arm": arm, "seed": seed, "updates": UPDATES, "batch": BATCH, "lr": LR,
                    "n_train_steps": int(n), "cols": COLS[arm], "cat_dims": [c for c in CAT_DIMS if c in COLS[arm]],
                    "data": "production-aligned committed return_DOWN segments of D21 training donors (live support-side hints)"}
            save_ckpt(D23_CKPT / f"return_DOWN_{arm}_seed{seed}.pt", m, meta)
            out[f"{arm}_seed{seed}"] = {"params": n_params(m), "last_batch_mse_norm": last, "wall_s": time.time() - t0}
            print(arm, seed, out[f"{arm}_seed{seed}"], flush=True)
    return out


if __name__ == "__main__":
    import json
    r = main()
    (D23_TMP / "train_log.json").write_text(json.dumps(r, indent=1))
