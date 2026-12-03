"""D20 Part B/C: train Motion / Absolute-Grip / Incremental-Grip MLPs (clean SFT only), seeds 20/21/22."""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from experiments.precision.d20_structured_feedback.common import (
    D20_CKPT, D_GRIP, D_MOT, SEEDS, FeedbackMLP, build_xy, load_clean, n_params, save_ckpt, stack_split,
)

LR, BATCH, UPDATES = 1e-3, 256, 6000  # fixed a priori; identical for all three nets


def _fit_norm(m: FeedbackMLP, x: np.ndarray, y: np.ndarray) -> None:
    mu, sd = x.mean(0), x.std(0)
    m.x_mu.copy_(torch.as_tensor(mu)); m.x_sd.copy_(torch.as_tensor(np.maximum(sd, 1e-6)))
    ym, ys = y.mean(0), y.std(0)
    m.y_mu.copy_(torch.as_tensor(ym)); m.y_sd.copy_(torch.as_tensor(np.maximum(ys, 1e-6)))


def _train(m: FeedbackMLP, x: np.ndarray, y: np.ndarray, batches: np.ndarray, log: list) -> None:
    xt = m.normalise_x(torch.as_tensor(x))
    yt = (torch.as_tensor(y) - m.y_mu) / m.y_sd
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    m.train()
    for u in range(UPDATES):
        idx = torch.as_tensor(batches[u])
        loss = torch.mean((m.forward_norm(xt[idx]) - yt[idx]) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
        if (u + 1) % 1000 == 0:
            log.append({"update": u + 1, "train_batch_mse_norm": float(loss)})
    m.eval()


def main() -> None:
    clean = load_clean()
    tr = build_xy(stack_split(clean, "train"))
    va = build_xy(stack_split(clean, "val"))
    n = len(tr["x_mot"])
    out = {}
    for seed in SEEDS:
        t0 = time.time()
        rng = np.random.default_rng(seed)
        batches = np.stack([rng.integers(0, n, BATCH) for _ in range(UPDATES)])  # shared by all three nets
        torch.manual_seed(seed)
        m_mot = FeedbackMLP(D_MOT, 3)
        torch.manual_seed(seed)
        m_abs = FeedbackMLP(D_GRIP, 1)
        torch.manual_seed(seed)
        m_inc = FeedbackMLP(D_GRIP, 1)
        assert all(torch.equal(a, b) for a, b in zip(m_abs.net.state_dict().values(), m_inc.net.state_dict().values()))
        assert n_params(m_abs) == n_params(m_inc)
        _fit_norm(m_mot, tr["x_mot"], tr["y_mot"])
        _fit_norm(m_abs, tr["x_grip"], tr["y_abs"])
        _fit_norm(m_inc, tr["x_grip"], tr["y_inc"])
        logs = {"motion": [], "abs": [], "inc": []}
        _train(m_mot, tr["x_mot"], tr["y_mot"], batches, logs["motion"])
        _train(m_abs, tr["x_grip"], tr["y_abs"], batches, logs["abs"])
        _train(m_inc, tr["x_grip"], tr["y_inc"], batches, logs["inc"])
        meta = {"seed": seed, "updates": UPDATES, "batch": BATCH, "lr": LR, "n_train_steps": n}
        for nm, m in (("motion", m_mot), ("abs", m_abs), ("inc", m_inc)):
            save_ckpt(D20_CKPT / f"{nm}_seed{seed}.pt", m, {**meta, "net": nm})
        # report-only (not used for any selection)
        vm = np.mean((m_mot.predict(va["x_mot"]) - va["y_mot"]) ** 2)
        out[seed] = {"params": {"motion": n_params(m_mot), "abs": n_params(m_abs), "inc": n_params(m_inc)},
                     "train_log": logs, "val_mse_motion_report_only": float(vm),
                     "wall_s": time.time() - t0}
        print(seed, out[seed]["params"], {k: v[-1]["train_batch_mse_norm"] for k, v in logs.items()},
              "wall %.1fs" % out[seed]["wall_s"], flush=True)
    import json
    (D20_CKPT.parent / "_tmp").mkdir(parents=True, exist_ok=True)
    (D20_CKPT.parent / "_tmp" / "train_log.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
