"""D24 Part E: adaptive to_UP coverage audit, matched retraining (T1) and structured geometric controller (T2).

Data: production-aligned *committed* adaptive to_UP segments of the D21 training donors (Raw Oracle runs, 39-D lock-step
shadow features, target = raw production a[3:6]).  Validation donors are never used for fitting or model selection.

T0 : frozen D21 adaptive to_UP rotation MLP (trained on the D21 mixed to_UP data; not retrained here).
T1 : D21 vector-output architecture (39 -> 64 -> 64 -> 3, SiLU) retrained on the adaptive-only data, D21 schedule
     (6000 Adam updates, batch 256, lr 1e-3), categorical indicators not z-scored.
T2 : structured controller built from the verified exact decomposition  a = clip(R_des^T P_u(rate_mem * d_hat)) * st_rot:
         learned     : d_hat(u, hand_x) = normalise(MLP_6->64->64->3(z-scored u, hand_x))   (unit world-frame direction)
         analytic    : st_rot stage gate, rate_mem scalar magnitude (persistent controller state), R_des^T frame map,
                       roll projection P_u, clip  -- all read from the observable / persistent features, never from an
                       expert action; the expert action is used only as the regression target.
     Same schedule and the same shared mini-batch index sequence per seed as T1.
"""

from __future__ import annotations

import json
import pickle
import time

import numpy as np
import torch
from torch import nn

from experiments.precision.d21_structured_orientation.common import FeedbackMLP, n_params, save_ckpt, load_ckpt
from experiments.precision.d21_structured_orientation.train import BATCH, LR, SD_FLOOR, UPDATES
from experiments.precision.d23_production_aligned.partfg import CAT_DIMS
from experiments.precision.d24_adaptive_to_up import audit24 as A
from experiments.precision.d24_adaptive_to_up.paths import D24_CKPT, D24_TMP

SEEDS = (20, 21, 22)


# ------------------------------------------------------------------------------------------------ data
def build_data() -> dict:
    segs = []
    for p in sorted(A.RUNS.glob("O_s0_*.pkl")):
        r = A.load_run(p)
        if not r:
            continue
        for s in A.segments(r):
            if s["kind"] != "committed" or not s["ok"]:
                continue
            br = [A.analytic_rot(x)[1] for x in s["x"]]
            segs.append({"split": r["split"], "donor": r["donor"], "traj": r["traj_id"], "x": np.asarray(s["x"], np.float32),
                         "y": np.asarray(s["y"], np.float32), "branch": br, "ang": np.asarray(s["ang"], np.float32)})
    return {"segs": segs}


def get_data() -> dict:
    f = D24_TMP / "up_dataset.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    d = build_data()
    f.write_bytes(pickle.dumps(d))
    return d


def rows(data: dict, split: str):
    S = [s for s in data["segs"] if s["split"] == split]
    X = np.concatenate([s["x"] for s in S]).astype(np.float32)
    Y = np.concatenate([s["y"] for s in S]).astype(np.float32)
    br = np.asarray([b for s in S for b in s["branch"]])
    # position inside the segment (terminal rows = last 40 rows before the segment ends, incl. the 8 settle rows)
    pos_from_end = np.concatenate([np.arange(len(s["x"]))[::-1] for s in S])
    seg_id = np.concatenate([np.full(len(s["x"]), i) for i, s in enumerate(S)])
    donor = np.asarray([s["donor"] for s in S for _ in range(len(s["x"]))])
    return X, Y, br, pos_from_end, seg_id, donor


def coverage(data: dict) -> dict:
    out: dict = {}
    for split in ("train", "val"):
        S = [s for s in data["segs"] if s["split"] == split]
        bc: dict[str, int] = {}
        for s in S:
            for b in s["branch"]:
                bc[b] = bc.get(b, 0) + 1
        dn: dict[str, dict] = {}
        for s in S:
            d = dn.setdefault(s["donor"], {"episodes": 0, "rows": 0})
            d["episodes"] += 1
            d["rows"] += len(s["x"])
        X = np.concatenate([s["x"] for s in S])
        ang0 = [float(s["ang"][0]) for s in S]
        out[split] = {"episodes": len(S), "donors": len(dn), "rows": int(len(X)), "rows_by_branch": bc,
                      "rows_per_donor": dn, "start_angle_deg_min_max": [min(ang0), max(ang0)],
                      "rate_mem_range": [float(X[:, 27].min()), float(X[:, 27].max())],
                      "variant_onehot_adaptive_only": bool(np.all(X[:, 30] == 1) and np.all(X[:, 28:30] == 0)),
                      "support_side_none_only": bool(np.all(X[:, 33] == 1))}
    out["donor_overlap_train_val"] = sorted(set(out["train"]["rows_per_donor"]) & set(out["val"]["rows_per_donor"]))
    out["unsupported_variants_not_trained"] = ["to_UP_fixed (L/R support hint, different law)", "return_* variants"]
    return out


# ------------------------------------------------------------------------------------------------ models
class T2Net(nn.Module):
    """Structured controller: learned unit direction d_hat(u, hand_x); analytic magnitude / frame / gate."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3))
        self.register_buffer("mu", torch.zeros(6))
        self.register_buffer("sd", torch.ones(6))
        # D23 gate interface: no constant-dim domain pins for this model (inputs are two unit vectors)
        self.register_buffer("x_mu", torch.zeros(1, 39))
        self.register_buffer("x_sd", torch.ones(1, 39))

    def direction(self, X: torch.Tensor) -> torch.Tensor:
        z = torch.clamp((X[:, 0:6] - self.mu) / self.sd, -10.0, 10.0)
        d = self.net(z)
        return d / torch.clamp(torch.linalg.norm(d, dim=1, keepdim=True), min=1e-6)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        d = self.direction(X)
        u = X[:, 0:3] / torch.clamp(torch.linalg.norm(X[:, 0:3], dim=1, keepdim=True), min=1e-9)
        ow = d * X[:, 27:28]                                           # analytic magnitude (rate_mem)
        ow = ow - torch.sum(ow * u, dim=1, keepdim=True) * u          # analytic roll projection P_u
        Rd = X[:, 6:15].reshape(-1, 3, 3)
        a = torch.einsum("bji,bj->bi", Rd, ow)                         # analytic frame map R_des^T
        a = a * (X[:, 23:24] > 0.5).float()                            # analytic stage gate (rotation stage / settle)
        return torch.clamp(a, -1.0, 1.0)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(torch.as_tensor(np.asarray(x, np.float32))).numpy()


def save_t2(path, m: T2Net, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": m.state_dict(), "meta": meta}, path)


def load_t(kind: str, seed: int):
    if kind == "t1":
        return load_ckpt(D24_CKPT / f"to_UP_adaptive_t1_seed{seed}.pt")[0]
    b = torch.load(D24_CKPT / f"to_UP_adaptive_t2_seed{seed}.pt", weights_only=False)
    m = T2Net()
    m.load_state_dict(b["state"])
    m.eval()
    return m


def t0_model(seed: int):
    from experiments.precision.d21_structured_orientation.common import D21_CKPT

    return load_ckpt(D21_CKPT / f"to_UP_ref_seed{seed}.pt")[0]


# ------------------------------------------------------------------------------------------------ training
def _fit_norm_t1(m: FeedbackMLP, x: np.ndarray, y: np.ndarray) -> None:
    mu, sd = x.mean(0), np.maximum(x.std(0), SD_FLOOR)
    mu[list(CAT_DIMS)], sd[list(CAT_DIMS)] = 0.0, 1.0
    m.x_mu.copy_(torch.as_tensor(mu))
    m.x_sd.copy_(torch.as_tensor(sd))
    m.y_mu.copy_(torch.as_tensor(y.mean(0)))
    m.y_sd.copy_(torch.as_tensor(np.full(y.shape[1], max(float(y.std(0).max()), 1e-6), np.float32)))


def train_t1(X, Y, batches, seed):
    torch.manual_seed(seed)
    m = FeedbackMLP(X.shape[1], 3)
    _fit_norm_t1(m, X, Y)
    xt = m.normalise_x(torch.as_tensor(X))
    yt = (torch.as_tensor(Y) - m.y_mu) / m.y_sd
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
    return m, last


def train_t2(X, Y, batches, seed):
    torch.manual_seed(seed)
    m = T2Net()
    Xt = torch.as_tensor(X)
    m.mu.copy_(Xt[:, 0:6].mean(0))
    m.sd.copy_(torch.clamp(Xt[:, 0:6].std(0), min=SD_FLOOR))
    ysc = max(float(Y.std(0).max()), 1e-6)
    Yt = torch.as_tensor(Y) / ysc
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    m.train()
    last = None
    for u in range(UPDATES):
        idx = torch.as_tensor(batches[u])
        loss = torch.mean((m(Xt[idx]) / ysc - Yt[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss)
    m.eval()
    return m, last


# ------------------------------------------------------------------------------------------------ offline metrics
def offline_metrics(pred: np.ndarray, Y: np.ndarray, br: np.ndarray, pos: np.ndarray, X: np.ndarray) -> dict:
    e = pred.astype(np.float64) - Y.astype(np.float64)
    nY = np.linalg.norm(Y, axis=1)
    dY = np.where(nY[:, None] > 1e-9, Y / np.maximum(nY[:, None], 1e-12), 0.0)
    al = np.sum(e * dY, axis=1)
    off = np.linalg.norm(e - al[:, None] * dY, axis=1)
    mg = np.linalg.norm(pred, axis=1) - nY
    act = nY > 1e-9

    def sub(mask):
        if not mask.any():
            return None
        return {"n": int(mask.sum()), "rmse": float(np.sqrt(np.mean(e[mask] ** 2))), "max_abs": float(np.abs(e[mask]).max()),
                "along_rms": float(np.sqrt(np.mean(al[mask] ** 2))), "off_rms": float(np.sqrt(np.mean(off[mask] ** 2))),
                "mag_bias": float(mg[mask].mean())}

    gain = float(np.sum(np.linalg.norm(pred, axis=1)[act] * nY[act]) / np.sum(nY[act] ** 2))   # |a_pred| = g |a_E|
    term = pos < 40                                                                        # terminal stage (last 40 rows)
    return {"all": sub(np.ones(len(e), bool)), "by_branch": {b: sub(br == b) for b in sorted(set(br.tolist()))},
            "terminal_last40": sub(term), "terminal_active_rows": sub(term & act),
            "effective_feedback_gain_ratio": gain, "relative_rmse_vs_rms_action": float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(Y ** 2)))}


def main() -> dict:
    data = get_data()
    cov = coverage(data)
    Xtr, Ytr, brt, pt, _, _ = rows(data, "train")
    Xv, Yv, brv, pv, _, _ = rows(data, "val")
    n = len(Xtr)
    res: dict = {"coverage": cov, "n_train": int(n), "n_val": int(len(Xv)), "models": {}}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        batches = np.stack([rng.integers(0, n, BATCH) for _ in range(UPDATES)])
        t0 = time.time()
        m1, l1 = train_t1(Xtr, Ytr, batches, seed)
        save_ckpt(D24_CKPT / f"to_UP_adaptive_t1_seed{seed}.pt", m1, {"kind": "T1", "seed": seed, "updates": UPDATES, "batch": BATCH,
                                                                      "lr": LR, "n_train_steps": int(n), "cat_dims": list(CAT_DIMS)})
        m2, l2 = train_t2(Xtr, Ytr, batches, seed)
        save_t2(D24_CKPT / f"to_UP_adaptive_t2_seed{seed}.pt", m2, {"kind": "T2", "seed": seed, "updates": UPDATES, "batch": BATCH,
                                                                    "lr": LR, "n_train_steps": int(n)})
        m0 = t0_model(seed)
        res["models"][str(seed)] = {"params": {"T0": n_params(m0), "T1": n_params(m1), "T2": n_params(m2)},
                                    "last_batch_loss": {"T1_norm": l1, "T2_norm": l2}, "wall_s": time.time() - t0}
        for nm, m in (("T0", m0), ("T1", m1), ("T2", m2)):
            p_tr, p_v = m.predict(Xtr), m.predict(Xv)
            res["models"][str(seed)][nm] = {"train": offline_metrics(p_tr, Ytr, brt, pt, Xtr), "val": offline_metrics(p_v, Yv, brv, pv, Xv)}
        print(seed, res["models"][str(seed)]["params"], l1, l2, flush=True)
    return res


if __name__ == "__main__":
    torch.set_num_threads(2)
    r = main()
    (D24_TMP / "train_res.json").write_text(json.dumps(r, indent=1))
