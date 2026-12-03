"""Part B — temporal observability + FSM phase probes."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

from experiments.precision.d12_full_history_transformer.dataset import load_ep
from experiments.precision.d12_full_history_transformer.io_util import write_json
from experiments.precision.d12_full_history_transformer.paths import (
    CTX_A,
    CTX_B,
    MANIFEST_045,
    OUT,
)


def _hist_feat(obs: np.ndarray, prev: np.ndarray, t: int, hist: int) -> np.ndarray:
    a = max(0, t + 1 - hist)
    o = obs[a : t + 1]
    p = prev[a : t + 1]
    # pad left
    need = hist - o.shape[0]
    if need > 0:
        o = np.concatenate([np.zeros((need, o.shape[1]), np.float32), o], axis=0)
        p = np.concatenate([np.zeros((need, p.shape[1]), np.float32), p], axis=0)
    # compress: mean/std + last frame
    feat = np.concatenate(
        [
            o.mean(axis=0),
            o.std(axis=0),
            o[-1],
            p.mean(axis=0),
            p.std(axis=0),
            p[-1],
        ]
    ).astype(np.float32)
    return feat


def temporal_observability() -> dict[str, Any]:
    """NN ambiguity: similar short histories with different next tokens/phases."""
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    # subsample timesteps for NN (trajectory-level bootstrap later)
    queries = []
    for row in train:
        ep = load_ep(row)
        n = ep["n"]
        # sample up to 40 indices mid-episode
        idxs = np.linspace(min(20, n - 2), max(min(20, n - 2), n - 2), num=min(40, max(1, n - 2))).astype(int)
        for t in idxs:
            queries.append(
                {
                    "traj_id": ep["traj_id"],
                    "t": int(t),
                    "token": int(ep["tokens"][t]),
                    "phase": ep["phases_coarse"][t],
                    "feat160": _hist_feat(ep["observations"], ep["prev_actions"], t, CTX_A),
                    "feat640": _hist_feat(ep["observations"], ep["prev_actions"], t, CTX_B),
                    "feat_full": _hist_feat(ep["observations"], ep["prev_actions"], t, min(n, 2048)),
                }
            )

    def ambiguity(feat_key: str, thr: float = 0.15) -> dict:
        X = np.stack([q[feat_key] for q in queries], axis=0)
        # normalize
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xn = (X - mu) / sd
        token_disagree = 0
        phase_disagree = 0
        n_pairs = 0
        # for each query, find NN from a different trajectory
        for i in range(len(queries)):
            d = np.linalg.norm(Xn - Xn[i], axis=1)
            d[i] = np.inf
            # exclude same traj
            for j in np.argsort(d)[:20]:
                if queries[j]["traj_id"] == queries[i]["traj_id"]:
                    continue
                if d[j] > thr:
                    break
                n_pairs += 1
                if queries[j]["token"] != queries[i]["token"]:
                    token_disagree += 1
                if queries[j]["phase"] != queries[i]["phase"]:
                    phase_disagree += 1
                break  # one NN
        return {
            "n_queries": len(queries),
            "n_nn_pairs": n_pairs,
            "frac_token_disagree_among_nn": float(token_disagree / max(1, n_pairs)),
            "frac_phase_disagree_among_nn": float(phase_disagree / max(1, n_pairs)),
            "note": "Approximate NN; not mathematical indistinguishability.",
        }

    out = {
        "hist160": ambiguity("feat160"),
        "hist640": ambiguity("feat640"),
        "hist_full_cap2048": ambiguity("feat_full"),
        "interpretation": (
            "Lower disagreement at longer history suggests reduced apparent ambiguity; "
            "does not prove unique recoverability of FSM state."
        ),
    }
    write_json(OUT / "TEMPORAL_OBSERVABILITY.json", out)
    return out


def fsm_phase_probes() -> dict[str, Any]:
    """Donor-disjoint logistic probes: predict phase_coarse from history features."""
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train_rows = [r for r in man["trajectories"] if r["split"] == "train"]
    val_rows = [r for r in man["trajectories"] if r["split"] == "val"]

    def gather(rows, hist):
        X, y, donors = [], [], []
        for row in rows:
            ep = load_ep(row)
            n = ep["n"]
            step = max(1, n // 30)
            for t in range(0, n, step):
                X.append(_hist_feat(ep["observations"], ep["prev_actions"], t, hist))
                y.append(ep["phases_coarse"][t])
                donors.append(str(row.get("donor_id") or row["traj_id"]))
        return np.stack(X), np.asarray(y), donors

    results = {}
    for name, hist in (("160", CTX_A), ("640", CTX_B), ("full2048", 2048)):
        Xtr, ytr, _ = gather(train_rows, hist)
        Xva, yva, _ = gather(val_rows, hist)
        le = LabelEncoder()
        # fit on union
        le.fit(list(ytr) + list(yva))
        ytr_i = le.transform(ytr)
        yva_i = le.transform(yva)
        clf = LogisticRegression(max_iter=400, multi_class="auto", solver="lbfgs")
        # subsample train if huge
        rng = np.random.default_rng(0)
        if len(Xtr) > 8000:
            idx = rng.choice(len(Xtr), 8000, replace=False)
            Xtr, ytr_i = Xtr[idx], ytr_i[idx]
        clf.fit(Xtr, ytr_i)
        pred = clf.predict(Xva)
        # rare phases
        counts = Counter(yva)
        rare = [p for p, c in counts.items() if c <= max(3, len(yva) // 50)]
        rare_recall = None
        if rare:
            mask = np.isin(yva, rare)
            if mask.any():
                rare_recall = float(
                    accuracy_score(le.transform(yva[mask]), pred[mask])
                )
        results[name] = {
            "val_phase_acc": float(accuracy_score(yva_i, pred)),
            "val_macro_f1": float(f1_score(yva_i, pred, average="macro")),
            "n_train": int(len(Xtr)),
            "n_val": int(len(Xva)),
            "n_classes": int(len(le.classes_)),
            "rare_phase_recall_approx": rare_recall,
            "classes": list(le.classes_),
        }
        print(
            f"[D12 probe] hist={name} val_acc={results[name]['val_phase_acc']:.3f}",
            flush=True,
        )

    # done_* unavailable — document
    results["done_star_probes"] = {
        "status": "unavailable",
        "reason": "done_dx/dz/dtheta not in D2 NPZ; require PrecisionState logging (D11)",
    }
    write_json(OUT / "FSM_STATE_PROBE_RESULTS.json", results)
    return results
