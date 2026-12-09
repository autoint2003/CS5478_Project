"""Train outcome MLP; select checkpoint by closed-loop dev success."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c3_interception_learn.dataset import (  # noqa: E402
    load_feasibility_packs,
    packs_to_arrays,
    split_by_root,
)
from experiments.precision.c3_interception_learn.execute import execute_candidate  # noqa: E402
from experiments.precision.c3_interception_learn.model import OUTCOMES, Norm, OutcomeModel  # noqa: E402
from experiments.precision.c3_interception_learn.params import build_candidate_set, params_from_vector  # noqa: E402
from experiments.precision.c3_interception_learn.paths import C3_CKPT, C3_OUT, SEEDS  # noqa: E402
from experiments.precision.c3_interception_learn.select import select_candidate  # noqa: E402


def root_balanced_batches(X, Y, roots, batch: int, rng: np.random.Generator):
    by = {}
    for i, r in enumerate(roots):
        by.setdefault(r, []).append(i)
    keys = list(by.keys())
    batch = max(1, min(int(batch), len(keys), len(X)))
    while True:
        rng.shuffle(keys)
        idx = []
        for k in keys:
            idx.append(int(rng.choice(by[k])))
            if len(idx) >= batch:
                yield X[idx], Y[idx]
                idx = []
        if idx:  # leftover partial batch when n_roots < batch (should not happen after clamp)
            yield X[idx], Y[idx]


def offline_metrics(model: OutcomeModel, X, Y) -> dict:
    if len(X) == 0:
        return {}
    p = model.predict_proba(X)
    out = {}
    for i, name in enumerate(OUTCOMES):
        y = Y[:, i]
        pred = (p[:, i] >= 0.5).astype(float)
        out[name] = {
            "acc": float(np.mean(pred == y)),
            "brier": float(np.mean((p[:, i] - y) ** 2)),
            "pos_rate": float(np.mean(y)),
        }
    return out


def within_root_ranking(model: OutcomeModel, packs: list, *, max_roots: int = 40) -> dict:
    """Top-1 success vs empirical best-of-K on stored outcomes (offline)."""
    hits = {k: 0 for k in OUTCOMES}
    emp = {k: 0 for k in OUTCOMES}
    n = 0
    regret = {k: [] for k in OUTCOMES}
    for pack in packs[:max_roots]:
        rows = [r for r in pack["rows"] if r.get("features_obs") is not None]
        if len(rows) < 2:
            continue
        X = np.stack([r["features_obs"] for r in rows]).astype(np.float32)
        P = model.predict_proba(X)
        n += 1
        for oi, name in enumerate(OUTCOMES):
            y = np.array([float(r[name]) for r in rows])
            j = int(np.argmax(P[:, oi] if name != "survival_12s" else (
                P[:, 1] + P[:, 2] + 2 * P[:, 3]
            )))
            # for ranking quality use outcome-specific score; survival uses L-quality utility
            if name == "survival_12s":
                util = P[:, 1] + P[:, 2] + 2 * P[:, 3]
                j = int(np.argmax(util))
            elif name == "stable_recatch":
                j = int(np.argmax(P[:, 1]))
            else:
                j = int(np.argmax(P[:, oi]))
            hits[name] += int(y[j] > 0.5)
            emp[name] += int(y.max() > 0.5)
            regret[name].append(float(y.max() - y[j]))
    out = {}
    for name in OUTCOMES:
        out[name] = {
            "n_roots": n,
            "top1_success": hits[name] / max(n, 1),
            "emp_best_coverage": emp[name] / max(n, 1),
            "mean_regret": float(np.mean(regret[name])) if regret[name] else None,
        }
    return out


def closed_loop_dev(sim, packs, model, *, objective: str, n_cands: int = 32, max_roots: int = 12) -> dict:
    """One execution per root using learned selection (dev subsample for checkpointing)."""
    from experiments.precision.c0_standalone_recatch.panel import load_roots

    all_roots = {r["ic_id"]: r for r in load_roots(limit=None)}
    use = list(packs)[:max_roots]
    rows = []
    for pack in use:
        root = all_roots.get(pack["ic_id"])
        if root is None:
            continue
        from training.recovery_execution import restore_ballistic
        from envs.outcomes.ground_drop import arm, restore_state as restore_drop

        restore_ballistic(sim, root["snap"])
        restore_drop(sim, None)
        arm(sim)
        cands = build_candidate_set(sim, n=n_cands, seed=123 + abs(hash(pack["ic_id"])) % 1000)
        choice = select_candidate(model, cands, objective=objective)
        out = execute_candidate(sim, root["snap"], root["ref"], choice["params"])
        out["ic_id"] = pack["ic_id"]
        rows.append(out)
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "airborne_recatch": float(np.mean([r["airborne_recatch"] for r in rows])),
        "stable_recatch": float(np.mean([r["stable_recatch"] for r in rows])),
        "lift_success": float(np.mean([r["lift_success"] for r in rows])),
        "survival_12s": float(np.mean([r["survival_12s"] for r in rows])),
    }


def train_seed(seed: int, split: dict, *, epochs: int = 30, device: str = "cpu") -> dict:
    train = packs_to_arrays(split["train"])
    dev = packs_to_arrays(split["dev"])
    if train["n"] == 0:
        return {"error": "empty_train"}
    model = OutcomeModel(train["X"].shape[1], device=device)
    model.set_norm(Norm.fit(train["X"]))
    rng = np.random.default_rng(seed)
    gen = root_balanced_batches(train["X"], train["Y"], train["roots"], 64, rng)
    curve = []
    C3_CKPT.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_path = C3_CKPT / f"q_seed{seed}_best.pt"
    sim, _ = make_ground_sim()

    steps = max(400, min(2500, train["n"] * epochs // 64))
    # Closed-loop only at a few milestones — selection prioritizes closed-loop score
    cl_at = {max(1, steps // 4), max(1, steps // 2), max(1, (3 * steps) // 4), steps}
    print(json.dumps({"seed": seed, "train_n": train["n"], "dev_n": dev["n"], "steps": steps, "cl_at": sorted(cl_at)}), flush=True)

    for t in range(1, steps + 1):
        xb, yb = next(gen)
        loss = model.update_batch(xb, yb)
        if t % max(100, steps // 8) == 0 or t in cl_at:
            off_tr = offline_metrics(model, train["X"], train["Y"])
            off_dv = offline_metrics(model, dev["X"], dev["Y"])
            rank = within_root_ranking(model, split["dev"], max_roots=30)
            cl = None
            score = 0.25 * (off_dv.get("stable_recatch", {}).get("acc") or 0)
            score += 0.15 * (1.0 - (off_dv.get("stable_recatch", {}).get("brier") or 1.0))
            score += 0.2 * (rank.get("stable_recatch", {}).get("top1_success") or 0)
            if t in cl_at:
                cl = closed_loop_dev(sim, split["dev"], model, objective="L-quality", n_cands=16, max_roots=10)
                score = (
                    (cl.get("survival_12s") or 0)
                    + 0.5 * (cl.get("stable_recatch") or 0)
                    + 0.25 * (cl.get("airborne_recatch") or 0)
                    + 0.05 * score
                )
            row = {
                "step": t, "loss": loss, "train_off": off_tr, "dev_off": off_dv,
                "rank_dev": rank, "dev_closed": cl, "score": score,
            }
            curve.append(row)
            print(json.dumps({
                "seed": seed, "step": t, "loss": loss, "dev_closed": cl,
                "rank_stable_top1": rank.get("stable_recatch"), "score": score,
            }), flush=True)
            if cl is not None and score >= best_score:
                best_score = score
                model.save(best_path)
            elif cl is None and best_score < 0 and t == steps:
                model.save(best_path)
                best_score = score
    if best_score < 0:
        model.save(best_path)
        best_score = 0.0
    last = C3_CKPT / f"q_seed{seed}_last.pt"
    model.save(last)
    return {"seed": seed, "curve": curve, "best_ckpt": str(best_path), "best_score": best_score, "steps": steps}


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    packs = load_feasibility_packs()
    # also load data_* if present
    from experiments.precision.c3_interception_learn.paths import C3_DATA
    import pickle
    for p in C3_DATA.glob("data_*.pkl"):
        packs.append(pickle.loads(p.read_bytes()))
    # dedupe by ic_id keeping longer
    by = {}
    for p in packs:
        cur = by.get(p["ic_id"])
        if cur is None or len(p["rows"]) > len(cur["rows"]):
            by[p["ic_id"]] = p
    packs = list(by.values())
    split = split_by_root(packs)
    (C3_OUT / "data_split.json").write_text(json.dumps({
        k: v for k, v in split.items() if k.endswith("_ics")
    }, indent=1))
    results = []
    for seed in SEEDS:
        results.append(train_seed(seed, split, device=device))
    (C3_OUT / "train_q.json").write_text(json.dumps(results, indent=1, default=str))
    print("wrote train_q.json")
