"""Part C — Causal candidate feasibility / best-of-K diagnostic."""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.precision.c3_interception_learn.execute import execute_candidate  # noqa: E402
from experiments.precision.c3_interception_learn.params import build_candidate_set  # noqa: E402
from experiments.precision.c3_interception_learn.paths import C3_DATA, C3_OUT, C3_TMP, FEAS_CANDS  # noqa: E402


def train_roots(*, n: int = 36, seed: int = 5478, exclude: set[str] | None = None) -> list[dict]:
    exclude = set(exclude or ()) | set(SEALED_P64_C_TAGS)
    roots = load_roots(limit=None, seed=seed)
    # Prefer mix; include unselected (non-accepted)
    non = [r for r in roots if r["ic_id"] not in exclude and not r.get("was_accepted_expert")]
    acc = [r for r in roots if r["ic_id"] not in exclude and r.get("was_accepted_expert")]
    rng = np.random.default_rng(seed)
    rng.shuffle(non)
    rng.shuffle(acc)
    n_non = min(len(non), max(n // 2, n - len(acc)))
    n_acc = min(len(acc), n - n_non)
    chosen = non[:n_non] + acc[:n_acc]
    return sorted(chosen, key=lambda r: r["ic_id"])


def run_root(sim, root: dict, *, n_cands: int, seed: int) -> dict[str, Any]:
    restore_seed = seed + hash(root["ic_id"]) % 10007
    # Build candidates from restored snap
    from training.recovery_execution import restore_ballistic
    from envs.outcomes.ground_drop import arm, restore_state as restore_drop

    restore_ballistic(sim, root["snap"])
    restore_drop(sim, None)
    arm(sim)
    cands = build_candidate_set(sim, n=n_cands, seed=restore_seed, include_p=True)
    rows = []
    for ci, c in enumerate(cands):
        t0 = time.time()
        out = execute_candidate(sim, root["snap"], root["ref"], c["params"])
        out["cand_tag"] = c["tag"]
        out["cand_i"] = ci
        out["cand_vec"] = c["vec"].tolist()
        out["features_obs"] = c["features"]["obs"].tolist()
        out["feasible"] = c["features"]["feasible"]
        out["ic_id"] = root["ic_id"]
        out["was_accepted_expert"] = bool(root.get("was_accepted_expert"))
        out["wall_s"] = time.time() - t0
        rows.append(out)
    return {
        "ic_id": root["ic_id"],
        "was_accepted_expert": bool(root.get("was_accepted_expert")),
        "n_cands": len(rows),
        "rows": rows,
    }


def best_of_k_curve(root_packs: list[dict], ks=(1, 4, 8, 16, 32, 64)) -> dict:
    """Hindsight coverage: fraction of roots with ≥1 success in first K candidates.

    Candidate 0 is always P when include_p=True. For fair best-of-K, take max over any
    subset of size K from the evaluated set (approximate: best among first K in list,
    and also max-over-all for K>=n).
    """
    metrics = ("airborne_recatch", "stable_recatch", "lift_success", "survival_12s")
    out = {m: {} for m in metrics}
    n_roots = len(root_packs)
    for m in metrics:
        for K in ks:
            hits = 0
            for pack in root_packs:
                rows = pack["rows"]
                # best among up to K samples (order: P first, then sobol)
                sub = rows[: min(K, len(rows))]
                if any(r.get(m) for r in sub):
                    hits += 1
            out[m][f"K={K}"] = hits / max(n_roots, 1)
        # full set coverage
        hits = sum(1 for pack in root_packs if any(r.get(m) for r in pack["rows"]))
        out[m]["K=all"] = hits / max(n_roots, 1)
    return out


def root_bucket_counts(root_packs: list[dict]) -> dict:
    none_rec = stab_only = surv = no_stab = 0
    for pack in root_packs:
        rows = pack["rows"]
        any_air = any(r["airborne_recatch"] for r in rows)
        any_st = any(r["stable_recatch"] for r in rows)
        any_sv = any(r["survival_12s"] for r in rows)
        if not any_air:
            none_rec += 1
        elif not any_st:
            no_stab += 1
        elif not any_sv:
            stab_only += 1
        else:
            surv += 1
    return {
        "n_roots": len(root_packs),
        "no_successful_recatch_candidate": none_rec,
        "recatch_but_no_stable": no_stab,
        "stable_but_no_survival": stab_only,
        "at_least_one_full_survival": surv,
    }


def summarize_p_r_h(root_packs: list[dict]) -> dict:
    """P = tag P; R = first non-P; H = best survival then stable then airborne among all."""
    def rate(pred):
        return float(np.mean([pred(p) for p in root_packs])) if root_packs else 0.0

    def p_row(pack):
        for r in pack["rows"]:
            if r.get("cand_tag") == "P":
                return r
        return pack["rows"][0]

    def r_row(pack):
        for r in pack["rows"]:
            if r.get("cand_tag") != "P":
                return r
        return pack["rows"][min(1, len(pack["rows"]) - 1)]

    def h_row(pack):
        best = None
        for r in pack["rows"]:
            score = (
                4 * int(r["survival_12s"]) + 2 * int(r["lift_success"])
                + int(r["stable_recatch"]) + 0.5 * int(r["airborne_recatch"])
            )
            if best is None or score > best[0]:
                best = (score, r)
        return best[1]

    def pack_rates(picker):
        rows = [picker(p) for p in root_packs]
        return {
            "airborne_recatch": float(np.mean([r["airborne_recatch"] for r in rows])),
            "stable_recatch": float(np.mean([r["stable_recatch"] for r in rows])),
            "lift_success": float(np.mean([r["lift_success"] for r in rows])),
            "survival_12s": float(np.mean([r["survival_12s"] for r in rows])),
            "n": len(rows),
        }

    return {"P": pack_rates(p_row), "R": pack_rates(r_row), "H": pack_rates(h_row)}


if __name__ == "__main__":
    n_roots = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    n_cands = int(sys.argv[2]) if len(sys.argv) > 2 else FEAS_CANDS
    C3_DATA.mkdir(parents=True, exist_ok=True)
    C3_TMP.mkdir(parents=True, exist_ok=True)
    C3_OUT.mkdir(parents=True, exist_ok=True)

    roots = train_roots(n=n_roots)
    print(json.dumps({"n_roots": len(roots), "n_cands": n_cands,
                      "ics": [r["ic_id"] for r in roots]}, indent=0), flush=True)
    sim, _ = make_ground_sim()
    packs = []
    for i, root in enumerate(roots):
        t0 = time.time()
        pack = run_root(sim, root, n_cands=n_cands, seed=1000 + i)
        packs.append(pack)
        # lightweight progress
        air = sum(r["airborne_recatch"] for r in pack["rows"])
        st = sum(r["stable_recatch"] for r in pack["rows"])
        sv = sum(r["survival_12s"] for r in pack["rows"])
        print(f"{i+1}/{len(roots)} {root['ic_id']} air={air} stable={st} surv={sv} wall={time.time()-t0:.1f}", flush=True)
        (C3_DATA / f"feas_{root['ic_id']}.pkl").write_bytes(pickle.dumps(pack))

    curve = best_of_k_curve(packs, ks=(1, 4, 8, 16, 32, 64))
    buckets = root_bucket_counts(packs)
    prh = summarize_p_r_h(packs)
    summary = {
        "n_roots": len(packs),
        "n_cands_per_root": n_cands,
        "n_executions": sum(p["n_cands"] for p in packs),
        "best_of_k": curve,
        "root_buckets": buckets,
        "P_R_H": prh,
        "gate_stop_before_neural": (
            prh["H"]["stable_recatch"] <= prh["P"]["stable_recatch"] + 0.02
        ),
    }
    (C3_OUT / "feasibility_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
