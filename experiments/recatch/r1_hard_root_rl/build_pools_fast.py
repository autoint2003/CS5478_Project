"""Build adaptive pools from diagnosis + expanded physical roots (train-side only).

Uses deterministic diagnosis labels as the initial difficulty prior, then
continue-C updates buckets online from stochastic training outcomes.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import R1_OUT, R1_POOLS  # noqa: E402
from experiments.recatch.r1_hard_root_rl.sampling import expand_physical_train_roots  # noqa: E402


def main():
    R1_POOLS.mkdir(parents=True, exist_ok=True)
    diag = json.loads((R1_OUT / "hard_root_diagnosis.json").read_text())
    by_donor = {r["donor"]: r for r in diag["rows_compact"]}

    # Full entries with snaps
    pool = []
    for lv in ("L0", "L1", "L2", "L3"):
        pool.extend(load_split(lv, "train"))
    seen = {e["ic_id"] for e in pool}
    for e in load_collision():
        if e["ic_id"] not in seen:
            pool.append(e)
            seen.add(e["ic_id"])

    exclude = {e.get("donor", e["ic_id"]) for e in pool}
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            exclude |= {e.get("donor", e["ic_id"]) for e in load_split(lv, sp)}
    expanded = expand_physical_train_roots(exclude=exclude, n_extra=40, seed=4242)
    pool = pool + expanded

    estimates = []
    for e in pool:
        d = e.get("donor", e["ic_id"])
        row = by_donor.get(d)
        if row:
            if row["label"] == "success":
                bucket, p = "easy", 0.85
            elif row["label"] in ("unstable_post_contact", "lift_hold_failure", "delayed_closure"):
                bucket, p = "learnable_hard", 0.35
            else:
                bucket, p = "unsolved", 0.0
        else:
            # expanded / unseen → start as unsolved (retain in hard pool)
            bucket, p = "unsolved", 0.0
        estimates.append({
            **e,
            "p_surv": p,
            "bucket": bucket,
            "n_rolls": 1 if row else 0,
            "metric": "diagnosis_prior",
        })

    easy = [e for e in estimates if e["bucket"] == "easy"]
    hard = [e for e in estimates if e["bucket"] == "learnable_hard"]
    unsolved = [e for e in estimates if e["bucket"] == "unsolved"]
    unselected = [e for e in estimates if not e.get("was_accepted_expert") and not e.get("synthetic")]
    summary = {
        "n_pool": len(estimates),
        "n_expanded": len(expanded),
        "n_easy": len(easy),
        "n_learnable_hard": len(hard),
        "n_unsolved": len(unsolved),
        "n_unselected": len(unselected),
        "mixture_target": {"hard": 0.50, "unselected": 0.30, "mastered_curriculum": 0.20},
        "note": (
            "Initial buckets from train-side deterministic diagnosis prior; "
            "continue-C updates via EMA on stochastic training outcomes. "
            "Zero successes ≠ physical infeasibility."
        ),
    }
    (R1_POOLS / "estimates.pkl").write_bytes(pickle.dumps(estimates))
    (R1_POOLS / "summary.json").write_text(json.dumps(summary, indent=1))
    compact = [{
        "ic_id": e["ic_id"], "donor": e["donor"], "bucket": e["bucket"], "p_surv": e["p_surv"],
        "synthetic": bool(e.get("synthetic")), "source": e.get("source"),
        "was_accepted_expert": bool(e.get("was_accepted_expert")),
    } for e in estimates]
    (R1_OUT / "sampling_distribution.json").write_text(json.dumps({"summary": summary, "roots": compact}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
