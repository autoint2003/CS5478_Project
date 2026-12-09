"""Sanity-check fixed 50/30/20 mixture sampling."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from experiments.recatch.r2_conservative_ft.train import _sample_train


def main():
    rng = np.random.default_rng(0)
    pool = (
        [{"ic_id": f"p{i}", "donor": f"p{i}", "synthetic": False} for i in range(80)]
        + [{"ic_id": f"s{i}", "donor": f"s{i}", "synthetic": True} for i in range(40)]
    )
    counts = Counter()
    for _ in range(20_000):
        e = _sample_train(pool, rng, set())
        counts["synth" if e.get("synthetic") else "phys"] += 1
    total = sum(counts.values())
    out = {k: counts[k] / total for k in counts}
    # Expected under fixed code: P(phys)=0.5 + 0.3*(80/120)=0.5+0.2=0.7; P(synth)=0.2+0.3*(40/120)=0.3
    print(json.dumps({"empirical": out, "n": total, "note": "phys≈0.70 synth≈0.30 under 50/30/20 with 2:1 pool"}, indent=1))


if __name__ == "__main__":
    main()
