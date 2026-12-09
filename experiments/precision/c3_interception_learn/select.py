"""Part F — Online single-execution candidate selection (no simulator search)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from experiments.precision.c3_interception_learn.model import OutcomeModel

Objective = Literal["L-stable", "L-quality"]


def score_utility(proba: np.ndarray, objective: Objective) -> float:
    """proba = [airborne, stable, lift, survival]."""
    air, st, lift, surv = [float(x) for x in proba]
    if objective == "L-stable":
        return st
    # L-quality starting utility (predeclared, not tuned as optimal)
    return st + lift + 2.0 * surv


def select_candidate(
    model: OutcomeModel,
    cands: list[dict],
    *,
    objective: Objective = "L-quality",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not cands:
        raise ValueError("empty candidates")
    X = np.stack([c["features"]["obs"] for c in cands]).astype(np.float32)
    P = model.predict_proba(X)
    scores = [score_utility(P[i], objective) for i in range(len(cands))]
    j = int(np.argmax(scores))
    # Prefer feasible among near-ties
    best = scores[j]
    feas = [i for i, c in enumerate(cands) if c["features"].get("feasible") and scores[i] >= best - 1e-6]
    if feas:
        j = feas[0] if len(feas) == 1 else int(max(feas, key=lambda i: scores[i]))
    dt = (time.perf_counter() - t0) * 1000.0
    return {
        **cands[j],
        "select_index": j,
        "select_score": float(scores[j]),
        "select_proba": P[j].tolist(),
        "objective": objective,
        "inference_ms": float(dt),
        "n_scored": len(cands),
    }
