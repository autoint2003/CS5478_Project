"""Physical-focused curriculum sampling for R8."""

from __future__ import annotations

import numpy as np

from experiments.recatch.r6_intercept.curriculum import SamplingTracker
from experiments.recatch.r8_extend.paths import PHYS_SCHEDULE


def phys_frac_for_step(step: int) -> float:
    for lo, hi, frac in PHYS_SCHEDULE:
        if int(lo) <= int(step) < int(hi):
            return float(frac)
    return 0.80


def mixture_sample_r8(
    step: int,
    rng: np.random.Generator,
    *,
    phys_pool: list[dict],
    staged_pool: list[dict],
) -> dict:
    """Sample with target physical episode fraction; fall back if a pool is empty."""
    pf = phys_frac_for_step(step)
    use_phys = bool(phys_pool) and (not staged_pool or float(rng.random()) < pf)
    pool = phys_pool if use_phys else staged_pool
    if not pool:
        pool = phys_pool or staged_pool
    if not pool:
        raise RuntimeError("empty R8 sample pools")
    return dict(pool[int(rng.integers(0, len(pool)))])


__all__ = ["SamplingTracker", "phys_frac_for_step", "mixture_sample_r8"]
