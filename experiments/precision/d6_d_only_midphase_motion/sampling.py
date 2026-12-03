"""50% uniform + 50% sustained-motion-focused window sampling (train-only)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from experiments.precision.d6_d_only_midphase_motion.io_util import write_json
from experiments.precision.d6_d_only_midphase_motion.paths import (
    D2_OUT,
    DZ_ACTION_DELTA_PERCENTILE,
    MANIFEST_045,
    OUT,
    PRIORITY_FRAC,
    PRIORITY_MOTION_PHASES,
    WINDOW,
)
from training.m111_dataset import build_samples, chunk_episode, load_episode_npz


def _window_ranges(n: int) -> list[tuple[int, int]]:
    if n <= WINDOW:
        return [(0, n)]
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + WINDOW, n)
        if end == n and (end - start) < WINDOW and start > 0:
            ranges.append((max(0, n - WINDOW), n))
            break
        ranges.append((start, end))
        if end >= n:
            break
        start = end
    return ranges


def _mean_action_delta(actions: np.ndarray) -> float:
    if actions.shape[0] < 2:
        return 0.0
    return float(np.mean(np.linalg.norm(np.diff(actions, axis=0), axis=1)))


def window_is_sustained_motion(
    phases: list[str],
    actions: np.ndarray,
    *,
    action_delta_thresh: float,
) -> bool:
    """Focused mid-phase window (train-only Oracle phase labels + recon actions).

    True if either:
      (1) >= PRIORITY_FRAC of non-HANDOFF steps are in PRIORITY_MOTION_PHASES
          (DTHETA / slip / restore / run-precision), or
      (2) majority CORRECT_DZ_INWARD with mean step-to-step action L2 change
          at/above the corpus p75 threshold (active DZ correction, not hold-like).
    """
    motion = [p for p in phases if p != "HANDOFF"]
    if not motion:
        return False
    n = len(motion)
    n_prio = sum(1 for p in motion if p in PRIORITY_MOTION_PHASES)
    if (n_prio / n) >= float(PRIORITY_FRAC):
        return True
    n_dz = sum(1 for p in motion if p == "CORRECT_DZ_INWARD")
    if (n_dz / n) >= 0.5 and _mean_action_delta(actions) >= float(action_delta_thresh):
        return True
    return False


def _corpus_action_delta_threshold() -> float:
    """Train-split p75 of per-window mean ||a_t - a_{t-1}|| (recon actions)."""
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    deltas: list[float] = []
    for row in man["trajectories"]:
        if row["split"] != "train":
            continue
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        acts = np.asarray(z["recon_actions"], np.float32)
        n = int(acts.shape[0])
        for a, b in _window_ranges(n):
            deltas.append(_mean_action_delta(acts[a:b]))
    if not deltas:
        return 0.0
    return float(np.percentile(np.asarray(deltas, np.float64), DZ_ACTION_DELTA_PERCENTILE))


def build_midphase_train_samples() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    base = build_samples(
        man, split="train", scheme="natural", dataset_root=D2_OUT, window=WINDOW
    )
    delta_thresh = _corpus_action_delta_threshold()
    traj_rows = [r for r in man["trajectories"] if r["split"] == "train"]
    flags: list[bool] = []
    for row in traj_rows:
        ep = load_episode_npz(D2_OUT, row["npz_relpath"])
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        phases = [str(p) for p in z["phases_coarse"]]
        acts = np.asarray(z["recon_actions"], np.float32)
        n = ep["observations"].shape[0]
        ranges = _window_ranges(n)
        chunks = chunk_episode(ep, window=WINDOW)
        assert len(ranges) == len(chunks)
        for a, b in ranges:
            flags.append(
                window_is_sustained_motion(
                    phases[a:b],
                    acts[a:b],
                    action_delta_thresh=delta_thresh,
                )
            )

    if len(flags) != len(base):
        raise RuntimeError(f"flag/sample mismatch {len(flags)} vs {len(base)}")

    samples = []
    for s, is_mid in zip(base, flags):
        ns = dict(s)
        ns["sample_weight"] = 1.0  # loss unchanged
        ns["d6_is_sustained_motion"] = bool(is_mid)
        samples.append(ns)

    n_mid = int(sum(flags))
    n = len(samples)
    # Expected focused draw under 50/50 mixture with replacement on focused pool
    expected_focus = 0.5 * (n_mid / max(1, n)) + 0.5 * 1.0 if n_mid else (n_mid / max(1, n))
    spec = {
        "mixture": "0.5 uniform + 0.5 sustained_motion_focused",
        "focused_predicate": (
            f"window_is_sustained_motion: (>= {PRIORITY_FRAC:.2f} of non-HANDOFF steps in "
            f"{sorted(PRIORITY_MOTION_PHASES)}) OR "
            f"(majority CORRECT_DZ_INWARD AND mean ||Δa|| >= train p{DZ_ACTION_DELTA_PERCENTILE:g}="
            f"{delta_thresh:.6g})"
        ),
        "action_delta_p75_threshold": delta_thresh,
        "n_train_windows": n,
        "n_sustained_windows": n_mid,
        "n_other_windows": n - n_mid,
        "sustained_frac": n_mid / max(1, n),
        "expected_draw_p_focused": expected_focus,
        "loss_sample_weight": 1.0,
        "note": (
            "Each epoch: half the draws are uniform over all windows; "
            "half are uniform over focused mid-phase windows only. "
            "Same number of optimizer updates as baseline. HANDOFF retained. "
            "Predicate excludes near-static majority-DZ windows so focused pool "
            "is a proper minority (not 100% of corpus)."
        ),
    }
    write_json(OUT / "SAMPLING_WEIGHT_SPEC.json", spec)
    return samples, spec


def make_epoch_order(
    samples: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    midphase_mixture: bool,
) -> np.ndarray:
    n = len(samples)
    if not midphase_mixture:
        return rng.permutation(n)
    mid_idx = np.asarray(
        [i for i, s in enumerate(samples) if s.get("d6_is_sustained_motion")],
        dtype=np.int64,
    )
    if len(mid_idx) == 0:
        return rng.permutation(n)
    n_focus = n // 2
    n_uni = n - n_focus
    uni = rng.integers(0, n, size=n_uni)
    foc = rng.choice(mid_idx, size=n_focus, replace=True)
    order = np.concatenate([uni, foc])
    rng.shuffle(order)
    return order
