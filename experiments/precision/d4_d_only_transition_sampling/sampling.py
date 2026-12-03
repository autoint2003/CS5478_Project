"""Train-only transition-aware window weights. FSM labels never enter observations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d4_d_only_transition_sampling.io_util import write_json
from experiments.precision.d4_d_only_transition_sampling.paths import (
    D2_OUT,
    MANIFEST_045,
    OUT,
    STEADY_SAMPLE_WEIGHT,
    TRANSITION_RADIUS,
    TRANSITION_SAMPLE_WEIGHT,
    WINDOW,
)
from training.m111_dataset import build_samples, chunk_episode, load_episode_npz


def window_has_transition(phases: list[str], *, radius: int = TRANSITION_RADIUS) -> bool:
    prev = None
    for t, ph in enumerate(phases):
        if prev is not None and str(ph) != str(prev):
            # mark presence of any transition in window
            return True
        prev = ph
    return False


def build_weighted_train_samples() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Same windows as natural SFT; attach sample_weight from train-only FSM transitions."""
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    # Natural samples (includes sample_weight from manifest scheme)
    base = build_samples(
        man,
        split="train",
        scheme="natural",
        dataset_root=D2_OUT,
        window=WINDOW,
    )
    # Rebuild phase tags per window by aligning to traj chunks
    # build_samples doesn't expose phases; re-derive transition flag from npz + chunk bounds.
    traj_rows = [r for r in man["trajectories"] if r["split"] == "train"]
    # Map (traj_id, start, end) -> has_transition via same chunk_episode logic
    flags: list[bool] = []
    for row in traj_rows:
        ep = load_episode_npz(D2_OUT, row["npz_relpath"])
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        phases = list(z["phases_coarse"]) if "phases_coarse" in z.files else ["?"] * ep["observations"].shape[0]
        chunks = chunk_episode(ep, window=WINDOW)
        # Reconstruct chunk index ranges matching chunk_episode
        n = ep["observations"].shape[0]
        ranges: list[tuple[int, int]] = []
        if n <= WINDOW:
            ranges = [(0, n)]
        else:
            start = 0
            while start < n:
                end = min(start + WINDOW, n)
                if end == n and (end - start) < WINDOW and start > 0:
                    hist_start = max(0, n - WINDOW)
                    ranges.append((hist_start, n))
                    break
                ranges.append((start, end))
                if end >= n:
                    break
                start = end
        assert len(ranges) == len(chunks), (row["traj_id"], len(ranges), len(chunks))
        for a, b in ranges:
            flags.append(window_has_transition(phases[a:b]))

    if len(flags) != len(base):
        raise RuntimeError(
            f"transition flag count {len(flags)} != samples {len(base)}; "
            "chunking alignment failed"
        )

    n_trans = sum(flags)
    n_steady = len(flags) - n_trans
    weighted = []
    for s, is_tr in zip(base, flags):
        w = float(TRANSITION_SAMPLE_WEIGHT if is_tr else STEADY_SAMPLE_WEIGHT)
        ns = dict(s)
        # Replace natural scheme weight with fixed train-only sampling weight.
        # Loss still uses this as sample_weight in collate — keep loss form identical
        # by folding sampling into draw probability, not loss scale.
        # Spec: "Do not change the loss function" — so keep sample_weight=1.0 in loss
        # and handle sampling externally.
        ns["sample_weight"] = 1.0
        ns["d4_is_transition_window"] = bool(is_tr)
        ns["d4_sampling_weight"] = w
        weighted.append(ns)

    spec = {
        "TRANSITION_SAMPLE_WEIGHT": TRANSITION_SAMPLE_WEIGHT,
        "STEADY_SAMPLE_WEIGHT": STEADY_SAMPLE_WEIGHT,
        "TRANSITION_RADIUS": TRANSITION_RADIUS,
        "n_train_windows": len(weighted),
        "n_transition_windows": n_trans,
        "n_steady_windows": n_steady,
        "transition_frac": n_trans / max(1, len(weighted)),
        "expected_draw_p_transition": (
            n_trans * TRANSITION_SAMPLE_WEIGHT
            / max(1e-12, n_trans * TRANSITION_SAMPLE_WEIGHT + n_steady * STEADY_SAMPLE_WEIGHT)
        ),
        "loss_sample_weight": 1.0,
        "note": (
            "Sampling weights affect draw probability only; CE+MSE loss coefficients unchanged. "
            "FSM phases used solely to tag windows."
        ),
    }
    write_json(OUT / "SAMPLING_WEIGHT_SPEC.json", spec)
    return weighted, spec


def make_epoch_order(
    samples: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    weighted: bool,
) -> np.ndarray:
    """Return index order of length len(samples) for one epoch (same # updates)."""
    n = len(samples)
    if not weighted:
        return rng.permutation(n)
    w = np.asarray([float(s["d4_sampling_weight"]) for s in samples], dtype=np.float64)
    w = w / w.sum()
    # Sample with replacement so expected fraction favors transitions; same n draws.
    return rng.choice(n, size=n, replace=True, p=w)
