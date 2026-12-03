"""Part 5E — Suggestive evidence for temporal observability limits."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import numpy as np

from experiments.precision.d7_d_only_learnability.io_util import write_json
from experiments.precision.d7_d_only_learnability.paths import D2_OUT, MANIFEST_045, OUT, WINDOW
from models.m111_checkpoint import HANDOFF


def _quantize(x: np.ndarray, nd: int = 3) -> tuple:
    return tuple(np.round(x, nd).tolist())


def scan_observability(traj_ids: list[str] | None = None) -> dict[str, Any]:
    """Search for near-identical short histories with different tokens/phases.

    This is suggestive, not proof of indistinguishability. Reports pairs where
    last-L obs+prev match at quantization but targets differ.
    """
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    if traj_ids:
        want = set(traj_ids)
        train = [r for r in train if r["traj_id"] in want]

    # Use last-8 step history fingerprint (lighter than full 160)
    L = 8
    buckets: dict[tuple, list] = defaultdict(list)
    n_steps = 0
    for row in train:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        prev = np.asarray(z["prev_actions"], np.float32)
        tokens = np.asarray(z["tokens"], np.int64)
        phases = [str(p) for p in z["phases_coarse"]]
        T = min(obs.shape[0], tokens.shape[0])
        for t in range(L - 1, T):
            n_steps += 1
            hist = np.concatenate([obs[t - L + 1 : t + 1].reshape(-1), prev[t - L + 1 : t + 1].reshape(-1)])
            key = _quantize(hist, nd=2)
            buckets[key].append(
                {
                    "traj_id": row["traj_id"],
                    "t": t,
                    "token": int(tokens[t]),
                    "phase": phases[t] if t < len(phases) else "?",
                }
            )

    conflict_histories = 0
    conflict_examples = []
    token_disagreements = 0
    phase_disagreements = 0
    for key, items in buckets.items():
        if len(items) < 2:
            continue
        toks = {it["token"] for it in items}
        phs = {it["phase"] for it in items}
        if len(toks) > 1 or len(phs) > 1:
            conflict_histories += 1
            if len(toks) > 1:
                token_disagreements += 1
            if len(phs) > 1:
                phase_disagreements += 1
            if len(conflict_examples) < 12:
                conflict_examples.append(
                    {
                        "n": len(items),
                        "tokens": sorted(toks),
                        "phases": sorted(phs),
                        "examples": items[:4],
                    }
                )

    # FSM-hidden note: Oracle phases are never in policy inputs
    payload = {
        "method": (
            f"Quantize last-{L} (obs||prev) to 2 decimals; collide buckets with "
            "disagreeing token and/or phase labels on train (or memorize subset)."
        ),
        "n_steps_scanned": n_steps,
        "n_unique_histories": len(buckets),
        "n_conflict_histories": conflict_histories,
        "n_token_disagreements": token_disagreements,
        "n_phase_disagreements": phase_disagreements,
        "conflict_rate_among_histories": conflict_histories / max(1, len(buckets)),
        "examples": conflict_examples,
        "caveat": (
            "Nearest-neighbor / quantized collision is suggestive only — not proof that "
            "full-precision 160-step histories are indistinguishable. Oracle FSM phase is "
            "never provided as a policy input; different hidden phases can share similar "
            "observable local motion."
        ),
        "paired_identical_full_precision": None,
        "note_identical_full_precision": (
            "Exact float-identical 160-step (obs,prev) pairs with different tokens were not "
            "required; none claimed. Evidence remains suggestive for mode E."
        ),
    }
    write_json(OUT / "OBSERVABILITY_SCAN.json", payload)
    return payload
