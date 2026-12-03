"""Select fixed diagnostic windows / memorization trajectories (train-only)."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import numpy as np

from experiments.precision.d7_d_only_learnability.io_util import write_json
from experiments.precision.d7_d_only_learnability.paths import (
    D2_OUT,
    MANIFEST_045,
    MEMORIZE_N_TRAJ,
    OUT,
    OVERFIT_N_WINDOWS,
    WINDOW,
)
from models.m111_checkpoint import HANDOFF
from training.m111_dataset import build_samples, chunk_episode, load_episode_npz


PRIORITY_TAGS = (
    "CORRECT_DTHETA",
    "DZ_INWARD_SLIP",
    "CORRECT_DZ_INWARD",
    "SETTLE_HOLD",
    "ENTRY_HOLD",
    "RESTORE_DOWN",
    "RUN_PRECISION",
    "TRANSITION",
    "HANDOFF",
)


def _ranges(n: int) -> list[tuple[int, int]]:
    if n <= WINDOW:
        return [(0, n)]
    out = []
    start = 0
    while start < n:
        end = min(start + WINDOW, n)
        if end == n and (end - start) < WINDOW and start > 0:
            out.append((max(0, n - WINDOW), n))
            break
        out.append((start, end))
        if end >= n:
            break
        start = end
    return out


def _tag_window(phases: list[str], tokens: np.ndarray) -> list[str]:
    tags = []
    for p in PRIORITY_TAGS:
        if p == "TRANSITION":
            if any(phases[i] != phases[i - 1] for i in range(1, len(phases))):
                tags.append(p)
        elif p == "HANDOFF":
            if any(int(tokens[i]) == HANDOFF for i in range(len(tokens))):
                tags.append(p)
        elif any(x == p for x in phases):
            tags.append(p)
    return tags


def select_overfit_windows(n: int = OVERFIT_N_WINDOWS) -> tuple[list[dict[str, Any]], dict]:
    """Stratified fixed windows from train split only."""
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    base = build_samples(man, split="train", scheme="natural", dataset_root=D2_OUT, window=WINDOW)
    # Annotate each sample with tags via parallel range rebuild
    train_rows = [r for r in man["trajectories"] if r["split"] == "train"]
    annotated: list[dict] = []
    si = 0
    for row in train_rows:
        ep = load_episode_npz(D2_OUT, row["npz_relpath"])
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        phases = [str(p) for p in z["phases_coarse"]]
        tokens = np.asarray(z["tokens"], np.int64)
        chunks = chunk_episode(ep, window=WINDOW)
        ranges = _ranges(ep["observations"].shape[0])
        assert len(chunks) == len(ranges)
        for (a, b), _ch in zip(ranges, chunks):
            s = dict(base[si])
            si += 1
            ph = phases[a:b]
            tok = tokens[a:b]
            tags = _tag_window(ph, tok)
            s["d7_tags"] = tags
            s["d7_traj_id"] = row["traj_id"]
            s["d7_family"] = row.get("family")
            s["d7_start"] = int(a)
            s["d7_end"] = int(b)
            s["d7_phases"] = sorted(set(ph))
            annotated.append(s)
    assert si == len(base)

    # Greedy cover: ensure each priority tag appears, then fill
    selected: list[dict] = []
    used = set()
    need = {t: 4 for t in ("CORRECT_DTHETA", "DZ_INWARD_SLIP", "CORRECT_DZ_INWARD", "TRANSITION", "HANDOFF")}
    need.update({t: 3 for t in ("SETTLE_HOLD", "ENTRY_HOLD", "RESTORE_DOWN", "RUN_PRECISION")})

    def pick(pred):
        for i, s in enumerate(annotated):
            if i in used:
                continue
            if pred(s):
                used.add(i)
                selected.append(s)
                return True
        return False

    for tag, k in need.items():
        for _ in range(k):
            if len(selected) >= n:
                break
            pick(lambda s, t=tag: t in s["d7_tags"])

    # Ensure each family appears, then fill remaining with diversity
    fam_counts: dict[str, int] = defaultdict(int)
    for s in selected:
        fam_counts[str(s.get("d7_family"))] += 1
    for fam in ("DTHETA", "COMBINED", "DZ_ONLY", "MASS_FRIC"):
        while fam_counts[fam] < 4 and len(selected) < n:
            if not pick(lambda s, f=fam: str(s.get("d7_family")) == f):
                break
            fam_counts[fam] += 1
    for i, s in enumerate(annotated):
        if len(selected) >= n:
            break
        if i in used:
            continue
        fam = str(s.get("d7_family"))
        if fam_counts[fam] < n // 4 + 2:
            used.add(i)
            selected.append(s)
            fam_counts[fam] += 1
    for i, s in enumerate(annotated):
        if len(selected) >= n:
            break
        if i not in used:
            used.add(i)
            selected.append(s)

    selected = selected[:n]
    meta = {
        "n": len(selected),
        "tag_counts": dict(Counter_tags(selected)),
        "family_counts": dict(Counter_fam(selected)),
        "traj_ids": sorted({s["d7_traj_id"] for s in selected}),
        "note": "Fixed train-only windows for in-sample overfit; not used for val selection.",
    }
    write_json(
        OUT / "OVERFIT_WINDOW_PANEL.json",
        {
            "meta": meta,
            "windows": [
                {
                    "traj_id": s["d7_traj_id"],
                    "family": s["d7_family"],
                    "start": s["d7_start"],
                    "end": s["d7_end"],
                    "tags": s["d7_tags"],
                    "phases": s["d7_phases"],
                }
                for s in selected
            ],
        },
    )
    return selected, meta


def Counter_tags(selected):
    from collections import Counter

    c = Counter()
    for s in selected:
        for t in s["d7_tags"]:
            c[t] += 1
    return c


def Counter_fam(selected):
    from collections import Counter

    return Counter(str(s.get("d7_family")) for s in selected)


def select_memorize_trajectories(n: int = MEMORIZE_N_TRAJ) -> tuple[list[dict], list[dict], dict]:
    """4–8 full train trajectories covering all D families; return traj rows + all windows."""
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by_fam: dict[str, list] = defaultdict(list)
    for r in train:
        by_fam[str(r.get("family"))].append(r)

    # Prefer diversity: pick trajs that cover DTHETA / slip when possible
    chosen: list[dict] = []
    families = ["DTHETA", "COMBINED", "DZ_ONLY", "MASS_FRIC"]
    # round-robin 2 each if available
    for fam in families:
        pool = by_fam.get(fam) or []
        # score: prefer having CORRECT_DTHETA or DZ_INWARD_SLIP
        scored = []
        for r in pool:
            z = np.load(D2_OUT / r["npz_relpath"], allow_pickle=True)
            phases = set(str(p) for p in z["phases_coarse"])
            score = ("CORRECT_DTHETA" in phases) * 2 + ("DZ_INWARD_SLIP" in phases)
            scored.append((score, int(z["raw_actions"].shape[0]), r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        for _, _, r in scored[:2]:
            if len(chosen) < n and r["traj_id"] not in {c["traj_id"] for c in chosen}:
                chosen.append(r)

    while len(chosen) < n and len(chosen) < len(train):
        for r in train:
            if r["traj_id"] not in {c["traj_id"] for c in chosen}:
                chosen.append(r)
                break

    chosen = chosen[:n]
    # Build windows only for these trajs
    samples = build_samples(man, split="train", scheme="natural", dataset_root=D2_OUT, window=WINDOW)
    # Filter by traj: rebuild annotated and filter
    train_rows = [r for r in man["trajectories"] if r["split"] == "train"]
    want = {r["traj_id"] for r in chosen}
    selected_windows: list[dict] = []
    si = 0
    for row in train_rows:
        ep = load_episode_npz(D2_OUT, row["npz_relpath"])
        ranges = _ranges(ep["observations"].shape[0])
        for a, b in ranges:
            s = dict(samples[si])
            si += 1
            if row["traj_id"] in want:
                s["d7_traj_id"] = row["traj_id"]
                s["d7_family"] = row.get("family")
                s["d7_start"] = int(a)
                s["d7_end"] = int(b)
                selected_windows.append(s)
    assert si == len(samples)

    meta = {
        "n_traj": len(chosen),
        "n_windows": len(selected_windows),
        "families": {f: sum(1 for r in chosen if r.get("family") == f) for f in families},
        "traj_ids": [r["traj_id"] for r in chosen],
        "n_steps": [int(np.load(D2_OUT / r["npz_relpath"], allow_pickle=True)["raw_actions"].shape[0]) for r in chosen],
    }
    write_json(OUT / "MEMORIZE_TRAJ_PANEL.json", {"meta": meta, "trajectories": chosen})
    return chosen, selected_windows, meta
