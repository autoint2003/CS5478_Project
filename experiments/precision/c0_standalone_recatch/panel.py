"""Independent Class-C development panel from physical impact roots (not only SUCCESS_NEW experts).

Roots are genuine ball-impact + sustained-detach ICs from the scale-50 Plan-C search corpus.
Sealed P64 Class-C lineages are excluded and never modified.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from experiments.precision.c0_standalone_recatch.paths import ACCEPTED_DIR, P64_STEP4, ROOT_DIR, SEALED_P64_C_TAGS


def sealed_p64_c_ids() -> list[str]:
    """Read sealed P64 Class-C traj ids (read-only)."""
    if not P64_STEP4.is_file():
        return list(SEALED_P64_C_TAGS)
    blob = json.loads(P64_STEP4.read_text(encoding="utf-8"))
    out = []
    for block in (blob.get("eval_full_per_ic") or blob.get("eval") or {}).values() if isinstance(blob.get("eval_full_per_ic") or blob.get("eval"), dict) else []:
        pass
    # Prefer explicit listing from eval_full_per_ic keys / per-ic rows
    text = json.dumps(blob)
    for tag in SEALED_P64_C_TAGS:
        if tag in text:
            out.append(tag)
    return sorted(set(out)) or list(SEALED_P64_C_TAGS)


def _is_sealed(name: str, sealed: set[str]) -> bool:
    low = name.lower()
    return any(tag.lower() in low for tag in sealed)


def load_roots(*, limit: int | None = 32, seed: int = 5478) -> list[dict[str, Any]]:
    """Load physical roots: cfg + post-impact snap + ref. Prefer non-accepted diversity."""
    sealed = set(sealed_p64_c_ids()) | set(SEALED_P64_C_TAGS)
    roots = sorted(ROOT_DIR.glob("gbi_*__root.pkl"))
    rows: list[dict[str, Any]] = []
    for p in roots:
        if _is_sealed(p.name, sealed):
            continue
        raw = pickle.loads(p.read_bytes())
        if not isinstance(raw, dict) or raw.get("snap") is None or raw.get("ref") is None:
            continue
        cfg = raw["cfg"]
        rid = str(cfg.get("config_id") or p.stem.split("__")[0])
        rows.append({
            "ic_id": rid,
            "path": str(p).replace("\\", "/"),
            "cfg": cfg,
            "snap": raw["snap"],          # post-impact detach start (= catch entry)
            "ref": raw["ref"],
            "fingerprint": raw.get("fingerprint"),
            "slip_s": raw.get("slip_s"),
            "airborne_s": raw.get("airborne_s"),
            "source": "scale50_root",
            "was_accepted_expert": False,
        })
    # Mark which roots later became accepted SUCCESS_NEW experts (descriptive only)
    accepted_ids = {p.name.split("__")[0] for p in ACCEPTED_DIR.glob("*.pkl")}
    for r in rows:
        r["was_accepted_expert"] = r["ic_id"] in accepted_ids
    # Deterministic subsample: mix accepted and non-accepted
    import numpy as np

    rng = np.random.default_rng(seed)
    non = [r for r in rows if not r["was_accepted_expert"]]
    acc = [r for r in rows if r["was_accepted_expert"]]
    rng.shuffle(non)
    rng.shuffle(acc)
    if limit is None:
        chosen = non + acc
    else:
        n_non = min(len(non), max(limit // 2, limit - len(acc)))
        n_acc = min(len(acc), limit - n_non)
        chosen = non[:n_non] + acc[:n_acc]
        if len(chosen) < limit:
            rest = [r for r in rows if r not in chosen]
            rng.shuffle(rest)
            chosen += rest[: limit - len(chosen)]
    chosen = sorted(chosen, key=lambda r: r["ic_id"])
    return chosen


def panel_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "n_accepted_expert_roots": int(sum(r["was_accepted_expert"] for r in rows)),
        "n_non_accepted_roots": int(sum(not r["was_accepted_expert"] for r in rows)),
        "ic_ids": [r["ic_id"] for r in rows],
        "sealed_p64_c_excluded": sealed_p64_c_ids(),
        "note": "Panel is physical detach ICs; accepted-expert membership is descriptive only and is not a success label for C0.",
    }
