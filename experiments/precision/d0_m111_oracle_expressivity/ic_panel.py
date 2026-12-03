"""Development D IC panel: stratified, excludes the P64 held-out D set."""

from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d0_m111_oracle_expressivity.paths import (
    OUT,
    P33_ICS,
    P34_P1,
    P64_HELDOUT_D,
    P64_STEP4,
    SEED,
)


@dataclass
class DIC:
    traj_id: str
    family: str
    source: str
    path: str
    n_stored_actions: int
    oracle_status_stored: str | None


def _family(stem: str) -> str:
    for f in ("DTHETA", "DX_ONLY", "DZ_ONLY", "COMBINED", "DX_DTHETA", "MASS_FRIC", "VEL"):
        if f in stem:
            return f
    return "OTHER"


def _load_p64_heldout() -> set[str]:
    out = set(P64_HELDOUT_D)
    if P64_STEP4.is_file():
        blob = json.loads(P64_STEP4.read_text(encoding="utf-8"))
        for r in blob.get("eval_full_per_ic") or []:
            if r.get("skill") == "D":
                out.add(str(r["traj_id"]))
    return out


def discover_pool() -> list[DIC]:
    blocked = _load_p64_heldout()
    rows: list[DIC] = []
    for src, folder in (("p34_p1", P34_P1), ("p33", P33_ICS)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.pkl")):
            if p.stem in blocked:
                continue
            # Avoid substring collisions with blocked IDs
            if any(b == p.stem for b in blocked):
                continue
            blob = pickle.loads(p.read_bytes())
            if "capture" not in blob or "ref" not in blob:
                continue
            acts = blob.get("actions")
            n = int(len(np.asarray(acts))) if acts is not None else 0
            rows.append(
                DIC(
                    traj_id=p.stem,
                    family=_family(p.stem),
                    source=src,
                    path=str(p).replace("\\", "/"),
                    n_stored_actions=n,
                    oracle_status_stored=blob.get("oracle_status"),
                )
            )
    return rows


def select_panel(
    *,
    n_per_family: dict[str, int] | None = None,
    seed: int = SEED,
) -> list[DIC]:
    """Stratified development panel.

    Default: 4 DTHETA, 3 DZ_ONLY, 3 COMBINED, 2 MASS_FRIC (12 total).
    Prefers shorter stored tapes within each family for throughput, while
    keeping at least one longer trajectory per non-DTHETA family for horizon
    diagnostics.
    """
    n_per_family = n_per_family or {
        "DTHETA": 4,
        "DZ_ONLY": 3,
        "COMBINED": 3,
        "MASS_FRIC": 2,
    }
    rng = np.random.default_rng(seed)
    pool = discover_pool()
    by: dict[str, list[DIC]] = defaultdict(list)
    for r in pool:
        by[r.family].append(r)

    selected: list[DIC] = []
    for fam, need in n_per_family.items():
        cands = list(by.get(fam) or [])
        if not cands:
            continue
        # Sort by length; take a mix of short + one long.
        cands.sort(key=lambda d: d.n_stored_actions)
        pick: list[DIC] = []
        if need >= 1 and cands:
            # longest for horizon
            pick.append(cands[-1])
        short = [c for c in cands[:-1]]
        rng.shuffle(short)
        for c in short:
            if len(pick) >= need:
                break
            pick.append(c)
        # If still short, wrap
        while len(pick) < need and cands:
            for c in cands:
                if c not in pick:
                    pick.append(c)
                if len(pick) >= need:
                    break
            break
        selected.extend(pick[:need])
    return selected


def load_ic_blob(dic: DIC) -> dict[str, Any]:
    return pickle.loads(Path(dic.path).read_bytes())


def write_panel(panel: list[DIC]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "IC_PANEL.json"
    payload = {
        "seed": SEED,
        "excluded_p64_heldout_d": sorted(_load_p64_heldout()),
        "n": len(panel),
        "by_family": dict(Counter(d.family for d in panel)),
        "ics": [asdict(d) for d in panel],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
