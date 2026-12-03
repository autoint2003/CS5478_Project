"""Load the pinned D0 development panel and select extra robustness ICs."""

from __future__ import annotations

import csv
import json
import pickle
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.paths import (
    D0_OUT,
    D0_RAW_ONLY_FAILS,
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
    oracle_status_stored: str | None = None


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


def load_d0_panel() -> list[DIC]:
    path = D0_OUT / "IC_PANEL.json"
    if not path.is_file():
        raise FileNotFoundError(f"D0 panel missing: {path}")
    blob = json.loads(path.read_text(encoding="utf-8"))
    return [DIC(**row) for row in blob["ics"]]


def load_d0_failures() -> list[str]:
    """Prefer live EXP2_PAIRED.csv; fall back to pinned D0_RAW_ONLY_FAILS."""
    csv_path = D0_OUT / "EXP2_PAIRED.csv"
    if csv_path.is_file():
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        fails = [
            r["traj_id"]
            for r in rows
            if str(r.get("raw_SUCCESS_NEW")) == "1" and str(r.get("enc_SUCCESS_NEW")) != "1"
        ]
        if fails:
            return fails
    return list(D0_RAW_ONLY_FAILS)


def discover_pool(*, exclude: set[str] | None = None) -> list[DIC]:
    blocked = _load_p64_heldout() | set(exclude or ())
    rows: list[DIC] = []
    for src, folder in (("p34_p1", P34_P1), ("p33", P33_ICS)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.pkl")):
            if p.stem in blocked:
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


def select_robustness_panel(
    *,
    exclude_ids: set[str],
    n_per_family: dict[str, int] | None = None,
    seed: int = SEED + 1,
) -> list[DIC]:
    """Independent development ICs, excluding D0 panel and P64 held-out."""
    n_per_family = n_per_family or {
        "DTHETA": 2,
        "DZ_ONLY": 2,
        "COMBINED": 2,
        "MASS_FRIC": 2,
    }
    rng = np.random.default_rng(seed)
    pool = discover_pool(exclude=exclude_ids | _load_p64_heldout())
    by: dict[str, list[DIC]] = defaultdict(list)
    for r in pool:
        by[r.family].append(r)
    selected: list[DIC] = []
    for fam, need in n_per_family.items():
        cands = list(by.get(fam) or [])
        if not cands:
            continue
        cands.sort(key=lambda d: d.n_stored_actions)
        # Prefer mid-length trajectories for throughput.
        mid = cands[len(cands) // 4 : max(len(cands) // 4 + 1, 3 * len(cands) // 4)]
        rng.shuffle(mid)
        pick = mid[:need]
        if len(pick) < need:
            rest = [c for c in cands if c not in pick]
            rng.shuffle(rest)
            pick.extend(rest[: need - len(pick)])
        selected.extend(pick[:need])
    return selected


def load_ic_blob(dic: DIC) -> dict[str, Any]:
    return pickle.loads(Path(dic.path).read_bytes())


def write_panel(name: str, panel: list[DIC], extra: dict | None = None) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    payload = {
        "seed": SEED,
        "excluded_p64_heldout_d": sorted(_load_p64_heldout()),
        "n": len(panel),
        "by_family": dict(Counter(d.family for d in panel)),
        "ics": [asdict(d) for d in panel],
        **(extra or {}),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
