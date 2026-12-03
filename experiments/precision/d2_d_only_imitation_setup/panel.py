"""Pinned D0+D1 development panel and eligible corpus for the D-only dataset."""

from __future__ import annotations

import json
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d2_d_only_imitation_setup.paths import (
    D0_OUT,
    D1_OUT,
    FAMILIES,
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
    donor_id: str
    oracle_status_stored: str | None = None
    panel_role: str | None = None  # d0_dev | d1_robustness | corpus


def _family(stem: str) -> str:
    for f in FAMILIES + ("DX_ONLY", "DX_DTHETA", "VEL"):
        if f in stem:
            return f
    return "OTHER"


def donor_id(stem: str) -> str:
    m = re.match(
        r"(p3[34]_.+?)_(DTHETA|DZ_ONLY|COMBINED|MASS_FRIC|DX_ONLY|DX_DTHETA|VEL)_",
        stem,
    )
    if m:
        return m.group(1)
    # fallback: strip trailing regime-ish suffix
    parts = stem.split("_")
    return "_".join(parts[:4]) if len(parts) >= 4 else stem


def _load_p64_heldout() -> set[str]:
    out = set(P64_HELDOUT_D)
    if P64_STEP4.is_file():
        blob = json.loads(P64_STEP4.read_text(encoding="utf-8"))
        for r in blob.get("eval_full_per_ic") or []:
            if r.get("skill") == "D":
                out.add(str(r["traj_id"]))
    return out


def load_json_panel(path: Path, role: str) -> list[DIC]:
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for r in blob["ics"]:
        rows.append(
            DIC(
                traj_id=r["traj_id"],
                family=r.get("family") or _family(r["traj_id"]),
                source=r.get("source") or "unknown",
                path=r["path"],
                n_stored_actions=int(r.get("n_stored_actions") or 0),
                donor_id=donor_id(r["traj_id"]),
                oracle_status_stored=r.get("oracle_status_stored"),
                panel_role=role,
            )
        )
    return rows


def load_dev_panel_20() -> list[DIC]:
    """Exact D0(12) + D1 robustness(8) development ICs."""
    d0 = load_json_panel(D0_OUT / "IC_PANEL.json", "d0_dev")
    d1 = load_json_panel(D1_OUT / "IC_ROBUSTNESS.json", "d1_robustness")
    return d0 + d1


def diagnostic_blocked_ids() -> set[str]:
    ids = {d.traj_id for d in load_dev_panel_20()}
    ids |= _load_p64_heldout()
    fails = D1_OUT / "IC_FAILURES.json"
    if fails.is_file():
        blob = json.loads(fails.read_text(encoding="utf-8"))
        ids |= {r["traj_id"] for r in blob.get("ics") or []}
    return ids


def discover_corpus(*, exclude: set[str] | None = None) -> list[DIC]:
    blocked = diagnostic_blocked_ids() | set(exclude or ())
    rows: list[DIC] = []
    for src, folder in (("p34_p1", P34_P1), ("p33", P33_ICS)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.pkl")):
            if p.stem in blocked:
                continue
            fam = _family(p.stem)
            if fam not in FAMILIES:
                continue
            blob = pickle.loads(p.read_bytes())
            if "capture" not in blob or "ref" not in blob:
                continue
            acts = blob.get("actions")
            n = int(len(np.asarray(acts))) if acts is not None else 0
            rows.append(
                DIC(
                    traj_id=p.stem,
                    family=fam,
                    source=src,
                    path=str(p).replace("\\", "/"),
                    n_stored_actions=n,
                    donor_id=donor_id(p.stem),
                    oracle_status_stored=blob.get("oracle_status"),
                    panel_role="corpus",
                )
            )
    return rows


def load_ic_blob(dic: DIC) -> dict[str, Any]:
    return pickle.loads(Path(dic.path).read_bytes())


def write_panel(name: str, panel: list[DIC], extra: dict | None = None) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    payload = {
        "seed": SEED,
        "n": len(panel),
        "by_family": dict(Counter(d.family for d in panel)),
        "by_donor": dict(Counter(d.donor_id for d in panel)),
        "ics": [asdict(d) for d in panel],
        **(extra or {}),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def donor_disjoint_splits(
    corpus: list[DIC],
    *,
    seed: int = SEED,
    frac_train: float = 0.70,
    frac_val: float = 0.15,
) -> dict[str, list[DIC]]:
    """Assign entire donors to one split; stratify donors by majority family."""
    rng = np.random.default_rng(seed)
    by_donor: dict[str, list[DIC]] = defaultdict(list)
    for d in corpus:
        by_donor[d.donor_id].append(d)

    # donor → majority family
    donor_fam: dict[str, str] = {}
    for did, rows in by_donor.items():
        counts = Counter(r.family for r in rows)
        donor_fam[did] = counts.most_common(1)[0][0]

    fam_donors: dict[str, list[str]] = defaultdict(list)
    for did, fam in donor_fam.items():
        fam_donors[fam].append(did)

    assign: dict[str, str] = {}
    for fam, donors in fam_donors.items():
        donors = list(donors)
        rng.shuffle(donors)
        n = len(donors)
        n_train = max(1, int(round(n * frac_train))) if n >= 3 else max(1, n - 2)
        n_val = max(0, int(round(n * frac_val))) if n >= 3 else (1 if n >= 2 else 0)
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        n_test = n - n_train - n_val
        if n >= 3 and n_test < 1:
            # steal one from train
            n_train = max(1, n_train - 1)
            n_test = n - n_train - n_val
        chunks = [
            ("train", donors[:n_train]),
            ("val", donors[n_train : n_train + n_val]),
            ("test", donors[n_train + n_val :]),
        ]
        for split, ids in chunks:
            for did in ids:
                assign[did] = split

    out: dict[str, list[DIC]] = {"train": [], "val": [], "test": []}
    for d in corpus:
        out[assign[d.donor_id]].append(d)
    return out
