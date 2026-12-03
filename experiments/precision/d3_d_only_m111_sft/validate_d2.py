"""Step 0 — validate D2 artifacts before any training."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d3_d_only_m111_sft.io_util import write_json
from experiments.precision.d3_d_only_m111_sft.paths import (
    CORPUS,
    D2_OUT,
    MANIFEST_035,
    MANIFEST_045,
    OUT,
    P64_HELDOUT_D,
    RHO_A,
    RHO_B,
)
from models.m111_checkpoint import build_m111, load_m111_book


def _load_diag_ids() -> set[str]:
    ids = set(P64_HELDOUT_D)
    for rel in (
        "d0_m111_oracle_expressivity/IC_PANEL.json",
        "d1_m111_fidelity_attribution/IC_ROBUSTNESS.json",
        "d1_m111_fidelity_attribution/IC_FAILURES.json",
    ):
        p = D2_OUT.parent / rel
        if p.is_file():
            blob = json.loads(p.read_text(encoding="utf-8"))
            ids |= {r["traj_id"] for r in blob.get("ics") or []}
    return ids


def validate_d2() -> dict[str, Any]:
    critical: list[str] = []
    warnings: list[str] = []
    if not MANIFEST_035.is_file() or not MANIFEST_045.is_file():
        critical.append("missing SFT manifests")
        payload = {"ok": False, "critical": critical}
        write_json(OUT / "STEP0_VALIDATION.json", payload)
        return payload

    m35 = json.loads(MANIFEST_035.read_text(encoding="utf-8"))
    m45 = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    t35 = m35["trajectories"]
    t45 = m45["trajectories"]

    key35 = [(r["traj_id"], r["split"], r["donor_id"]) for r in t35]
    key45 = [(r["traj_id"], r["split"], r["donor_id"]) for r in t45]
    if key35 != key45:
        critical.append("rho=0.35 and 0.45 manifests do not share identical traj/split/donor order")

    # NPZ presence + raw actions
    for label, rows in (("0.35", t35), ("0.45", t45)):
        for r in rows:
            p = D2_OUT / r["npz_relpath"]
            if not p.is_file():
                critical.append(f"missing npz {label}: {r['npz_relpath']}")
                continue
            z = np.load(p, allow_pickle=True)
            if "raw_actions" not in z.files:
                critical.append(f"raw_actions missing in {r['npz_relpath']}")
            if "observations" not in z.files or z["observations"].shape[1] != 39:
                critical.append(f"bad obs in {r['npz_relpath']}")
            if "phases_coarse" in z.files:
                # ensure phases not required as inputs — just present diagnostically
                pass

    # Donor-disjoint
    donor_splits: dict[str, set[str]] = defaultdict(set)
    for r in t35:
        donor_splits[r["donor_id"]].add(r["split"])
    leaky = {d: sorted(s) for d, s in donor_splits.items() if len(s) > 1}
    if leaky:
        critical.append(f"donor leakage across splits: {leaky}")

    # Exclusions
    blocked = _load_diag_ids()
    overlap = sorted({r["traj_id"] for r in t35} & blocked)
    if overlap:
        critical.append(f"diagnostic/P64 ICs present in train corpus: {overlap}")

    # Live res_cap
    book, rho_meta, _ = load_m111_book()
    device = torch.device("cpu")
    ma = build_m111(book, device, rho=RHO_A)
    mb = build_m111(book, device, rho=RHO_B)
    if abs(float(ma.res_cap) - RHO_A) > 1e-12:
        critical.append(f"Model A live res_cap={ma.res_cap} != {RHO_A}")
    if abs(float(mb.res_cap) - RHO_B) > 1e-12:
        critical.append(f"Model B live res_cap={mb.res_cap} != {RHO_B}")

    # Corpus path map
    if not CORPUS.is_file():
        critical.append("CORPUS_CANDIDATES.json missing")
        path_map = {}
    else:
        corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        path_map = {r["traj_id"]: r["path"] for r in corpus["ics"]}
        missing_paths = [r["traj_id"] for r in t35 if r["traj_id"] not in path_map]
        if missing_paths:
            critical.append(f"IC paths missing for {len(missing_paths)} trajs")

    by_split = {
        s: sum(1 for r in t35 if r["split"] == s) for s in ("train", "val", "test")
    }
    payload = {
        "ok": len(critical) == 0,
        "critical": critical,
        "warnings": warnings,
        "n_traj": len(t35),
        "by_split": by_split,
        "identical_traj_keys": key35 == key45,
        "donor_disjoint": len(leaky) == 0,
        "diag_p64_overlap": overlap,
        "live_res_cap": {"A": float(ma.res_cap), "B": float(mb.res_cap)},
        "frozen_meta_rho": np.asarray(rho_meta).tolist(),
        "n_ic_paths": len(path_map),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "STEP0_VALIDATION.json", payload)
    write_json(OUT / "IC_PATH_MAP.json", path_map)
    return payload
