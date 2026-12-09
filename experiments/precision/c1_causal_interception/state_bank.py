"""Part G — Post-recatch state bank from genuine controller events."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from experiments.precision.c1_causal_interception.controllers import capture_bank_state
from experiments.precision.c1_causal_interception.paths import C1_BANK
from training.recovery_execution import restore_ballistic


PHASES = (
    "first_bilateral",
    "early_unstable",
    "stable_recatch",
    "pre_lift",
)


def validate_restore(sim, entry: dict) -> dict[str, Any]:
    """Restore snap only (no ctrl steps). Prefer exact qpos/qvel match; kin is diagnostic."""
    snap = entry["snap"]
    qpos_ref = np.asarray(entry.get("qpos", snap.get("qpos")), float)
    qvel_ref = np.asarray(entry.get("qvel", snap.get("qvel")), float)
    restore_ballistic(sim, snap)
    # Do not step the sim; do not zero object velocity.
    err = {
        "qpos": float(np.max(np.abs(np.asarray(sim.data.qpos, float) - qpos_ref))),
        "qvel": float(np.max(np.abs(np.asarray(sim.data.qvel, float) - qvel_ref))),
    }
    q_ok = err["qpos"] < 1e-9
    v_ok = err["qvel"] < 1e-9
    kin = sample_kin(sim)
    for key in ("p_obj", "p_hand", "v_obj"):
        if key in entry.get("kin", {}):
            err[key] = float(np.linalg.norm(np.asarray(kin[key], float) - np.asarray(entry["kin"][key], float)))
    # Kin can drift slightly after mj_forward contact re-eval; qpos/qvel are the contract.
    pb = pad_bilateral(sim)
    return {
        "ok": bool(q_ok and v_ok),
        "errors": err,
        "bilateral_after": bool(pb["bilateral"]),
        "ground_drop": int(latched(sim)),
        "object_velocity_preserved": bool(v_ok),
        "note": "Contract is exact qpos/qvel restore; kin residuals may be nonzero after mj_forward.",
    }


def save_bank(entries: list[dict[str, Any]], *, split: str) -> Path:
    C1_BANK.mkdir(parents=True, exist_ok=True)
    path = C1_BANK / f"bank_{split}.pkl"
    path.write_bytes(pickle.dumps(entries))
    meta = {
        "split": split,
        "n": len(entries),
        "by_phase": {p: int(sum(1 for e in entries if e.get("meta", {}).get("phase") == p)) for p in PHASES},
        "by_controller": {},
        "by_success": {
            "airborne_recatch": int(sum(1 for e in entries if e.get("meta", {}).get("airborne_recatch"))),
            "stable_recatch": int(sum(1 for e in entries if e.get("meta", {}).get("stable_recatch"))),
            "failed_after_contact": int(sum(1 for e in entries if e.get("meta", {}).get("failed_after_contact"))),
        },
    }
    for e in entries:
        c = e.get("meta", {}).get("controller", "?")
        meta["by_controller"][c] = meta["by_controller"].get(c, 0) + 1
    (C1_BANK / f"bank_{split}_meta.json").write_text(json.dumps(meta, indent=1))
    return path


def bank_stats() -> dict[str, Any]:
    out = {}
    for split in ("train_donors", "eval_donors"):
        mp = C1_BANK / f"bank_{split}_meta.json"
        if mp.is_file():
            out[split] = json.loads(mp.read_text(encoding="utf-8"))
    return out
