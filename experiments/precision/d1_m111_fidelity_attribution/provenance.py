"""Pinned source provenance for D1 (read-only inspection)."""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.paths import (
    D0_OUT,
    M111_META,
    M111_PROTOS,
    OUT,
    RHO_BASELINE,
    ROOT,
)


def _sha16(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_provenance(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    import data_generation.oracles.precision.fsm as fsm
    import data_generation.oracles.precision.state as st
    import data_generation.oracles.precision.state_machine as sm

    cfg_mod = Path(inspect.getfile(st))
    sm_mod = Path(inspect.getfile(sm))
    fsm_mod = Path(inspect.getfile(fsm))
    meta = json.loads(M111_META.read_text(encoding="utf-8")) if M111_META.is_file() else {}
    book = np.load(M111_PROTOS) if M111_PROTOS.is_file() else None
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "D1_m111_fidelity_attribution",
        "parent_experiment": {
            "name": "D0_m111_oracle_expressivity",
            "out": str(D0_OUT.relative_to(ROOT)).replace("\\", "/"),
            "ic_panel": str((D0_OUT / "IC_PANEL.json").relative_to(ROOT)).replace("\\", "/"),
            "exp2_paired": str((D0_OUT / "EXP2_PAIRED.csv").relative_to(ROOT)).replace("\\", "/"),
        },
        "oracle": {
            "entry": "data_generation.oracles.precision.state_machine.run_precision",
            "plan_id": "D",
            "config_class": "PrecisionConfig",
            "pinned_defaults": {
                "use_explicit_fsm": True,
                "use_support_transfer_dx": True,
                "use_verified_lateral_fallback": False,
                "allow_mid_precision_reconfigure": False,
                "use_goal_driven_slip": True,
                "evaluate_handoff": True,
                "force_precision": False,
                "admit_success_key": "SUCCESS_NEW",
            },
            "modules": {
                "state.py": {
                    "path": str(cfg_mod.relative_to(ROOT)).replace("\\", "/"),
                    "sha16": _sha16(cfg_mod),
                },
                "state_machine.py": {
                    "path": str(sm_mod.relative_to(ROOT)).replace("\\", "/"),
                    "sha16": _sha16(sm_mod),
                },
                "fsm.py": {
                    "path": str(fsm_mod.relative_to(ROOT)).replace("\\", "/"),
                    "sha16": _sha16(fsm_mod),
                },
            },
        },
        "m111": {
            "meta_path": str(M111_META.relative_to(ROOT)).replace("\\", "/"),
            "meta_sha16": _sha16(M111_META),
            "prototypes_path": str(M111_PROTOS.relative_to(ROOT)).replace("\\", "/"),
            "prototypes_sha16": _sha16(M111_PROTOS),
            "M": int(meta.get("M") or (0 if book is None else book.shape[0])),
            "handoff_id": meta.get("handoff_id"),
            "residual_rho_frozen": meta.get("residual_rho"),
            "expected_rho_baseline": RHO_BASELINE,
            "cand_id": meta.get("cand_id"),
            "note": "Part5 rho>0.35 variants are in-memory diagnostic budgets only; prototypes fixed.",
        },
        "constraints": {
            "modified_oracle": False,
            "modified_codebook": False,
            "modified_p47t_p64_ckpts": False,
            "trained_transformer": False,
            "touched_sealed_p64_panel": False,
        },
        **(extra or {}),
    }


def write_provenance(payload: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "PROVENANCE.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
