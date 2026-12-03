"""Pinned provenance for D2."""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d2_d_only_imitation_setup.paths import (
    D0_OUT,
    D1_OUT,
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

    meta = json.loads(M111_META.read_text(encoding="utf-8")) if M111_META.is_file() else {}
    book = np.load(M111_PROTOS) if M111_PROTOS.is_file() else None
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "D2_d_only_imitation_setup",
        "parents": {
            "D0": str(D0_OUT.relative_to(ROOT)).replace("\\", "/"),
            "D1": str(D1_OUT.relative_to(ROOT)).replace("\\", "/"),
        },
        "oracle": {
            "entry": "data_generation.oracles.precision.state_machine.run_precision",
            "plan_id": "D",
            "modules": {
                "state.py": {
                    "path": str(Path(inspect.getfile(st)).relative_to(ROOT)).replace("\\", "/"),
                    "sha16": _sha16(Path(inspect.getfile(st))),
                },
                "state_machine.py": {
                    "path": str(Path(inspect.getfile(sm)).relative_to(ROOT)).replace("\\", "/"),
                    "sha16": _sha16(Path(inspect.getfile(sm))),
                },
                "fsm.py": {
                    "path": str(Path(inspect.getfile(fsm)).relative_to(ROOT)).replace("\\", "/"),
                    "sha16": _sha16(Path(inspect.getfile(fsm))),
                },
            },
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
        },
        "m111": {
            "meta_path": str(M111_META.relative_to(ROOT)).replace("\\", "/"),
            "meta_sha16": _sha16(M111_META),
            "prototypes_path": str(M111_PROTOS.relative_to(ROOT)).replace("\\", "/"),
            "prototypes_sha16": _sha16(M111_PROTOS),
            "M": int(meta.get("M") or (0 if book is None else book.shape[0])),
            "frozen_residual_rho": meta.get("residual_rho"),
            "baseline_rho": RHO_BASELINE,
            "note": "Diagnostic/training target rho may differ; prototypes never regenerated.",
        },
        "constraints": {
            "modified_oracle": False,
            "modified_codebook": False,
            "modified_p47t_p64_ckpts": False,
            "ran_sft": False,
            "ran_ppo": False,
            "touched_sealed_p64_panel": False,
        },
        **(extra or {}),
    }
