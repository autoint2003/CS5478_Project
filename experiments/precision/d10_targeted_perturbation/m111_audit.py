"""Part C4 — M111 rho=0.45 expressivity on targeted Oracle actions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d10_targeted_perturbation.io_util import write_json
from experiments.precision.d10_targeted_perturbation.paths import OUT, RHO


def audit_m111_bank(bank: dict) -> dict[str, Any]:
    codec = M111Codec.load(rho=RHO)
    wlinfs = []
    outside = []
    per_ch = []
    n_steps = 0
    for row in bank["rows"]:
        z = np.load(OUT / row["npz_relpath"], allow_pickle=True)
        raw = np.asarray(z["actions"], np.float32)
        for a in raw:
            info = codec.encode_decode(a)
            wlinfs.append(float(info["wlinf"]))
            outside.append(bool(info["outside_all_balls"]))
            per_ch.append(np.abs(info["err"]))
            n_steps += 1
    per_ch_arr = np.stack(per_ch, axis=0) if per_ch else np.zeros((0, 7))
    out = {
        "rho": RHO,
        "n_steps": n_steps,
        "frac_outside_all_balls": float(np.mean(outside)) if outside else None,
        "mean_wlinf": float(np.mean(wlinfs)) if wlinfs else None,
        "p95_wlinf": float(np.percentile(wlinfs, 95)) if wlinfs else None,
        "mean_abs_err_per_channel": per_ch_arr.mean(axis=0).tolist() if len(per_ch_arr) else None,
        "bank_success_frac": (
            float(bank["n_success"] / max(1, bank["n"])) if bank.get("n") else None
        ),
        "note": (
            "Same physical perturbation schedule as targeted bank; "
            "encoded-Oracle CL not re-simulated here — bank SUCCESS_NEW is raw Oracle."
        ),
    }
    write_json(OUT / "M111_EXPRESSIVITY_AUDIT.json", out)
    return out
