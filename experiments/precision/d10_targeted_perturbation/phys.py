"""Normalized physical-state descriptors (not Oracle FSM phases)."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import sample_state


PHYS_DIMS = (
    "dtheta_n",
    "epos_n",
    "edx_n",
    "edy_n",
    "edz_n",
    "bilateral",
    "fn_asym",
    "v_rel_n",
    "w_rel_n",
)


def sample_phys(sim) -> dict[str, Any]:
    s = sample_state(sim)
    e_signed = [float(x) for x in s["e_signed_mm"]]
    while len(e_signed) < 3:
        e_signed.append(0.0)
    fn_l = float(s["fn_L"])
    fn_r = float(s["fn_R"])
    fn_tot = max(1e-6, float(s["fn_tot"]))
    return {
        "dtheta_deg": float(s["e_theta_deg"]),
        "e_pos_mm": float(s["e_pos_mm"]),
        "e_signed_mm": e_signed[:3],
        "bilateral": bool(s["bilateral"]),
        "fn_L": fn_l,
        "fn_R": fn_r,
        "fn_tot": float(s["fn_tot"]),
        "fn_asym": abs(fn_l - fn_r) / fn_tot,
        "v_rel_norm": float(s["v_rel_norm"]),
        "w_rel_norm": float(s["w_rel_norm"]),
    }


def phys_to_vec(p: dict[str, Any]) -> np.ndarray:
    e = p.get("e_signed_mm") or [0.0, 0.0, 0.0]
    return np.asarray(
        [
            float(p.get("dtheta_deg") or 0.0) / 30.0,
            float(p.get("e_pos_mm") or 0.0) / 20.0,
            float(e[0]) / 10.0,
            float(e[1]) / 10.0,
            float(e[2]) / 10.0,
            1.0 if p.get("bilateral") else 0.0,
            float(p.get("fn_asym") or 0.0),
            float(p.get("v_rel_norm") or 0.0) / 0.5,
            float(p.get("w_rel_norm") or 0.0) / 2.0,
        ],
        np.float64,
    )


def stack_phys(rows: list[dict]) -> np.ndarray:
    if not rows:
        return np.zeros((0, len(PHYS_DIMS)), np.float64)
    return np.stack([phys_to_vec(r) for r in rows], axis=0)
