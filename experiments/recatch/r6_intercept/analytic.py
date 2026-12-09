"""Frozen analytic post-capture controllers for R6 (no learned stabilization)."""

from __future__ import annotations

from typing import Any

import numpy as np

from controllers.recovery.action_map import TAU_SECURE
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from envs.outcomes.ground_drop import latched
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.precision.c0_standalone_recatch.metrics import hold_survival
from experiments.precision.c2_stabilize_sac.analytic import (
    AnalyticMemory,
    AnalyticParams,
    analytic_action,
    choose_axial,
)
from experiments.recatch.r0_direct_rl.paths import LIFT_TARGET_Z


def simple_damp_action(sim, *, match: float = 0.9, brake: float = 0.7) -> np.ndarray:
    """Minimal grip+relative-motion damping (diagnostic alternative to C2)."""
    k = sample_kin(sim)
    pb = pad_bilateral(sim)
    v_cmd = match * k["v_obj"]
    if pb["bilateral"]:
        v_cmd = (1.0 - brake) * v_cmd
    a = _action_from(sim, v_cmd, np.zeros(3), TAU_SECURE)
    a[6] = 1.0
    return a.astype(np.float32)


def run_analytic_from_live(
    sim,
    *,
    kind: str = "c2",
    run_survival: bool = True,
    max_stab_s: float = 2.0,
    n_sub: int = 10,
) -> dict[str, Any]:
    """Continue from the *live* capture state. Does not restore a snap."""
    out = {
        "kind": kind,
        "stable": False,
        "lift_success": False,
        "survival_12s": False,
        "contact_loss": False,
        "drop_stage": None,
        "steps": 0,
    }
    dt = 0.002 * int(n_sub)
    if kind == "c2":
        mem = AnalyticMemory(s_axial=choose_axial(sim))
        # Start in brake/follow; lift after stable — do not force lift immediately.
        params = AnalyticParams()
        t0 = float(sim.data.time)
        while float(sim.data.time) - t0 < max_stab_s - 1e-9:
            if latched(sim):
                out["drop_stage"] = "stabilize"
                break
            pb = pad_bilateral(sim)
            if not pb["any_pad"]:
                out["contact_loss"] = True
            a = analytic_action(sim, mem, params)
            step_legal_nsub(sim, a, n_sub)
            out["steps"] += 1
            if mem.stable:
                out["stable"] = True
                break
        if out["stable"] and pad_bilateral(sim)["bilateral"] and not latched(sim):
            # Lift
            mem.lift_mode = True
            for _ in range(int(6.0 / dt)):
                if latched(sim):
                    out["drop_stage"] = "lift"
                    break
                pb = pad_bilateral(sim)
                if not pb["bilateral"]:
                    out["contact_loss"] = True
                    out["drop_stage"] = "lift"
                    break
                a = analytic_action(sim, mem, params)
                step_legal_nsub(sim, a, n_sub)
                out["steps"] += 1
                if float(sample_kin(sim)["obj_z"]) >= LIFT_TARGET_Z - 0.02 and pb["bilateral"]:
                    out["lift_success"] = True
                    break
    else:
        # simple damp then lift attempt
        t0 = float(sim.data.time)
        bil_run = 0.0
        while float(sim.data.time) - t0 < max_stab_s - 1e-9:
            if latched(sim):
                out["drop_stage"] = "stabilize"
                break
            pb = pad_bilateral(sim)
            if not pb["any_pad"]:
                out["contact_loss"] = True
            a = simple_damp_action(sim)
            step_legal_nsub(sim, a, n_sub)
            out["steps"] += 1
            if pb["bilateral"]:
                bil_run += dt
            else:
                bil_run = 0.0
            k = sample_kin(sim)
            v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
            if pb["bilateral"] and bil_run >= 0.5 and v_rel <= 0.40:
                out["stable"] = True
                break
        if out["stable"] and pad_bilateral(sim)["bilateral"]:
            for _ in range(int(6.0 / dt)):
                if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                    out["drop_stage"] = "lift"
                    break
                a = simple_damp_action(sim)
                a[2] = min(1.0, a[2] + 0.3)  # bias upward via hand-z channel when possible
                # Prefer explicit world-up via _action_from
                k = sample_kin(sim)
                a = _action_from(sim, np.array([0.0, 0.0, 0.10]), np.zeros(3), TAU_SECURE)
                a[6] = 1.0
                step_legal_nsub(sim, a, n_sub)
                out["steps"] += 1
                if float(sample_kin(sim)["obj_z"]) >= LIFT_TARGET_Z - 0.02:
                    out["lift_success"] = True
                    break

    if out["lift_success"] and pad_bilateral(sim)["bilateral"] and not latched(sim):
        if run_survival:
            hs = hold_survival(sim)
            out["survival_12s"] = bool(hs["survived_12s"])
            if not out["survival_12s"] and hs.get("reason") == "DROP":
                out["drop_stage"] = "hold"
        else:
            ok = True
            for _ in range(25):
                step_legal_nsub(sim, hold_action(1.0), n_sub)
                if latched(sim) or not pad_bilateral(sim)["bilateral"]:
                    ok = False
                    out["drop_stage"] = "hold"
                    break
            out["hold_proxy_ok"] = ok
    return out
