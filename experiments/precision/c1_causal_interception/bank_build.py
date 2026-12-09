"""Build post-recatch state bank by replaying catch tapes with checkpoints."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import dynamic_catch_sequence
from data_generation.oracles.plan_c.future_trajectory import (
    hold_action,
    pad_bilateral,
    record_no_intervention_future,
)
from data_generation.oracles.plan_c.expert_search import search_catch
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c1_causal_interception.controllers import capture_bank_state
from experiments.precision.c1_causal_interception.planner import plan_interception
from experiments.precision.c1_causal_interception.paths import STABLE_HOLD_S
from training.recovery_execution import restore_ballistic


def _replay_capture_bank(sim, snap, actions: list, *, meta_base: dict) -> list[dict]:
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    entries = []
    saw_first = False
    bil_run = 0.0
    DT = 0.02
    for i, a in enumerate(actions):
        step_legal(sim, np.asarray(a, np.float32))
        pb = pad_bilateral(sim)
        if latched(sim):
            break
        if pb["bilateral"] and not saw_first:
            saw_first = True
            entries.append(capture_bank_state(sim, meta={**meta_base, "phase": "first_bilateral", "step": i}))
            bil_run = DT
        elif pb["bilateral"]:
            bil_run += DT
            if bil_run < STABLE_HOLD_S and len([e for e in entries if e["meta"]["phase"] == "early_unstable"]) < 1:
                entries.append(capture_bank_state(sim, meta={**meta_base, "phase": "early_unstable", "step": i}))
            if bil_run + 1e-9 >= STABLE_HOLD_S and not any(e["meta"]["phase"] == "stable_recatch" for e in entries):
                entries.append(capture_bank_state(sim, meta={
                    **meta_base, "phase": "stable_recatch", "step": i, "stable_recatch": True,
                }))
        else:
            bil_run = 0.0
    # pre-lift: short hold if bilateral
    if pad_bilateral(sim)["bilateral"] and not latched(sim):
        for _ in range(5):
            step_legal(sim, hold_action(1.0))
        if pad_bilateral(sim)["bilateral"] and not latched(sim):
            entries.append(capture_bank_state(sim, meta={**meta_base, "phase": "pre_lift", "stable_recatch": True}))
    # mark failure donors
    for e in entries:
        e["meta"]["failed_after_contact"] = bool(
            e["meta"].get("phase") in ("first_bilateral", "early_unstable")
            and not any(x["meta"].get("phase") == "stable_recatch" for x in entries)
        )
        e["meta"]["airborne_recatch"] = True
    return entries


def collect_from_root(sim, snap, ref, *, ic_id: str, rng: np.random.Generator) -> list[dict]:
    """Collect bank entries from O-search best tape and causal-P single tape (success and fail)."""
    all_e: list[dict] = []
    # Causal P
    future = None
    restore_ballistic(sim, snap)
    plan = plan_interception(sim, source="causal_P2", future=None)
    if plan["params"] is not None:
        catch = dynamic_catch_sequence(sim, snap, ref, plan["params"], plan["cand"], horizon_s=0.70)
        acts = list(catch.get("capture_actions") or [])
        meta = {
            "controller": "P",
            "ic_id": ic_id,
            "end_bilateral": bool(catch.get("end_bilateral")),
            "ground_drop": int(catch.get("ground_drop") or 0),
            "donor": "dev",
        }
        if acts and (catch.get("first_bil_t") is not None or catch.get("end_bilateral")):
            all_e.extend(_replay_capture_bank(sim, snap, acts, meta_base=meta))
        elif acts and catch.get("closing_triggered"):
            # failed close — still store late state if any contact
            restore_ballistic(sim, snap)
            restore_drop(sim, None)
            arm(sim)
            for a in acts:
                step_legal(sim, np.asarray(a, np.float32))
                if pad_bilateral(sim)["any_pad"]:
                    all_e.append(capture_bank_state(sim, meta={
                        **meta, "phase": "early_unstable", "airborne_recatch": False,
                        "failed_after_contact": True,
                    }))
                    break

    # Privileged O best (single best tape after search)
    search = search_catch(sim, snap, ref, rng=rng, max_rollouts=12)
    best = search.get("best")
    if best is not None:
        acts = list(best.get("capture_actions") or [])
        meta = {
            "controller": "O",
            "ic_id": ic_id,
            "end_bilateral": bool(best.get("end_bilateral")),
            "ground_drop": int(best.get("ground_drop") or 0),
            "donor": "dev",
        }
        if acts and (best.get("first_bil_t") is not None or best.get("end_bilateral")):
            all_e.extend(_replay_capture_bank(sim, snap, acts, meta_base=meta))
    return all_e
