"""Part B — targeted perturbation design from learner deviation audit."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from experiments.precision.d9_perturbed_oracle_imitation.perturb import PerturbationSpec
from experiments.precision.d10_targeted_perturbation.io_util import write_json
from experiments.precision.d10_targeted_perturbation.paths import D9_OUT, OBJECT_WEIGHT_N, OUT


def load_d9_protocol() -> dict:
    return json.loads((D9_OUT / "PERTURBATION_PROTOCOL.json").read_text(encoding="utf-8"))


def d9_spec_for_family(fam: str) -> PerturbationSpec:
    proto = load_d9_protocol()
    raw = proto["primary"] if fam in ("DTHETA", "COMBINED") else proto["secondary_slip"]
    # COMBINED may miss DTHETA phase — D9 retried; here prefer slip for DZ/MASS, DTHETA for DTHETA/COMBINED
    if fam == "COMBINED":
        raw = proto["primary"]
    return PerturbationSpec(
        force_N=tuple(raw["force_N"]),
        torque_Nm=tuple(raw.get("torque_Nm") or (0, 0, 0)),
        n_legal_steps=int(raw["n_legal_steps"]),
        trigger_phase_coarse=raw.get("trigger_phase_coarse"),
        label=raw.get("label") or "d9",
    )


def design_targeted_protocol(audit: dict) -> dict[str, Any]:
    """Design family-specific stronger/longer/torque-augmented pulses from deviation modes.

    Train-donor deviation audit drives direction choice — not force-blind scaling.
    """
    by_fam = audit.get("event_counts_by_family") or {}
    w = OBJECT_WEIGHT_N
    # Defaults: modest increase vs D9 (1.0w×5) → 1.5w×8, plus small yaw torque for DTHETA
    protocols = {}
    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        ev = by_fam.get(fam) or {}
        theta_heavy = int(ev.get("first_theta_increase_t") or 0) >= int(ev.get("first_epos_increase_t") or 0)
        contact_heavy = int(ev.get("first_contact_loss_t") or 0) > 0
        if fam == "DTHETA" or (fam == "COMBINED" and theta_heavy):
            # Lateral + yaw torque to induce angular error the learner often worsens
            protocols[fam] = PerturbationSpec(
                force_N=(0.0, 1.5 * w, 0.0),
                torque_Nm=(0.0, 0.0, 0.04),
                n_legal_steps=8,
                trigger_phase_coarse="CORRECT_DTHETA",
                label=f"tgt_lat1.5w_yaw_8_on_DTHETA",
            )
        elif fam in ("DZ_ONLY", "MASS_FRIC") or fam == "COMBINED":
            # Stronger axial pulse, slightly longer — target slip/epos growth
            protocols[fam] = PerturbationSpec(
                force_N=(1.5 * w, 0.0, 0.0),
                torque_Nm=(0.0, 0.0, 0.0),
                n_legal_steps=8 if not contact_heavy else 6,
                trigger_phase_coarse="DZ_INWARD_SLIP",
                label=f"tgt_ax1.5w_8_on_SLIP",
            )
        else:
            protocols[fam] = d9_spec_for_family(fam)

    # Fallback triggers if phase never hits (time-based mid-episode) — documented
    fallback = {
        "if_phase_miss": "retry with start_after=max(40, n_clean//5) same wrench",
        "rationale": (
            "Learner audit: theta-increase and epos-increase dominate early failure; "
            "D9 1.0w×5 barely shifted action_std. Targeted uses 1.5×weight ×8 steps "
            "+ DTHETA yaw torque while keeping FSM alive."
        ),
    }
    payload = {
        "by_family": {k: v.to_dict() for k, v in protocols.items()},
        "fallback": fallback,
        "object_weight_N": w,
        "vs_d9": "1.5w×8 (+yaw on DTHETA) vs D9 1.0w×5; still exogenous xfrc only",
    }
    write_json(OUT / "TARGETED_PERTURBATION_PROTOCOL.json", payload)
    return {"specs": protocols, "meta": payload}


def spec_fn_factory(specs: dict[str, PerturbationSpec], *, use_fallback_start: bool = False):
    def _fn(fam: str, row: dict) -> PerturbationSpec:
        s = specs.get(fam) or specs["DZ_ONLY"]
        if use_fallback_start:
            # mid-ish start without relying on phase
            return PerturbationSpec(
                force_N=s.force_N,
                torque_Nm=s.torque_Nm,
                n_legal_steps=s.n_legal_steps,
                start_after=80,
                trigger_phase_coarse=None,
                label=s.label + "_t80",
            )
        return s

    return _fn
