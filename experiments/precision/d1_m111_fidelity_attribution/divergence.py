"""First-divergence analysis between paired raw vs M111-encoded trajectories."""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import dim_names
from experiments.precision.d1_m111_fidelity_attribution.instrumentation import StepLog
from experiments.precision.d1_m111_fidelity_attribution.policies import DZ_PHASES

DIMS = dim_names()


def _phys(rec) -> dict:
    return rec.physics or {}


def first_action_error(log: StepLog, eps: float = 1e-8) -> dict[str, Any] | None:
    for r in log.records:
        if r.err is None:
            continue
        abs_e = np.abs(np.asarray(r.err, float).reshape(7))
        if float(np.max(abs_e)) > eps:
            i = int(np.argmax(abs_e))
            return {
                "t": int(r.t),
                "phase": r.phase,
                "phase_coarse": r.phase_coarse,
                "channel": DIMS[i],
                "channel_idx": i,
                "magnitude": float(abs_e[i]),
                "abs_err": [float(x) for x in abs_e],
                "wlinf": float(r.wlinf or 0.0),
                "outside_all_balls": bool(r.outside_all_balls),
                "before_dz": r.phase_coarse not in DZ_PHASES
                and not any(x in DZ_PHASES for x in []),
            }
    return None


def _state_delta(a: dict, b: dict) -> dict[str, float]:
    ea = np.asarray(a.get("e_signed_mm") or [0, 0, 0], float)
    eb = np.asarray(b.get("e_signed_mm") or [0, 0, 0], float)
    va = np.asarray(a.get("v_rel_h") or [0, 0, 0], float)
    vb = np.asarray(b.get("v_rel_h") or [0, 0, 0], float)
    return {
        "de_pos_mm": abs(float(a.get("e_pos_mm") or 0) - float(b.get("e_pos_mm") or 0)),
        "dtheta_deg": abs(float(a.get("dtheta_deg") or 0) - float(b.get("dtheta_deg") or 0)),
        "de_axis_mm": float(np.max(np.abs(ea - eb))),
        "dfn_tot": abs(float(a.get("fn_tot") or 0) - float(b.get("fn_tot") or 0)),
        "dv_rel": float(np.linalg.norm(va - vb)),
        "dv_rel_norm": abs(float(a.get("v_rel_norm") or 0) - float(b.get("v_rel_norm") or 0)),
        "bilateral_disagree": float(
            bool(a.get("bilateral")) != bool(b.get("bilateral"))
        ),
    }


def first_physical_divergence(
    raw: StepLog,
    enc: StepLog,
    *,
    e_pos_mm: float = 0.05,
    theta_deg: float = 0.05,
    fn: float = 0.05,
    v_rel: float = 0.01,
) -> dict[str, Any] | None:
    n = min(len(raw.records), len(enc.records))
    for t in range(n):
        d = _state_delta(_phys(raw.records[t]), _phys(enc.records[t]))
        meaningful = (
            d["de_pos_mm"] >= e_pos_mm
            or d["dtheta_deg"] >= theta_deg
            or d["de_axis_mm"] >= e_pos_mm
            or d["dfn_tot"] >= fn
            or d["dv_rel"] >= v_rel
            or d["bilateral_disagree"] >= 1.0
        )
        if meaningful:
            rr, er = raw.records[t], enc.records[t]
            return {
                "t": t,
                "raw_phase": rr.phase_coarse,
                "enc_phase": er.phase_coarse,
                "delta": d,
                "raw_physics": _phys(rr),
                "enc_physics": _phys(er),
                "before_dz": rr.phase_coarse not in DZ_PHASES
                and er.phase_coarse not in DZ_PHASES,
            }
    return None


def first_contact_or_velocity_divergence(
    raw: StepLog,
    enc: StepLog,
    *,
    fn: float = 0.05,
    v_rel: float = 0.01,
) -> dict[str, Any] | None:
    n = min(len(raw.records), len(enc.records))
    for t in range(n):
        d = _state_delta(_phys(raw.records[t]), _phys(enc.records[t]))
        if (
            d["dfn_tot"] >= fn
            or d["dv_rel"] >= v_rel
            or d["dv_rel_norm"] >= v_rel
            or d["bilateral_disagree"] >= 1.0
        ):
            return {
                "t": t,
                "raw_phase": raw.records[t].phase_coarse,
                "enc_phase": enc.records[t].phase_coarse,
                "delta": d,
                "before_dz": raw.records[t].phase_coarse not in DZ_PHASES,
            }
    return None


def first_fsm_transition_divergence(raw: StepLog, enc: StepLog) -> dict[str, Any] | None:
    from experiments.precision.d1_m111_fidelity_attribution.instrumentation import (
        transition_events,
    )

    tr = transition_events(raw)
    te = transition_events(enc)
    n = min(len(tr), len(te))
    for i in range(n):
        if tr[i] != te[i]:
            return {
                "event_index": i,
                "raw_event": tr[i],
                "enc_event": te[i],
                "raw_t": tr[i]["t"],
                "enc_t": te[i]["t"],
            }
    if len(tr) != len(te):
        return {
            "event_index": n,
            "raw_event": tr[n] if n < len(tr) else None,
            "enc_event": te[n] if n < len(te) else None,
            "raw_n_transitions": len(tr),
            "enc_n_transitions": len(te),
        }
    # Also catch phase mismatch at same t even without transition-list mismatch
    m = min(len(raw.records), len(enc.records))
    for t in range(m):
        if raw.records[t].phase_coarse != enc.records[t].phase_coarse:
            return {
                "event_index": None,
                "t": t,
                "raw_phase": raw.records[t].phase_coarse,
                "enc_phase": enc.records[t].phase_coarse,
                "kind": "phase_label_mismatch",
            }
    return None


def first_irreversible_failure(enc: StepLog, *, status: str, failures: list[str]) -> dict[str, Any]:
    """Heuristic irreversible markers on the encoded arm."""
    first_contact_loss = None
    for r in enc.records:
        if _phys(r).get("bilateral") is False:
            first_contact_loss = {
                "t": r.t,
                "phase": r.phase_coarse,
                "e_pos_mm": _phys(r).get("e_pos_mm"),
                "dtheta_deg": _phys(r).get("dtheta_deg"),
                "fn_tot": _phys(r).get("fn_tot"),
            }
            break
    terminal = {
        "status": status,
        "failures": list(failures or []),
        "final_t": (enc.records[-1].t if enc.records else None),
        "final_phase": (enc.records[-1].phase_coarse if enc.records else None),
        "final_physics": (_phys(enc.records[-1]) if enc.records else {}),
    }
    # Prefer contact loss as irreversible if present; else terminal failure.
    if first_contact_loss is not None and (
        "contact_loss" in "|".join(failures or [])
        or status == "PRECISION_PRIMITIVE_FAILED"
    ):
        return {"kind": "contact_loss", **first_contact_loss, "terminal": terminal}
    if status.endswith("HANDOFF_FAIL") or "handoff" in "|".join(failures or []).lower():
        return {"kind": "handoff_fail", **terminal}
    if status == "PRECISION_PRIMITIVE_FAILED":
        return {"kind": "primitive_failed", **terminal}
    return {"kind": "terminal", **terminal}


def action_error_before_dz(log: StepLog) -> dict[str, Any]:
    before = [r for r in log.records if r.phase_coarse not in DZ_PHASES and r.err is not None]
    during = [r for r in log.records if r.phase_coarse in DZ_PHASES and r.err is not None]
    def agg(recs):
        if not recs:
            return {"n": 0, "mean_wlinf": None, "max_wlinf": None, "frac_outside": None}
        wl = [float(r.wlinf or 0) for r in recs]
        out = [bool(r.outside_all_balls) for r in recs]
        return {
            "n": len(recs),
            "mean_wlinf": float(np.mean(wl)),
            "max_wlinf": float(np.max(wl)),
            "frac_outside": float(np.mean(out)),
        }
    return {"before_dz": agg(before), "during_dz": agg(during)}


def analyze_pair(
    *,
    traj_id: str,
    family: str,
    raw_log: StepLog,
    enc_log: StepLog,
    enc_status: str,
    enc_failures: list[str],
    raw_status: str,
    raw_dtheta: float | None,
    enc_dtheta: float | None,
) -> dict[str, Any]:
    fae = first_action_error(enc_log)
    # On the encoded arm, recon error vs raw command is available every step.
    # Also report first nonzero reconstruction error on the raw-arm log
    # (same Oracle actions early on, before state divergence).
    fae_raw_log = first_action_error(raw_log)
    fpd = first_physical_divergence(raw_log, enc_log)
    fcv = first_contact_or_velocity_divergence(raw_log, enc_log)
    fsm = first_fsm_transition_divergence(raw_log, enc_log)
    irrev = first_irreversible_failure(enc_log, status=enc_status, failures=enc_failures)
    pre_dz = action_error_before_dz(enc_log)

    # Causal narrative hints (not conclusive without interventions).
    narrative = []
    if fae and fpd:
        if fae["t"] < fpd["t"]:
            narrative.append(
                f"action_recon_error_at_t={fae['t']} precedes physical_divergence_at_t={fpd['t']}"
            )
        else:
            narrative.append(
                f"physical_divergence_at_t={fpd['t']} at/before first_logged_action_error_t={fae['t']}"
            )
    if fsm and fpd:
        if fsm.get("t") is not None and fpd["t"] < int(fsm.get("t") or 10**9):
            narrative.append("physical_divergence precedes FSM transition divergence")
        elif fsm.get("raw_t") is not None and fpd["t"] < int(fsm["raw_t"]):
            narrative.append("physical_divergence precedes first differing FSM transition event")
    if fae and fae.get("before_dz") and irrev.get("kind") == "contact_loss":
        narrative.append("early (pre-DZ) recon errors exist; irreversible event is contact_loss")
    if irrev.get("kind") == "handoff_fail" and enc_dtheta is not None and raw_dtheta is not None:
        narrative.append(
            f"handoff fail with enc_theta={enc_dtheta:.4f} raw_theta={raw_dtheta:.4f} "
            f"(WORKING_THETA_DEG=10.0)"
        )

    return {
        "traj_id": traj_id,
        "family": family,
        "raw_status": raw_status,
        "enc_status": enc_status,
        "enc_failures": list(enc_failures or []),
        "raw_dtheta_deg": raw_dtheta,
        "enc_dtheta_deg": enc_dtheta,
        "first_action_recon_error_enc_arm": fae,
        "first_action_recon_error_raw_arm": fae_raw_log,
        "first_physical_divergence": fpd,
        "first_contact_velocity_divergence": fcv,
        "first_fsm_transition_divergence": fsm,
        "first_irreversible_failure": irrev,
        "error_relative_to_dz": pre_dz,
        "narrative_hints": narrative,
        "n_raw_steps": len(raw_log.records),
        "n_enc_steps": len(enc_log.records),
    }


def compact_timeline(
    raw: StepLog,
    enc: StepLog,
    *,
    max_rows: int = 80,
    around: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Sparse paired timeline focused on divergence landmarks."""
    marks = set(around or [])
    n = min(len(raw.records), len(enc.records))
    # Always keep early window + landmarks ±3
    keep = set(range(min(25, n)))
    for m in marks:
        for t in range(max(0, m - 3), min(n, m + 4)):
            keep.add(t)
    # Phase transitions
    for log in (raw, enc):
        prev = None
        for r in log.records:
            if r.t >= n:
                break
            if prev is None or r.phase_coarse != prev:
                keep.add(r.t)
                prev = r.phase_coarse
    rows = []
    for t in sorted(keep)[:max_rows]:
        rr, er = raw.records[t], enc.records[t]
        d = _state_delta(_phys(rr), _phys(er))
        rows.append(
            {
                "t": t,
                "raw_phase": rr.phase_coarse,
                "enc_phase": er.phase_coarse,
                "raw_action": [float(x) for x in rr.raw],
                "enc_executed": [float(x) for x in (er.executed if er.executed is not None else er.raw)],
                "recon_err": None if er.err is None else [float(x) for x in er.err],
                "wlinf": er.wlinf,
                "outside": er.outside_all_balls,
                "raw_e_pos": _phys(rr).get("e_pos_mm"),
                "enc_e_pos": _phys(er).get("e_pos_mm"),
                "raw_theta": _phys(rr).get("dtheta_deg"),
                "enc_theta": _phys(er).get("dtheta_deg"),
                "raw_bilateral": _phys(rr).get("bilateral"),
                "enc_bilateral": _phys(er).get("bilateral"),
                "raw_fn": _phys(rr).get("fn_tot"),
                "enc_fn": _phys(er).get("fn_tot"),
                "raw_vrel": _phys(rr).get("v_rel_norm"),
                "enc_vrel": _phys(er).get("v_rel_norm"),
                "delta": d,
            }
        )
    return rows
