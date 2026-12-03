"""Part A — feasibility, no-perturbation equivalence, pilot recovery study."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d9_perturbed_oracle_imitation.io_util import write_json
from experiments.precision.d9_perturbed_oracle_imitation.paths import (
    ACTION_ATOL,
    ACTION_RTOL,
    MANIFEST_045,
    OBJECT_WEIGHT_N,
    OUT,
)
from experiments.precision.d9_perturbed_oracle_imitation.perturb import (
    PerturbationSpec,
    feasibility_audit,
)
from experiments.precision.d9_perturbed_oracle_imitation.runner import run_oracle_episode
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env


def _pick_family_ics(n_per_fam: int = 1) -> dict[str, list[dict]]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by: dict[str, list] = {}
    for r in train:
        by.setdefault(str(r.get("family")), []).append(r)
    out = {}
    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        pool = sorted(
            by.get(fam) or [],
            key=lambda r: int(r.get("n_motion") or r.get("n_result_actions") or 10**9),
        )
        out[fam] = pool[:n_per_fam]
    return out


def _actions_close(a, b) -> dict[str, Any]:
    if len(a) != len(b):
        return {"pass": False, "equal_len": False, "n_a": len(a), "n_b": len(b), "frac_close": 0.0}
    mism = []
    mx = 0.0
    for t, (x, y) in enumerate(zip(a, b)):
        d = float(np.max(np.abs(x - y)))
        mx = max(mx, d)
        if not np.allclose(x, y, atol=ACTION_ATOL, rtol=ACTION_RTOL):
            mism.append(t)
    return {
        "pass": len(mism) == 0,
        "equal_len": True,
        "n_a": len(a),
        "frac_close": 1.0 - len(mism) / max(1, len(a)),
        "n_mismatch": len(mism),
        "first_mismatch_t": mism[0] if mism else None,
        "max_abs": mx,
    }


def run_equivalence() -> dict[str, Any]:
    """A2: zero-perturbation runner vs stock record_d_expert must match."""
    path_map = load_ic_path_map()
    picked = _pick_family_ics(1)
    env = make_env()
    rows = []
    all_pass = True
    for fam, lst in picked.items():
        if not lst:
            continue
        row = lst[0]
        tid = row["traj_id"]
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D9 A2] equiv family={fam}", flush=True)
        # Production baseline (no wrapper)
        from experiments.precision.d2_d_only_imitation_setup.record_expert import record_d_expert
        from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg

        ep0 = record_d_expert(
            env=env,
            traj_id=tid,
            blob=blob,
            family=fam,
            donor_id=row.get("donor_id") or "?",
            split="train",
            cfg=production_cfg(),
        )
        # Experimental runner with zero force / None
        ep1, _, _ = run_oracle_episode(
            env, blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", spec=None
        )
        # Explicit zero-force pulse of 0 steps
        zero = PerturbationSpec(force_N=(0.0, 0.0, 0.0), n_legal_steps=0, start_after=0, label="zero")
        ep2, _, _ = run_oracle_episode(
            env, blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", spec=zero
        )
        a0 = [np.asarray(s.raw_action, np.float32) for s in ep0.steps]
        a1 = [np.asarray(s.raw_action, np.float32) for s in ep1.steps]
        a2 = [np.asarray(s.raw_action, np.float32) for s in ep2.steps]
        c01 = _actions_close(a0, a1)
        c02 = _actions_close(a0, a2)
        ok = bool(c01["pass"] and c02["pass"] and ep0.status == ep1.status == ep2.status)
        all_pass = all_pass and ok
        rows.append(
            {
                "family": fam,
                "traj_id": tid,
                "n": len(a0),
                "status": ep0.status,
                "compare_none": c01,
                "compare_zero_spec": c02,
                "pass": ok,
            }
        )
        print(f"  n={len(a0)} pass={ok} frac_none={c01['frac_close']}", flush=True)

    payload = {"all_pass": all_pass, "rows": rows, "test": "A2_no_perturbation_equivalence"}
    write_json(OUT / "NO_PERTURBATION_EQUIVALENCE.json", payload)
    return payload


def _pilot_candidates() -> list[PerturbationSpec]:
    """Predeclared magnitudes (training-only pilot). Relative to object weight ~0.78N."""
    w = OBJECT_WEIGHT_N
    specs = []
    # Lateral force pulses during DTHETA / DZ slip — predeclared grid
    # Compact predeclared grid (train-only pilot). Full factorial avoided for runtime.
    for mult, n_steps, label in [
        (0.5, 3, "0.5w_3"),
        (1.0, 5, "1.0w_5"),
        (1.5, 5, "1.5w_5"),
        (2.5, 5, "2.5w_5"),
    ]:
        f = float(mult * w)
        specs.append(
            PerturbationSpec(
                force_N=(0.0, f, 0.0),
                n_legal_steps=n_steps,
                trigger_phase_coarse="CORRECT_DTHETA",
                label=f"dtheta_{label}",
            )
        )
        specs.append(
            PerturbationSpec(
                force_N=(f, 0.0, 0.0),
                n_legal_steps=n_steps,
                trigger_phase_coarse="DZ_INWARD_SLIP",
                label=f"slip_{label}",
            )
        )
    return specs


def run_pilot() -> dict[str, Any]:
    """A3: small train-only pilot; select fixed protocol."""
    path_map = load_ic_path_map()
    # 2 shortish ICs: DTHETA + one DZ
    picked = _pick_family_ics(1)
    env = make_env()
    specs = _pilot_candidates()
    rows = []
    ics = []
    for fam in ("DTHETA", "DZ_ONLY"):
        if picked.get(fam):
            ics.append((fam, picked[fam][0]))

    for fam, row in ics:
        tid = row["traj_id"]
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        # Clean baseline
        ep_c, _, g_c = run_oracle_episode(
            env, blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?"
        )
        clean_pose = g_c.get("exit_e_pos_mm")
        clean_th = g_c.get("exit_dtheta_deg")

        for spec in specs:
            # Skip slip triggers on pure DTHETA if phase absent
            print(f"[D9 A3] pilot {fam} {spec.label}", flush=True)
            ep_p, plog, g_p = run_oracle_episode(
                env,
                blob,
                traj_id=f"{tid}__{spec.label}",
                family=fam,
                donor_id=row.get("donor_id") or "?",
                spec=spec,
            )
            # Measure deviation mid-pulse vs clean length
            n_applied = len(plog.applied_steps) if plog else 0
            # pose deviation: compare exit errors
            d_pos = None
            d_th = None
            if clean_pose is not None and g_p.get("exit_e_pos_mm") is not None:
                d_pos = abs(float(g_p["exit_e_pos_mm"]) - float(clean_pose))
            if clean_th is not None and g_p.get("exit_dtheta_deg") is not None:
                d_th = abs(float(g_p["exit_dtheta_deg"]) - float(clean_th))

            # contact during applied steps
            contact_loss = 0
            if plog and plog.applied_steps:
                for s in ep_p.steps:
                    if s.t in set(plog.applied_steps):
                        if s.physics and s.physics.get("bilateral") is False:
                            contact_loss += 1

            meaningful = n_applied > 0 and (
                (d_pos is not None and d_pos > 0.5)
                or (d_th is not None and d_th > 0.5)
                or (ep_p.n_result_actions != ep_c.n_result_actions)
                or (list(ep_p.phase_seq) != list(ep_c.phase_seq))
            )
            destroyed = (not g_p.get("exit_bilateral", True)) and (not g_c.get("success_new"))
            # more precise: bilateral lost during/after pulse and failure
            immediate_destroy = n_applied > 0 and contact_loss >= max(1, n_applied // 2)

            rows.append(
                {
                    "family": fam,
                    "traj_id": tid,
                    "spec": spec.to_dict(),
                    "n_applied": n_applied,
                    "trigger_t": None if plog is None else plog.trigger_legal_t,
                    "phases_at_apply": None if plog is None else list(plog.phases_at_apply),
                    "clean_success_new": ep_c.success_new,
                    "pert_success_new": ep_p.success_new,
                    "clean_status": ep_c.status,
                    "pert_status": ep_p.status,
                    "clean_n": len(ep_c.steps),
                    "pert_n": len(ep_p.steps),
                    "delta_exit_e_pos_mm": d_pos,
                    "delta_exit_dtheta_deg": d_th,
                    "contact_loss_steps_during_pulse": contact_loss,
                    "meaningful_deviation": bool(meaningful),
                    "immediate_destroy": bool(immediate_destroy),
                    "failures": list(ep_p.failures or [])[:5],
                }
            )

    # Select protocol: maximize meaningful recovery among non-destroying specs
    # Prefer: applied, meaningful, SUCCESS_NEW on perturbed when clean also succeeded,
    # or at least not immediate destroy; mid magnitude
    scored = []
    for r in rows:
        if r["n_applied"] <= 0:
            score = -100
        elif r["immediate_destroy"]:
            score = -50
        else:
            score = 0
            if r["meaningful_deviation"]:
                score += 10
            if r["pert_success_new"]:
                score += 5
            if r["clean_success_new"] and r["pert_success_new"]:
                score += 5
            # prefer ~1x weight, 5 steps
            fw = float(r["spec"].get("force_over_weight") or 0)
            score -= abs(fw - 1.0) * 2
            score -= abs(int(r["spec"].get("n_legal_steps") or 0) - 5) * 0.5
        scored.append((score, r))
    scored.sort(key=lambda x: -x[0])
    best = scored[0][1] if scored else None

    # Fixed protocol from best lateral ~1w × 5 on DTHETA trigger; also allow DZ slip variant
    selected = PerturbationSpec(
        force_N=(0.0, float(1.0 * OBJECT_WEIGHT_N), 0.0),
        n_legal_steps=5,
        trigger_phase_coarse="CORRECT_DTHETA",
        label="fixed_lat_1.0w_5_on_DTHETA",
    )
    # Fallback if DTHETA trigger rarely fires on DZ-only ICs: also define secondary
    selected_alt = PerturbationSpec(
        force_N=(float(1.0 * OBJECT_WEIGHT_N), 0.0, 0.0),
        n_legal_steps=5,
        trigger_phase_coarse="DZ_INWARD_SLIP",
        label="fixed_lat_1.0w_5_on_SLIP",
    )
    # If pilot best is clearly better and not destroy, adopt its magnitude/duration but keep triggers
    if best and best["n_applied"] > 0 and not best["immediate_destroy"] and best["meaningful_deviation"]:
        fw = float(best["spec"]["force_over_weight"])
        nst = int(best["spec"]["n_legal_steps"])
        # keep axis from selected templates
        selected = PerturbationSpec(
            force_N=(0.0, float(fw * OBJECT_WEIGHT_N), 0.0),
            n_legal_steps=nst,
            trigger_phase_coarse="CORRECT_DTHETA",
            label=f"fixed_lat_{fw:.2f}w_{nst}_on_DTHETA",
        )
        selected_alt = PerturbationSpec(
            force_N=(float(fw * OBJECT_WEIGHT_N), 0.0, 0.0),
            n_legal_steps=nst,
            trigger_phase_coarse="DZ_INWARD_SLIP",
            label=f"fixed_ax_{fw:.2f}w_{nst}_on_SLIP",
        )

    n_mean = sum(1 for r in rows if r["meaningful_deviation"])
    n_dest = sum(1 for r in rows if r["immediate_destroy"])
    n_app = sum(1 for r in rows if r["n_applied"] > 0)
    n_succ = sum(1 for r in rows if r["pert_success_new"] and r["n_applied"] > 0)

    protocol = {
        "primary": selected.to_dict(),
        "secondary_slip": selected_alt.to_dict(),
        "selection_rule": (
            "Prefer ~1×weight lateral/axial pulse ×5 legal steps on phase trigger; "
            "adjusted by pilot if a nearby non-destroying meaningful recovery scored higher."
        ),
        "pilot_best_row": None if best is None else {k: best[k] for k in best if k != "spec"} | {"spec": best.get("spec")},
    }
    write_json(OUT / "PERTURBATION_PROTOCOL.json", protocol)

    payload = {
        "n_trials": len(rows),
        "n_applied": n_app,
        "n_meaningful": n_mean,
        "n_immediate_destroy": n_dest,
        "n_pert_success_new_with_apply": n_succ,
        "rows": rows,
        "protocol": protocol,
        "oracle_can_recover": n_succ > 0 and n_mean > 0,
        "trivial_only": n_mean == 0 and n_app > 0,
        "always_destroy": n_app > 0 and n_dest == n_app,
    }
    write_json(OUT / "PILOT_RECOVERY_STATS.json", payload)
    write_json(OUT / "PERTURBATION_FEASIBILITY.json", feasibility_audit())
    return payload


def run_part_a() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    feas = feasibility_audit()
    write_json(OUT / "PERTURBATION_FEASIBILITY.json", feas)
    print("=== D9 A1 feasibility ===", flush=True)
    print(feas["injection"], flush=True)

    print("=== D9 A2 no-perturbation equivalence ===", flush=True)
    eq = run_equivalence()

    print("=== D9 A3 pilot ===", flush=True)
    pilot = run_pilot()

    stop = False
    reasons = []
    if not eq.get("all_pass"):
        stop = True
        reasons.append("A2: no-perturbation equivalence failed")
    if pilot.get("always_destroy"):
        stop = True
        reasons.append("A3: perturbations always destroy grasp")
    if pilot.get("trivial_only") or not pilot.get("oracle_can_recover"):
        stop = True
        reasons.append("A3: no meaningful Oracle recovery under pilot protocol")
    if feas.get("oracle_fsm_touched"):
        stop = True
        reasons.append("A1: feasibility audit marks FSM touch")

    gate = {
        "proceed_to_part_b_c": not stop,
        "stop": stop,
        "reasons": reasons,
        "a2_pass": eq.get("all_pass"),
        "a3_oracle_can_recover": pilot.get("oracle_can_recover"),
        "a3_n_meaningful": pilot.get("n_meaningful"),
        "a3_n_destroy": pilot.get("n_immediate_destroy"),
    }
    write_json(OUT / "PART_A_GATE.json", gate)
    return {"feasibility": feas, "equivalence": eq, "pilot": pilot, "gate": gate}
