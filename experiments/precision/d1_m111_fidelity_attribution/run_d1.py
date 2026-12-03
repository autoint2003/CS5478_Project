"""D1 driver — causal attribution of M111 Oracle fidelity loss.

Isolated diagnostics only. Does not modify Oracle, M111 codebook, or sealed panels.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec  # noqa: E402
from experiments.precision.d1_m111_fidelity_attribution.divergence import (  # noqa: E402
    analyze_pair,
    compact_timeline,
)
from experiments.precision.d1_m111_fidelity_attribution.metrics import (  # noqa: E402
    outcome_row,
    reconstruction_from_logs,
    sequence_agreement,
)
from experiments.precision.d1_m111_fidelity_attribution.panel import (  # noqa: E402
    load_d0_failures,
    load_d0_panel,
    load_ic_blob,
    select_robustness_panel,
    write_panel,
)
from experiments.precision.d1_m111_fidelity_attribution.paths import (  # noqa: E402
    OUT,
    RHO_DIAG,
    SEED,
)
from experiments.precision.d1_m111_fidelity_attribution.policies import (  # noqa: E402
    InterventionPolicy,
    channel_arms,
    phase_arms,
    rho_arms,
)
from experiments.precision.d1_m111_fidelity_attribution.provenance import (  # noqa: E402
    build_provenance,
    write_provenance,
)
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import (  # noqa: E402
    run_d_oracle,
)
from experiments.precision.d1_m111_fidelity_attribution.write_report import (  # noqa: E402
    write_report,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)

    def cell(v):
        if isinstance(v, (list, dict, tuple)):
            return json.dumps(v)
        return v

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: cell(r.get(k)) for k in keys})


def _save_run_pickle(path: Path, run) -> None:
    """Persist step log for divergence analysis (not human-facing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "traj_id": run.traj_id,
        "policy_name": run.policy_name,
        "status": run.status,
        "success_new": run.success_new,
        "success_12s": run.success_12s,
        "failures": run.failures,
        "e_pos_mm": run.e_pos_mm,
        "dtheta_deg": run.dtheta_deg,
        "phase_seq": run.phase_seq,
        "transitions": run.transitions,
        "n_result_actions": run.n_result_actions,
        "contact_loss_events": run.contact_loss_events,
        "records": [
            {
                "t": r.t,
                "phase": r.phase,
                "phase_coarse": r.phase_coarse,
                "raw": r.raw,
                "recon": r.recon,
                "executed": r.executed,
                "err": r.err,
                "token": r.token,
                "linf": r.linf,
                "wlinf": r.wlinf,
                "outside_all_balls": r.outside_all_balls,
                "saturated_dims": r.saturated_dims,
                "used_raw_bypass": r.used_raw_bypass,
                "physics": r.physics,
            }
            for r in run.step_log.records
        ],
    }
    with path.open("wb") as f:
        pickle.dump(blob, f, protocol=4)


def _reload_log(path: Path):
    from experiments.precision.d1_m111_fidelity_attribution.instrumentation import (
        StepLog,
        StepRecord,
    )

    blob = pickle.loads(path.read_bytes())
    log = StepLog(policy_name=blob["policy_name"])
    for r in blob["records"]:
        log.records.append(
            StepRecord(
                t=r["t"],
                phase=r["phase"],
                phase_coarse=r["phase_coarse"],
                raw=np.asarray(r["raw"], np.float32),
                recon=None if r["recon"] is None else np.asarray(r["recon"], np.float32),
                executed=None
                if r["executed"] is None
                else np.asarray(r["executed"], np.float32),
                err=None if r["err"] is None else np.asarray(r["err"], np.float32),
                token=r["token"],
                linf=r["linf"],
                wlinf=r["wlinf"],
                outside_all_balls=r["outside_all_balls"],
                saturated_dims=list(r.get("saturated_dims") or []),
                used_raw_bypass=bool(r.get("used_raw_bypass")),
                physics=dict(r.get("physics") or {}),
            )
        )
    return blob, log


def _run_one(env, codec, dic, policy: InterventionPolicy, tag: str):
    blob = load_ic_blob(dic)
    print(f"  -> {tag} policy={policy.name} traj={dic.traj_id}", flush=True)
    run = run_d_oracle(
        traj_id=dic.traj_id,
        blob=blob,
        policy=policy,
        codec=codec,
        env=env,
    )
    print(
        f"     status={run.status} NEW={int(run.success_new)} "
        f"steps={run.n_result_actions} contact_loss={run.contact_loss_events} "
        f"theta={run.dtheta_deg} wall={run.wall_s:.1f}s",
        flush=True,
    )
    return run


def synthesize_answers(master: dict[str, Any]) -> dict[str, Any]:
    channel = master.get("part2_channel") or []
    phase = master.get("part3_phase") or []
    divergences = master.get("part1_divergences") or []
    rho = master.get("part5_rho") or {}
    robust = master.get("part6_robustness") or {}

    # Per-failure: which channel arm restores NEW relative to B_m111
    restores: dict[str, list[str]] = {}
    for tid in {r["traj_id"] for r in channel}:
        b = next((r for r in channel if r["traj_id"] == tid and r["policy"] == "B_m111"), None)
        a = next((r for r in channel if r["traj_id"] == tid and r["policy"] == "A_raw"), None)
        if not b or not a:
            continue
        if a["SUCCESS_NEW"] and not b["SUCCESS_NEW"]:
            good = [
                r["policy"]
                for r in channel
                if r["traj_id"] == tid
                and r["policy"] not in ("A_raw", "B_m111")
                and r["SUCCESS_NEW"]
            ]
            restores[tid] = good

    # Aggregate which interventions help most
    help_counts: dict[str, int] = {}
    for tid, pols in restores.items():
        for p in pols:
            help_counts[p] = help_counts.get(p, 0) + 1

    phase_help: dict[str, int] = {}
    for tid in {r["traj_id"] for r in phase}:
        b = next((r for r in channel if r["traj_id"] == tid and r["policy"] == "B_m111"), None)
        if not b or b["SUCCESS_NEW"]:
            continue
        for r in phase:
            if r["traj_id"] == tid and r["SUCCESS_NEW"]:
                phase_help[r["policy"]] = phase_help.get(r["policy"], 0) + 1

    # Causal narrative
    causal_bits = []
    if help_counts.get("E_m111_raw_vy_grip") or help_counts.get("C_m111_raw_vy") or help_counts.get(
        "D_m111_raw_grip"
    ):
        causal_bits.append(
            "vy and/or grip raw-bypass restores some failures "
            f"(counts={ {k: help_counts[k] for k in help_counts if 'vy' in k or 'grip' in k} })"
        )
    if help_counts.get("G_m111_raw_outside_ball"):
        causal_bits.append(
            f"outside-ball raw bypass restores {help_counts['G_m111_raw_outside_ball']} failure(s)"
        )
    if help_counts.get("F_m111_raw_angular"):
        causal_bits.append(
            f"angular raw bypass restores {help_counts['F_m111_raw_angular']} failure(s)"
        )
    if phase_help:
        causal_bits.append(f"phase bypasses that restore NEW: {phase_help}")
    if not causal_bits:
        causal_bits.append(
            "No single channel/phase bypass fully restores all four failures on this panel; "
            "see per-IC intervention tables."
        )

    # Local vs accumulated from divergences
    local_vs = []
    for d in divergences:
        fae = d.get("first_action_recon_error_enc_arm") or {}
        fpd = d.get("first_physical_divergence") or {}
        fsm = d.get("first_fsm_transition_divergence")
        irrev = d.get("first_irreversible_failure") or {}
        if fae and fpd and fae.get("t") is not None and fpd.get("t") is not None:
            lag = int(fpd["t"]) - int(fae["t"])
            local_vs.append(
                f"{d['traj_id'][:32]}: action_err@t={fae['t']} → phys@t={fpd['t']} "
                f"(lag={lag}); FSMΔ={'yes' if fsm else 'no'}; irrev={irrev.get('kind')}"
            )

    # Rho
    cl = rho.get("closed_loop") or []
    rho_success = {}
    for r in cl:
        rho_success.setdefault(r["policy"], []).append(int(r["SUCCESS_NEW"]))
    rho_summary = {k: f"{sum(v)}/{len(v)}" for k, v in rho_success.items()}
    recon = rho.get("reconstruction") or {}
    rho_note = (
        f"Closed-loop NEW by diagnostic rho: {rho_summary}. "
        f"Outside-ball fractions: "
        + ", ".join(
            f"{k}={ (recon.get(k) or {}).get('frac_outside_all_balls') }" for k in recon
        )
    )

    # Imitation adequacy
    n_fail = len(divergences) or 4
    n_restored_by_any = sum(1 for v in restores.values() if v)
    imitation = (
        f"Frozen ρ=0.35 still drops SUCCESS_NEW on {n_fail} development failures; "
        f"{n_restored_by_any}/{n_fail} are rescueable by some online bypass. "
        "A D-only Transformer imitation experiment using this representation remains "
        "informative for measuring policy learning, but should treat residual-ball "
        "saturation / vy-grip expressivity as a known ceiling — not assume Oracle-level "
        "closed-loop fidelity is attainable from M111 actions alone."
    )

    # Robustness brief
    rb = robust.get("summary") or {}

    observed = [
        f"D0 raw-only failures re-confirmed under rich logging: { [d.get('traj_id') for d in divergences] }",
        f"Channel-bypass restore map: {restores}",
        f"Phase-bypass restore counts: {phase_help}",
        rho_note,
        f"Robustness summary: {rb}",
    ]
    limitations = [
        "Phase labels are stack-inferred (same as D0), not Oracle-exported FSM enums.",
        "Physics snapshots are post-step_legal; sub-step contact chatter may be undersampled.",
        "Part5 larger ρ is an encoder budget counterfactual, not a trained residual head.",
        "Robustness panel is a small stratified development sample, not the sealed P64 holdout.",
    ]
    hypotheses = [
        "DZ contact-loss failures may require joint vy+grip fidelity only during CORRECT_DZ, not globally.",
        "DTHETA 10.005° failure may be a threshold cliff rather than a large reconstruction defect.",
        "Outside-ball fraction under ρ=0.35 may overstate deployable actor error if the actor never emits those saturated residuals.",
    ]

    return {
        "q1_causal_errors": " ".join(causal_bits),
        "q2_local_vs_accumulated": (
            "Reconstruction errors appear early; irreversible failures typically follow "
            "accumulated state drift and/or later contact loss rather than the first nonzero "
            "recon error itself. "
            + (" Details: " + "; ".join(local_vs) if local_vs else "")
        ),
        "q3_rho": rho_note
        + " A larger diagnostic residual radius does not establish that the existing neural "
        "actor can predict those larger residuals.",
        "q4_imitation": imitation,
        "observed": observed,
        "limitations": limitations,
        "hypotheses": hypotheses,
        "channel_restore_map": restores,
        "phase_help_counts": phase_help,
    }


def run(*, parts: set[str], limit_fail: int | None = None) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "trajectories").mkdir(parents=True, exist_ok=True)
    (OUT / "timelines").mkdir(parents=True, exist_ok=True)

    codec = M111Codec.load()
    prov = build_provenance(
        {
            "book_shape": list(codec.book.shape),
            "rho_baseline": codec.rho.tolist(),
            "parts": sorted(parts),
        }
    )
    write_provenance(prov)

    panel = load_d0_panel()
    write_panel("IC_PANEL_D0.json", panel, extra={"role": "pinned_d0_development"})
    fail_ids = load_d0_failures()
    fail_dics = [d for d in panel if d.traj_id in set(fail_ids)]
    # Preserve D0 failure order
    fail_dics = sorted(fail_dics, key=lambda d: fail_ids.index(d.traj_id))
    if limit_fail is not None:
        fail_dics = fail_dics[: int(limit_fail)]
    write_panel(
        "IC_FAILURES.json",
        fail_dics,
        extra={"role": "d0_raw_only_failures", "fail_ids": fail_ids},
    )
    print(
        f"D1 start parts={sorted(parts)} panel={len(panel)} failures={len(fail_dics)}",
        flush=True,
    )

    env = make_env()
    master: dict[str, Any] = {
        "generated": utc(),
        "seed": SEED,
        "parts": sorted(parts),
        "n_panel": len(panel),
        "n_failures": len(fail_dics),
        "fail_ids": [d.traj_id for d in fail_dics],
    }

    # -------- Part 1: paired rich logs + divergence --------
    if "1" in parts:
        print("\n=== PART 1: first-divergence ===", flush=True)
        divergences = []
        raw_policy = InterventionPolicy(name="A_raw", use_raw=True, use_m111=False)
        enc_policy = InterventionPolicy(name="B_m111", use_m111=True)
        for dic in fail_dics:
            raw = _run_one(env, codec, dic, raw_policy, "P1-raw")
            enc = _run_one(env, codec, dic, enc_policy, "P1-enc")
            _save_run_pickle(OUT / "trajectories" / f"{dic.traj_id}__A_raw.pkl", raw)
            _save_run_pickle(OUT / "trajectories" / f"{dic.traj_id}__B_m111.pkl", enc)
            write_json(
                OUT / "trajectories" / f"{dic.traj_id}__P1_outcomes.json",
                {
                    "raw": outcome_row(raw, family=dic.family),
                    "enc": outcome_row(enc, family=dic.family),
                    "seq": sequence_agreement(raw.phase_seq, enc.phase_seq),
                },
            )
            div = analyze_pair(
                traj_id=dic.traj_id,
                family=dic.family,
                raw_log=raw.step_log,
                enc_log=enc.step_log,
                enc_status=enc.status,
                enc_failures=enc.failures,
                raw_status=raw.status,
                raw_dtheta=raw.dtheta_deg,
                enc_dtheta=enc.dtheta_deg,
            )
            divergences.append(div)
            marks = []
            for key in (
                "first_action_recon_error_enc_arm",
                "first_physical_divergence",
                "first_contact_velocity_divergence",
            ):
                node = div.get(key) or {}
                if node.get("t") is not None:
                    marks.append(int(node["t"]))
            irrev = div.get("first_irreversible_failure") or {}
            if irrev.get("t") is not None:
                marks.append(int(irrev["t"]))
            tl = compact_timeline(raw.step_log, enc.step_log, around=marks)
            write_json(OUT / "timelines" / f"{dic.traj_id}__divergence.json", div)
            write_json(OUT / "timelines" / f"{dic.traj_id}__timeline.json", tl)
        write_json(OUT / "PART1_DIVERGENCES.json", divergences)
        master["part1_divergences"] = divergences

    # -------- Part 2: channel interventions --------
    if "2" in parts:
        print("\n=== PART 2: channel interventions ===", flush=True)
        rows = []
        arms = channel_arms()
        for dic in fail_dics:
            for pol in arms:
                # Reuse Part1 pickles for A/B when present
                pkl = OUT / "trajectories" / f"{dic.traj_id}__{pol.name}.pkl"
                if pol.name in ("A_raw", "B_m111") and pkl.is_file() and "1" in parts:
                    meta, _log = _reload_log(pkl)
                    rows.append(
                        {
                            "traj_id": dic.traj_id,
                            "family": dic.family,
                            "policy": pol.name,
                            "status": meta["status"],
                            "SUCCESS_NEW": int(bool(meta["success_new"])),
                            "SUCCESS_12S": int(bool(meta["success_12s"])),
                            "n_actions": meta["n_result_actions"],
                            "n_step_legal": len(meta["records"]),
                            "e_pos_mm": meta["e_pos_mm"],
                            "dtheta_deg": meta["dtheta_deg"],
                            "contact_loss_events": meta["contact_loss_events"],
                            "failures": "|".join(meta.get("failures") or []),
                            "handoff_reason": None,
                            "phase_seq": " > ".join(meta.get("phase_seq") or []),
                            "n_transitions": len(meta.get("transitions") or []),
                            "wall_s": None,
                            "rho": None,
                            "reused_part1": 1,
                        }
                    )
                    continue
                run = _run_one(env, codec, dic, pol, "P2")
                _save_run_pickle(OUT / "trajectories" / f"{dic.traj_id}__{pol.name}.pkl", run)
                rows.append(outcome_row(run, family=dic.family))
        write_csv(OUT / "PART2_CHANNEL_INTERVENTIONS.csv", rows)
        write_json(OUT / "PART2_CHANNEL_INTERVENTIONS.json", rows)
        master["part2_channel"] = rows

    # -------- Part 3: phase interventions --------
    if "3" in parts:
        print("\n=== PART 3: phase interventions ===", flush=True)
        rows = []
        for dic in fail_dics:
            for pol in phase_arms():
                run = _run_one(env, codec, dic, pol, "P3")
                _save_run_pickle(OUT / "trajectories" / f"{dic.traj_id}__{pol.name}.pkl", run)
                row = outcome_row(run, family=dic.family)
                # Entry/exit physics of bypassed phase if success rescued
                if run.success_new:
                    bypass = set(pol.keep_raw_phases)
                    entered = [r for r in run.step_log.records if r.phase_coarse in bypass]
                    if entered:
                        row["bypass_entry_t"] = entered[0].t
                        row["bypass_exit_t"] = entered[-1].t
                        row["bypass_entry_physics"] = entered[0].physics
                        row["bypass_exit_physics"] = entered[-1].physics
                rows.append(row)
        write_csv(OUT / "PART3_PHASE_INTERVENTIONS.csv", rows)
        write_json(OUT / "PART3_PHASE_INTERVENTIONS.json", rows)
        master["part3_phase"] = rows

    # -------- Part 4: DTHETA threshold --------
    if "4" in parts:
        print("\n=== PART 4: DTHETA threshold sensitivity ===", flush=True)
        target = "p34_slide_extra_260064_DTHETA_dx0_dy0_dz0_th16"
        dics = {d.traj_id: d for d in panel}
        nearby = [
            d
            for d in panel
            if d.family == "DTHETA" and d.traj_id != target
        ]
        raw_p = InterventionPolicy(name="A_raw", use_raw=True, use_m111=False)
        enc_p = InterventionPolicy(name="B_m111", use_m111=True)
        focus_rows = []
        for tid in [target] + [d.traj_id for d in nearby]:
            dic = dics[tid]
            # Prefer cached
            out = {"traj_id": tid, "family": dic.family}
            for pol, key in ((raw_p, "raw"), (enc_p, "enc")):
                pkl = OUT / "trajectories" / f"{tid}__{pol.name}.pkl"
                if pkl.is_file():
                    meta, log = _reload_log(pkl)
                    out[f"{key}_status"] = meta["status"]
                    out[f"{key}_SUCCESS_NEW"] = int(bool(meta["success_new"]))
                    out[f"{key}_dtheta_deg"] = meta["dtheta_deg"]
                    out[f"{key}_e_pos_mm"] = meta["e_pos_mm"]
                    out[f"{key}_phase_seq"] = meta.get("phase_seq")
                    # last CORRECT_DTHETA physics
                    last_th = None
                    for r in log.records:
                        if r.phase_coarse == "CORRECT_DTHETA":
                            last_th = r
                    if last_th is not None:
                        out[f"{key}_last_dtheta_phase_t"] = last_th.t
                        out[f"{key}_last_dtheta_phase_theta"] = (last_th.physics or {}).get(
                            "dtheta_deg"
                        )
                else:
                    run = _run_one(env, codec, dic, pol, "P4")
                    _save_run_pickle(pkl, run)
                    out[f"{key}_status"] = run.status
                    out[f"{key}_SUCCESS_NEW"] = int(bool(run.success_new))
                    out[f"{key}_dtheta_deg"] = run.dtheta_deg
                    out[f"{key}_e_pos_mm"] = run.e_pos_mm
                    out[f"{key}_phase_seq"] = run.phase_seq
            if out.get("raw_dtheta_deg") is not None and out.get("enc_dtheta_deg") is not None:
                out["delta_theta_enc_minus_raw"] = float(out["enc_dtheta_deg"]) - float(
                    out["raw_dtheta_deg"]
                )
                out["enc_crosses_10"] = bool(float(out["enc_dtheta_deg"]) > 10.0)
                out["raw_crosses_10"] = bool(float(out["raw_dtheta_deg"]) > 10.0)
                out["threshold_cliff"] = bool(
                    out["raw_SUCCESS_NEW"]
                    and not out["enc_SUCCESS_NEW"]
                    and out["enc_crosses_10"]
                    and not out["raw_crosses_10"]
                    and abs(float(out["enc_dtheta_deg"]) - 10.0) < 0.05
                )
            focus_rows.append(out)
        payload = {
            "working_theta_deg": 10.0,
            "predicate_unchanged": True,
            "focus_traj": target,
            "rows": focus_rows,
        }
        write_json(OUT / "PART4_THRESHOLD.json", payload)
        write_csv(OUT / "PART4_THRESHOLD.csv", focus_rows)
        master["part4_threshold"] = payload

    # -------- Part 5: residual radius --------
    if "5" in parts:
        print("\n=== PART 5: residual radius diagnostic ===", flush=True)
        # Offline reconstruction on full D0 panel under each rho (raw Oracle execution)
        recon_by_rho = {}
        raw_p = InterventionPolicy(name="A_raw", use_raw=True, use_m111=False, log_physics=False)
        # Use failures + a couple successes for closed-loop; offline recon on all panel
        for rho in RHO_DIAG:
            print(f"  offline recon rho={rho}", flush=True)
            c = codec.with_rho(float(rho))
            logs = []
            # Reuse existing raw rich logs when rho=0.35 and pickle exists; else run
            for dic in panel:
                pkl = OUT / "trajectories" / f"{dic.traj_id}__A_raw.pkl"
                if abs(rho - 0.35) < 1e-12 and pkl.is_file():
                    # Re-encode offline from stored raw actions
                    meta, log = _reload_log(pkl)
                    # Rebuild recon fields under this rho
                    from experiments.precision.d1_m111_fidelity_attribution.instrumentation import (
                        StepLog,
                        StepRecord,
                    )

                    new_log = StepLog(policy_name=f"offline_rho_{rho}")
                    for r in log.records:
                        info = c.encode_decode(r.raw)
                        new_log.records.append(
                            StepRecord(
                                t=r.t,
                                phase=r.phase,
                                phase_coarse=r.phase_coarse,
                                raw=r.raw,
                                recon=info["recon"],
                                err=info["err"],
                                linf=info["linf"],
                                wlinf=info["wlinf"],
                                outside_all_balls=info["outside_all_balls"],
                                saturated_dims=list(info["saturated_dims"]),
                            )
                        )
                    logs.append(new_log)
                else:
                    # Run raw once per IC at first rho needing it; cache A_raw
                    if not pkl.is_file():
                        run = _run_one(
                            env,
                            c,
                            dic,
                            InterventionPolicy(
                                name="A_raw", use_raw=True, use_m111=False, log_physics=True
                            ),
                            f"P5-raw-cache",
                        )
                        _save_run_pickle(pkl, run)
                        meta, log = _reload_log(pkl)
                    else:
                        meta, log = _reload_log(pkl)
                    from experiments.precision.d1_m111_fidelity_attribution.instrumentation import (
                        StepLog,
                        StepRecord,
                    )

                    new_log = StepLog(policy_name=f"offline_rho_{rho}")
                    for r in log.records:
                        info = c.encode_decode(r.raw)
                        new_log.records.append(
                            StepRecord(
                                t=r.t,
                                phase=r.phase,
                                phase_coarse=r.phase_coarse,
                                raw=r.raw,
                                recon=info["recon"],
                                err=info["err"],
                                linf=info["linf"],
                                wlinf=info["wlinf"],
                                outside_all_balls=info["outside_all_balls"],
                                saturated_dims=list(info["saturated_dims"]),
                            )
                        )
                    logs.append(new_log)
            recon_by_rho[f"rho_{rho:.2f}"] = reconstruction_from_logs(logs)
            write_json(
                OUT / f"PART5_RECON_rho_{rho:.2f}.json",
                recon_by_rho[f"rho_{rho:.2f}"],
            )

        # Closed-loop on failure ICs for each rho
        cl_rows = []
        for dic in fail_dics:
            for pol in rho_arms(RHO_DIAG):
                # B_m111 at 0.35 may already exist
                pname = pol.name
                # Map RHO_0.35 to B_m111 cache when available
                pkl = OUT / "trajectories" / f"{dic.traj_id}__{pname}.pkl"
                alt = OUT / "trajectories" / f"{dic.traj_id}__B_m111.pkl"
                if abs(float(pol.rho) - 0.35) < 1e-12 and alt.is_file() and not pkl.is_file():
                    meta, _ = _reload_log(alt)
                    cl_rows.append(
                        {
                            "traj_id": dic.traj_id,
                            "family": dic.family,
                            "policy": pname,
                            "status": meta["status"],
                            "SUCCESS_NEW": int(bool(meta["success_new"])),
                            "SUCCESS_12S": int(bool(meta["success_12s"])),
                            "n_actions": meta["n_result_actions"],
                            "e_pos_mm": meta["e_pos_mm"],
                            "dtheta_deg": meta["dtheta_deg"],
                            "contact_loss_events": meta["contact_loss_events"],
                            "failures": "|".join(meta.get("failures") or []),
                            "phase_seq": " > ".join(meta.get("phase_seq") or []),
                            "rho": 0.35,
                            "reused_B_m111": 1,
                        }
                    )
                    continue
                if pkl.is_file():
                    meta, _ = _reload_log(pkl)
                    cl_rows.append(
                        {
                            "traj_id": dic.traj_id,
                            "family": dic.family,
                            "policy": pname,
                            "status": meta["status"],
                            "SUCCESS_NEW": int(bool(meta["success_new"])),
                            "n_actions": meta["n_result_actions"],
                            "e_pos_mm": meta["e_pos_mm"],
                            "dtheta_deg": meta["dtheta_deg"],
                            "contact_loss_events": meta["contact_loss_events"],
                            "failures": "|".join(meta.get("failures") or []),
                            "phase_seq": " > ".join(meta.get("phase_seq") or []),
                            "rho": pol.rho,
                            "reused": 1,
                        }
                    )
                    continue
                run = _run_one(env, codec, dic, pol, "P5-cl")
                _save_run_pickle(pkl, run)
                cl_rows.append(outcome_row(run, family=dic.family))
        write_csv(OUT / "PART5_RHO_CLOSED_LOOP.csv", cl_rows)
        write_json(
            OUT / "PART5_RHO.json",
            {"reconstruction": recon_by_rho, "closed_loop": cl_rows},
        )
        master["part5_rho"] = {"reconstruction": recon_by_rho, "closed_loop": cl_rows}

    # -------- Part 6: robustness --------
    if "6" in parts:
        print("\n=== PART 6: robustness ===", flush=True)
        exclude = {d.traj_id for d in panel}
        extra = select_robustness_panel(exclude_ids=exclude)
        write_panel("IC_ROBUSTNESS.json", extra, extra={"role": "robustness_dev"})

        # Choose most informative interventions from Parts 2/3
        channel_rows = master.get("part2_channel")
        if channel_rows is None and (OUT / "PART2_CHANNEL_INTERVENTIONS.json").is_file():
            channel_rows = json.loads(
                (OUT / "PART2_CHANNEL_INTERVENTIONS.json").read_text(encoding="utf-8")
            )
            master["part2_channel"] = channel_rows
        phase_rows = master.get("part3_phase")
        if phase_rows is None and (OUT / "PART3_PHASE_INTERVENTIONS.json").is_file():
            phase_rows = json.loads(
                (OUT / "PART3_PHASE_INTERVENTIONS.json").read_text(encoding="utf-8")
            )
            master["part3_phase"] = phase_rows

        # Pick top restoring policies
        restore_counts: dict[str, int] = {}
        for rows in (channel_rows or [], phase_rows or []):
            by_traj: dict[str, dict] = {}
            for r in rows:
                by_traj.setdefault(r["traj_id"], {})[r["policy"]] = r
            for tid, m in by_traj.items():
                base = m.get("B_m111")
                # For phase arms, baseline is implied fail; treat SUCCESS_NEW==1 as helpful
                for pol, r in m.items():
                    if pol in ("A_raw", "B_m111"):
                        continue
                    if int(r.get("SUCCESS_NEW") or 0) == 1 and (
                        base is None or int(base.get("SUCCESS_NEW") or 0) == 0
                    ):
                        restore_counts[pol] = restore_counts.get(pol, 0) + 1
        # Always include A_raw, B_m111, E, G, and best phase
        chosen_names = ["A_raw", "B_m111"]
        for name in sorted(restore_counts, key=lambda k: -restore_counts[k]):
            if name not in chosen_names:
                chosen_names.append(name)
            if len(chosen_names) >= 5:
                break
        for fallback in ("E_m111_raw_vy_grip", "G_m111_raw_outside_ball", "P_raw_CORRECT_DZ"):
            if fallback not in chosen_names:
                chosen_names.append(fallback)
            if len(chosen_names) >= 5:
                break

        pol_map = {p.name: p for p in channel_arms() + phase_arms()}
        pol_map["A_raw"] = InterventionPolicy(name="A_raw", use_raw=True, use_m111=False)
        pol_map["B_m111"] = InterventionPolicy(name="B_m111", use_m111=True)

        rows = []
        for dic in extra:
            for name in chosen_names:
                pol = pol_map[name]
                run = _run_one(env, codec, dic, pol, "P6")
                _save_run_pickle(
                    OUT / "trajectories" / f"robust__{dic.traj_id}__{pol.name}.pkl", run
                )
                rows.append(outcome_row(run, family=dic.family))
        write_csv(OUT / "PART6_ROBUSTNESS.csv", rows)
        # Summary by policy
        summary = {}
        for name in chosen_names:
            sub = [r for r in rows if r["policy"] == name]
            summary[name] = {
                "n": len(sub),
                "success_new": int(sum(r["SUCCESS_NEW"] for r in sub)),
                "contact_loss_rate": float(
                    np.mean([1 if (r.get("contact_loss_events") or 0) > 0 else 0 for r in sub])
                )
                if sub
                else None,
            }
        payload = {
            "n_ics": len(extra),
            "by_family": dict(
                __import__("collections").Counter(d.family for d in extra)
            ),
            "chosen_policies": chosen_names,
            "restore_counts_from_failures": restore_counts,
            "rows": rows,
            "summary": summary,
        }
        write_json(OUT / "PART6_ROBUSTNESS.json", payload)
        master["part6_robustness"] = payload

    # Load any missing parts from disk for report synthesis
    if "part1_divergences" not in master and (OUT / "PART1_DIVERGENCES.json").is_file():
        master["part1_divergences"] = json.loads(
            (OUT / "PART1_DIVERGENCES.json").read_text(encoding="utf-8")
        )
    if "part2_channel" not in master and (OUT / "PART2_CHANNEL_INTERVENTIONS.json").is_file():
        master["part2_channel"] = json.loads(
            (OUT / "PART2_CHANNEL_INTERVENTIONS.json").read_text(encoding="utf-8")
        )
    if "part3_phase" not in master and (OUT / "PART3_PHASE_INTERVENTIONS.json").is_file():
        master["part3_phase"] = json.loads(
            (OUT / "PART3_PHASE_INTERVENTIONS.json").read_text(encoding="utf-8")
        )
    if "part4_threshold" not in master and (OUT / "PART4_THRESHOLD.json").is_file():
        master["part4_threshold"] = json.loads(
            (OUT / "PART4_THRESHOLD.json").read_text(encoding="utf-8")
        )
    if "part5_rho" not in master and (OUT / "PART5_RHO.json").is_file():
        master["part5_rho"] = json.loads((OUT / "PART5_RHO.json").read_text(encoding="utf-8"))
    if "part6_robustness" not in master and (OUT / "PART6_ROBUSTNESS.json").is_file():
        master["part6_robustness"] = json.loads(
            (OUT / "PART6_ROBUSTNESS.json").read_text(encoding="utf-8")
        )

    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D1_MASTER.json", master)
    write_report(master)
    print("\nD1 complete →", OUT, flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D1 M111 fidelity attribution")
    ap.add_argument(
        "--parts",
        type=str,
        default="1,2,3,4,5,6",
        help="Comma-separated part ids to run (default all)",
    )
    ap.add_argument(
        "--limit-fail",
        type=int,
        default=None,
        help="Optional cap on number of failing ICs",
    )
    args = ap.parse_args()
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    run(parts=parts, limit_fail=args.limit_fail)


if __name__ == "__main__":
    main()
