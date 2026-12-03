"""Part 1 — full-panel residual-radius closed-loop comparison on D0+D1 ICs."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d1_m111_fidelity_attribution.instrumentation import (
    StepLog,
    StepRecord,
)
from experiments.precision.d1_m111_fidelity_attribution.metrics import (
    outcome_row,
    reconstruction_from_logs,
)
from experiments.precision.d1_m111_fidelity_attribution.policies import InterventionPolicy
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import run_d_oracle
from experiments.precision.d2_d_only_imitation_setup.io_util import write_csv, write_json
from experiments.precision.d2_d_only_imitation_setup.panel import DIC, load_ic_blob
from experiments.precision.d2_d_only_imitation_setup.paths import D1_OUT, OUT, RHO_CANDIDATES
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env


def _policy_for(arm: str) -> InterventionPolicy:
    if arm == "A_raw":
        return InterventionPolicy(name="A_raw", use_raw=True, use_m111=False)
    if arm.startswith("RHO_"):
        rho = float(arm.split("_", 1)[1])
        return InterventionPolicy(name=arm, use_m111=True, rho=rho)
    if arm == "B_m111":
        return InterventionPolicy(name="B_m111", use_m111=True, rho=0.35)
    raise ValueError(arm)


def _find_d1_pickle(traj_id: str, policy_name: str) -> Path | None:
    candidates = [
        D1_OUT / "trajectories" / f"{traj_id}__{policy_name}.pkl",
        D1_OUT / "trajectories" / f"robust__{traj_id}__{policy_name}.pkl",
    ]
    # Map B_m111 ↔ RHO_0.35
    if policy_name == "RHO_0.35":
        candidates += [
            D1_OUT / "trajectories" / f"{traj_id}__B_m111.pkl",
            D1_OUT / "trajectories" / f"robust__{traj_id}__B_m111.pkl",
        ]
    if policy_name == "B_m111":
        candidates += [
            D1_OUT / "trajectories" / f"{traj_id}__RHO_0.35.pkl",
        ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _meta_from_pickle(path: Path) -> dict[str, Any]:
    blob = pickle.loads(path.read_bytes())
    pname = str(blob.get("policy_name") or "")
    if pname in ("B_m111", "RHO_0.35") or "B_m111" in path.name:
        policy = "RHO_0.35"
    else:
        policy = pname
    return {
        "traj_id": blob["traj_id"],
        "policy": policy,
        "status": blob["status"],
        "SUCCESS_NEW": int(bool(blob["success_new"])),
        "SUCCESS_12S": int(bool(blob.get("success_12s"))),
        "n_actions": blob.get("n_result_actions"),
        "e_pos_mm": blob.get("e_pos_mm"),
        "dtheta_deg": blob.get("dtheta_deg"),
        "contact_loss_events": blob.get("contact_loss_events"),
        "failures": "|".join(blob.get("failures") or []),
        "phase_seq": " > ".join(blob.get("phase_seq") or []),
        "source_pickle": str(path).replace("\\", "/"),
        "reused": 1,
    }


def _normalize_policy_label(name: str) -> str:
    if name == "B_m111":
        return "RHO_0.35"
    return name


def run_part1(panel: list[DIC], *, codec: M111Codec | None = None) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "part1_cache"
    cache.mkdir(parents=True, exist_ok=True)
    codec = codec or M111Codec.load()
    env = make_env()

    arms = ["A_raw"] + [f"RHO_{r:.2f}" for r in RHO_CANDIDATES]
    rows: list[dict] = []

    for i, dic in enumerate(panel):
        print(f"\n[P1 {i+1}/{len(panel)}] {dic.traj_id} ({dic.family})", flush=True)
        for arm in arms:
            pol = _policy_for(arm if arm != "RHO_0.35" else "B_m111")
            # Prefer local D2 cache, then D1
            local = cache / f"{dic.traj_id}__{arm}.pkl"
            d1p = _find_d1_pickle(dic.traj_id, arm if arm != "RHO_0.35" else "B_m111")
            if local.is_file():
                meta = _meta_from_pickle(local)
                meta["policy"] = arm
                meta["family"] = dic.family
                meta["panel_role"] = dic.panel_role
                rows.append(meta)
                print(f"  reuse local {arm} NEW={meta['SUCCESS_NEW']}", flush=True)
                continue
            if d1p is not None and arm in ("A_raw", "RHO_0.35", "RHO_0.45", "RHO_0.50"):
                # Only reuse exact arm matches from D1 (RHO_0.45/0.50 only on failures historically)
                if arm in ("RHO_0.45", "RHO_0.50") and "RHO_" not in d1p.name and "robust" in d1p.name:
                    pass  # wrong
                ok_reuse = False
                if arm == "A_raw" and "A_raw" in d1p.name:
                    ok_reuse = True
                if arm == "RHO_0.35" and ("B_m111" in d1p.name or "RHO_0.35" in d1p.name):
                    ok_reuse = True
                if arm == "RHO_0.45" and "RHO_0.45" in d1p.name:
                    ok_reuse = True
                if arm == "RHO_0.50" and "RHO_0.50" in d1p.name:
                    ok_reuse = True
                if ok_reuse:
                    meta = _meta_from_pickle(d1p)
                    meta["policy"] = arm
                    meta["family"] = dic.family
                    meta["panel_role"] = dic.panel_role
                    rows.append(meta)
                    print(f"  reuse D1 {arm} NEW={meta['SUCCESS_NEW']} ({d1p.name})", flush=True)
                    continue

            run = run_d_oracle(
                traj_id=dic.traj_id,
                blob=load_ic_blob(dic),
                policy=pol,
                codec=codec,
                env=env,
            )
            # persist
            blob = {
                "traj_id": run.traj_id,
                "policy_name": arm,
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
                        "wlinf": r.wlinf,
                        "outside_all_balls": r.outside_all_balls,
                        "saturated_dims": r.saturated_dims,
                        "physics": r.physics,
                    }
                    for r in run.step_log.records
                ],
            }
            with local.open("wb") as f:
                pickle.dump(blob, f, protocol=4)
            row = outcome_row(run, family=dic.family)
            row["policy"] = arm
            row["panel_role"] = dic.panel_role
            row["reused"] = 0
            rows.append(row)
            print(
                f"  ran {arm} status={run.status} NEW={int(run.success_new)} "
                f"steps={run.n_result_actions} theta={run.dtheta_deg}",
                flush=True,
            )

    write_csv(OUT / "PART1_RHO_CLOSED_LOOP.csv", rows)
    write_json(OUT / "PART1_RHO_CLOSED_LOOP.json", rows)

    # Offline recon stats from A_raw actions at each rho
    recon = {}
    for rho in RHO_CANDIDATES:
        c = codec.with_rho(float(rho))
        logs = []
        for dic in panel:
            local = cache / f"{dic.traj_id}__A_raw.pkl"
            d1p = _find_d1_pickle(dic.traj_id, "A_raw")
            path = local if local.is_file() else d1p
            if path is None:
                continue
            blob = pickle.loads(path.read_bytes())
            slog = StepLog(policy_name=f"offline_{rho}")
            for r in blob["records"]:
                raw = np.asarray(r["raw"], np.float32)
                info = c.encode_decode(raw)
                slog.records.append(
                    StepRecord(
                        t=r["t"],
                        phase=r.get("phase") or "UNKNOWN",
                        phase_coarse=r.get("phase_coarse") or "UNKNOWN",
                        raw=raw,
                        recon=info["recon"],
                        err=info["err"],
                        wlinf=info["wlinf"],
                        outside_all_balls=info["outside_all_balls"],
                        saturated_dims=list(info["saturated_dims"]),
                    )
                )
            logs.append(slog)
        recon[f"rho_{rho:.2f}"] = reconstruction_from_logs(logs)
        write_json(OUT / f"PART1_RECON_rho_{rho:.2f}.json", recon[f"rho_{rho:.2f}"])

    # Paired summary
    by_traj: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_traj.setdefault(r["traj_id"], {})[r["policy"]] = r

    paired = []
    for dic in panel:
        m = by_traj.get(dic.traj_id) or {}
        raw = m.get("A_raw") or {}
        entry = {
            "traj_id": dic.traj_id,
            "family": dic.family,
            "panel_role": dic.panel_role,
            "raw_SUCCESS_NEW": raw.get("SUCCESS_NEW"),
            "raw_status": raw.get("status"),
            "raw_dtheta_deg": raw.get("dtheta_deg"),
            "raw_e_pos_mm": raw.get("e_pos_mm"),
            "raw_n_actions": raw.get("n_actions"),
            "raw_contact_loss": raw.get("contact_loss_events"),
        }
        for rho in RHO_CANDIDATES:
            arm = f"RHO_{rho:.2f}"
            er = m.get(arm) or {}
            entry[f"{arm}_SUCCESS_NEW"] = er.get("SUCCESS_NEW")
            entry[f"{arm}_status"] = er.get("status")
            entry[f"{arm}_dtheta_deg"] = er.get("dtheta_deg")
            entry[f"{arm}_e_pos_mm"] = er.get("e_pos_mm")
            entry[f"{arm}_n_actions"] = er.get("n_actions")
            entry[f"{arm}_contact_loss"] = er.get("contact_loss_events")
            entry[f"{arm}_failures"] = er.get("failures")
            # regression / recovery vs raw
            if raw.get("SUCCESS_NEW") is not None and er.get("SUCCESS_NEW") is not None:
                entry[f"{arm}_regression"] = int(
                    raw["SUCCESS_NEW"] == 1 and er["SUCCESS_NEW"] == 0
                )
                entry[f"{arm}_recovery_vs_035"] = None
        # recovery vs 0.35
        b035 = m.get("RHO_0.35") or {}
        for rho in (0.45, 0.50):
            arm = f"RHO_{rho:.2f}"
            er = m.get(arm) or {}
            if b035.get("SUCCESS_NEW") is not None and er.get("SUCCESS_NEW") is not None:
                entry[f"{arm}_recovery_vs_035"] = int(
                    b035["SUCCESS_NEW"] == 0 and er["SUCCESS_NEW"] == 1
                )
                entry[f"{arm}_new_failure_vs_035"] = int(
                    b035["SUCCESS_NEW"] == 1 and er["SUCCESS_NEW"] == 0
                )
        paired.append(entry)

    write_csv(OUT / "PART1_PAIRED.csv", paired)
    write_json(OUT / "PART1_PAIRED.json", paired)

    def rate(arm: str) -> dict:
        sub = [r for r in rows if r["policy"] == arm]
        n = len(sub)
        return {
            "n": n,
            "success_new": int(sum(int(r.get("SUCCESS_NEW") or 0) for r in sub)),
            "frac_success_new": float(np.mean([r.get("SUCCESS_NEW") or 0 for r in sub])) if n else None,
            "n_contact_loss": int(sum(1 for r in sub if (r.get("contact_loss_events") or 0) > 0)),
            "n_primitive_failed": int(
                sum(1 for r in sub if "PRIMITIVE_FAILED" in str(r.get("status") or ""))
            ),
            "n_handoff_fail": int(
                sum(1 for r in sub if "HANDOFF_FAIL" in str(r.get("status") or ""))
            ),
        }

    summary = {
        "n_ics": len(panel),
        "arms": {arm: rate(arm) for arm in arms},
        "regressions_vs_raw": {
            f"RHO_{rho:.2f}": int(sum(int(p.get(f"RHO_{rho:.2f}_regression") or 0) for p in paired))
            for rho in RHO_CANDIDATES
        },
        "recoveries_vs_035": {
            f"RHO_{rho:.2f}": int(
                sum(int(p.get(f"RHO_{rho:.2f}_recovery_vs_035") or 0) for p in paired)
            )
            for rho in (0.45, 0.50)
        },
        "new_failures_vs_035": {
            f"RHO_{rho:.2f}": int(
                sum(int(p.get(f"RHO_{rho:.2f}_new_failure_vs_035") or 0) for p in paired)
            )
            for rho in (0.45, 0.50)
        },
        "reconstruction": {
            k: {
                "n": v.get("n"),
                "mean_wlinf": v.get("mean_wlinf"),
                "max_wlinf": v.get("max_wlinf"),
                "frac_outside_all_balls": v.get("frac_outside_all_balls"),
                "mae": v.get("mae"),
            }
            for k, v in recon.items()
        },
    }

    # Provisional radius selection (dev panel only)
    s035 = summary["arms"]["RHO_0.35"]["success_new"]
    s045 = summary["arms"]["RHO_0.45"]["success_new"]
    s050 = summary["arms"]["RHO_0.50"]["success_new"]
    new_fail_045 = summary["new_failures_vs_035"]["RHO_0.45"]
    new_fail_050 = summary["new_failures_vs_035"]["RHO_0.50"]
    if s045 >= s035 and new_fail_045 == 0 and s045 >= s050:
        provisional = 0.45
        reason = "rho=0.45 maximizes/matches SUCCESS_NEW without new failures vs 0.35; preferred over 0.50 when tied"
    elif s050 > s045 and new_fail_050 == 0:
        provisional = 0.50
        reason = "rho=0.50 strictly better SUCCESS_NEW without new failures vs 0.35"
    elif s045 > s035 and new_fail_045 == 0:
        provisional = 0.45
        reason = "rho=0.45 improves SUCCESS_NEW vs 0.35 with no new failures"
    else:
        provisional = 0.45
        reason = "default to 0.45 as smallest radius that previously rescued D1 failures; inspect PART1_PAIRED"
    summary["provisional_rho"] = provisional
    summary["provisional_reason"] = reason
    # Explicit denominator discipline
    summary["reporting_note"] = (
        f"Report rates over n={len(panel)} development ICs (12 D0 + 8 D1 robustness). "
        "Do not equate rescued-failure counts with full-panel success."
    )
    write_json(OUT / "PART1_SUMMARY.json", summary)
    return {"rows": rows, "paired": paired, "summary": summary, "recon": recon}
