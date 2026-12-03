"""D0 driver — raw reconstruction, paired closed-loop, horizon protocol.

Isolated diagnostics only. Does not modify Oracle, M111, or P47T/P64 artifacts.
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

from experiments.precision.d0_m111_oracle_expressivity.ic_panel import (  # noqa: E402
    load_ic_blob,
    select_panel,
    write_panel,
)
from experiments.precision.d0_m111_oracle_expressivity.m111_codec import M111Codec  # noqa: E402
from experiments.precision.d0_m111_oracle_expressivity.metrics import (  # noqa: E402
    horizon_stats,
    near_transition_errors,
    per_phase_table,
    primitive_durations,
    reconstruction_summary,
    sequence_agreement,
)
from experiments.precision.d0_m111_oracle_expressivity.paths import OUT, SEED  # noqa: E402
from experiments.precision.d0_m111_oracle_expressivity.provenance import (  # noqa: E402
    build_provenance,
    write_provenance,
)
from experiments.precision.d0_m111_oracle_expressivity.run_oracle import run_d_oracle  # noqa: E402
from experiments.precision.d0_m111_oracle_expressivity.write_report import write_report  # noqa: E402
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


def _run_summary(run) -> dict[str, Any]:
    return {
        "traj_id": run.traj_id,
        "mode": run.mode,
        "status": run.status,
        "success_new": int(bool(run.success_new)),
        "success_12s": int(bool(run.success_12s)),
        "n_actions": run.n_actions,
        "n_result_actions": run.n_result_actions,
        "n_actions_s": float(run.n_result_actions) * 0.02,
        "phase_seq": run.phase_seq,
        "n_transitions": len(run.transitions),
        "failures": run.failures,
        "handoff_reason": run.handoff_reason,
        "e_pos_mm": run.e_pos_mm,
        "dtheta_deg": run.dtheta_deg,
        "wall_s": run.wall_s,
        "oracle_phases_tail": (run.phases or [])[-12:],
    }


def run(*, limit: int | None = None, skip_paired: bool = False) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "trajectories").mkdir(parents=True, exist_ok=True)

    codec = M111Codec.load()
    prov = build_provenance(
        {
            "book_shape": list(codec.book.shape),
            "rho": codec.rho.tolist(),
            "loaded_cand_id": codec.cand_id,
        }
    )
    write_provenance(prov)

    panel = select_panel(seed=SEED)
    if limit is not None:
        panel = panel[: int(limit)]
    write_panel(panel)
    print(f"D0 panel n={len(panel)} families={[d.family for d in panel]}", flush=True)

    env = make_env()
    raw_runs = []
    recon_logs = []
    paired_rows = []
    paired_seq = []

    # ---- Exp1 + Exp2 raw arm (shared) ----
    for i, dic in enumerate(panel):
        print(f"\n=== [{i+1}/{len(panel)}] RAW {dic.traj_id} ({dic.family}) ===", flush=True)
        blob = load_ic_blob(dic)
        run = run_d_oracle(
            traj_id=dic.traj_id,
            blob=blob,
            mode="raw",
            codec=codec,
            env=env,
        )
        raw_runs.append(run)
        recon_logs.append(run.step_log)
        summary = _run_summary(run)
        summary["family"] = dic.family
        summary["source"] = dic.source
        write_json(OUT / "trajectories" / f"{dic.traj_id}__raw.json", summary)
        # Compact step dump (phase + errors only)
        step_rows = [
            {
                "t": r.t,
                "phase": r.phase,
                "phase_coarse": r.phase_coarse,
                "token": r.token,
                "linf": r.linf,
                "wlinf": r.wlinf,
                "outside": int(bool(r.outside_all_balls)),
                "sat": "|".join(r.saturated_dims),
            }
            for r in run.step_log.records
        ]
        write_csv(OUT / "trajectories" / f"{dic.traj_id}__raw_steps.csv", step_rows)
        print(
            f"  status={run.status} NEW={run.success_new} steps={run.n_actions} "
            f"wall={run.wall_s:.1f}s seq={run.phase_seq[:8]}",
            flush=True,
        )

    recon = reconstruction_summary(recon_logs)
    phase_tbl = per_phase_table(recon_logs)
    near = near_transition_errors(recon_logs, window=5)
    write_json(OUT / "EXP1_RECONSTRUCTION.json", {"summary": recon, "near_transition": near})
    write_csv(
        OUT / "EXP1_PER_PHASE.csv",
        [
            {
                "phase": r["phase"],
                "n": r["n"],
                "mean_wlinf": r["mean_wlinf"],
                "max_wlinf": r["max_wlinf"],
                "frac_outside": r["frac_outside"],
                **{f"mae_{k}": v for k, v in r["mae"].items()},
                **{f"max_{k}": v for k, v in r["max_abs"].items()},
            }
            for r in phase_tbl
        ],
    )
    write_csv(OUT / "EXP1_RAW_TRAJ.csv", [{**_run_summary(r), "family": panel[i].family} for i, r in enumerate(raw_runs)])

    # ---- Exp2 M111-encoded arm ----
    if not skip_paired:
        for i, dic in enumerate(panel):
            print(f"\n=== [{i+1}/{len(panel)}] M111-ENCODE {dic.traj_id} ===", flush=True)
            blob = load_ic_blob(dic)
            enc = run_d_oracle(
                traj_id=dic.traj_id,
                blob=blob,
                mode="m111_encode",
                codec=codec,
                env=env,
            )
            raw = raw_runs[i]
            agree = sequence_agreement(raw.phase_seq, enc.phase_seq)
            row = {
                "traj_id": dic.traj_id,
                "family": dic.family,
                "raw_status": raw.status,
                "enc_status": enc.status,
                "raw_SUCCESS_NEW": int(bool(raw.success_new)),
                "enc_SUCCESS_NEW": int(bool(enc.success_new)),
                "raw_SUCCESS_12S": int(bool(raw.success_12s)),
                "enc_SUCCESS_12S": int(bool(enc.success_12s)),
                "raw_n_actions": raw.n_result_actions,
                "enc_n_actions": enc.n_result_actions,
                "delta_n_actions": int(enc.n_result_actions - raw.n_result_actions),
                "raw_n_step_legal": raw.n_actions,
                "enc_n_step_legal": enc.n_actions,
                "raw_e_pos_mm": raw.e_pos_mm,
                "enc_e_pos_mm": enc.e_pos_mm,
                "raw_dtheta_deg": raw.dtheta_deg,
                "enc_dtheta_deg": enc.dtheta_deg,
                "raw_failures": "|".join(raw.failures or []),
                "enc_failures": "|".join(enc.failures or []),
                "seq_exact": int(agree["exact_match"]),
                "seq_lcs_over_max": agree["lcs_over_max"],
                "raw_phase_seq": " > ".join(raw.phase_seq),
                "enc_phase_seq": " > ".join(enc.phase_seq),
                "raw_wall_s": raw.wall_s,
                "enc_wall_s": enc.wall_s,
            }
            paired_rows.append(row)
            paired_seq.append({"traj_id": dic.traj_id, **agree})
            write_json(
                OUT / "trajectories" / f"{dic.traj_id}__m111_encode.json",
                _run_summary(enc),
            )
            print(
                f"  enc status={enc.status} NEW={enc.success_new} steps={enc.n_actions} "
                f"seq_exact={agree['exact_match']} lcs={agree['lcs_over_max']:.2f}",
                flush=True,
            )

        write_csv(OUT / "EXP2_PAIRED.csv", paired_rows)
        write_json(OUT / "EXP2_PHASE_SEQUENCES.json", paired_seq)
        n = len(paired_rows)
        paired_summary = {
            "n": n,
            "raw_success_new": int(sum(r["raw_SUCCESS_NEW"] for r in paired_rows)),
            "enc_success_new": int(sum(r["enc_SUCCESS_NEW"] for r in paired_rows)),
            "both_success": int(
                sum(1 for r in paired_rows if r["raw_SUCCESS_NEW"] and r["enc_SUCCESS_NEW"])
            ),
            "raw_only": int(
                sum(1 for r in paired_rows if r["raw_SUCCESS_NEW"] and not r["enc_SUCCESS_NEW"])
            ),
            "enc_only": int(
                sum(1 for r in paired_rows if r["enc_SUCCESS_NEW"] and not r["raw_SUCCESS_NEW"])
            ),
            "both_fail": int(
                sum(1 for r in paired_rows if not r["raw_SUCCESS_NEW"] and not r["enc_SUCCESS_NEW"])
            ),
            "frac_seq_exact": float(np.mean([r["seq_exact"] for r in paired_rows])) if n else None,
            "mean_seq_lcs_over_max": float(np.mean([r["seq_lcs_over_max"] for r in paired_rows]))
            if n
            else None,
            "mean_abs_delta_steps": float(np.mean([abs(r["delta_n_actions"]) for r in paired_rows]))
            if n
            else None,
        }
        write_json(OUT / "EXP2_SUMMARY.json", paired_summary)
    else:
        paired_summary = {"skipped": True}
        paired_rows = []

    # ---- Exp3 horizon from raw Oracle runs (tape actions, not entry-hold probes) ----
    n_acts = [r.n_result_actions for r in raw_runs]
    succ = [bool(r.success_new) for r in raw_runs]
    horiz = horizon_stats(n_acts, success_mask=succ)
    prim = primitive_durations(recon_logs)
    write_json(OUT / "EXP3_HORIZON.json", {"trajectory": horiz, "primitives": prim})
    write_csv(OUT / "EXP3_PRIMITIVE_DURATIONS.csv", prim)

    # Truncation diagnostic: success trajectories that would stop at 80 under P64
    trunc_rows = []
    for r, dic in zip(raw_runs, panel):
        trunc_rows.append(
            {
                "traj_id": dic.traj_id,
                "family": dic.family,
                "success_new": int(bool(r.success_new)),
                "n_actions": r.n_result_actions,
                "n_step_legal": r.n_actions,
                "would_truncate_at_80": int(r.n_result_actions > 80),
                "would_truncate_at_160": int(r.n_result_actions > 160),
                "phase_at_80": (
                    None
                    if r.n_result_actions <= 80 or not r.step_log.records
                    else r.step_log.records[min(80, len(r.step_log.records) - 1)].phase_coarse
                ),
            }
        )
    write_csv(OUT / "EXP3_TRUNCATION.csv", trunc_rows)

    master = {
        "generated": utc(),
        "seed": SEED,
        "n_ics": len(panel),
        "provenance_path": "PROVENANCE.json",
        "exp1": recon,
        "exp1_near_transition": near,
        "exp2": paired_summary,
        "exp3": horiz,
        "conclusion_inputs": {
            "frac_outside_all_balls": recon.get("frac_outside_all_balls"),
            "max_wlinf": recon.get("max_wlinf"),
            "mean_wlinf": recon.get("mean_wlinf"),
            "paired_raw_success": paired_summary.get("raw_success_new"),
            "paired_enc_success": paired_summary.get("enc_success_new"),
            "paired_both_success": paired_summary.get("both_success"),
            "frac_success_gt_80": horiz.get("frac_success_gt_80"),
            "frac_success_gt_160": horiz.get("frac_success_gt_160"),
        },
    }
    write_json(OUT / "D0_MASTER.json", master)
    write_report(master, phase_tbl, paired_rows, prim, trunc_rows, panel)
    print("\nD0 complete →", OUT, flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D0 M111 vs Precision Oracle expressivity")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on IC panel size")
    ap.add_argument("--skip-paired", action="store_true", help="Run Exp1/Exp3 only")
    args = ap.parse_args()
    run(limit=args.limit, skip_paired=args.skip_paired)


if __name__ == "__main__":
    main()
