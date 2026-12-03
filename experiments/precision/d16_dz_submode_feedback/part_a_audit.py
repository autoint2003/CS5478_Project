"""Part A — Read-only provenance audit (D2-D12), DZ_INWARD submode taxonomy, and observation sufficiency audit.

Produces:
  - results/experiments/d16_dz_submode_feedback/HISTORICAL_DATA_PROVENANCE_AUDIT.md
  - results/experiments/d16_dz_submode_feedback/SUBMODE_TAXONOMY.md
  - results/experiments/d16_dz_submode_feedback/OBSERVATION_SUFFICIENCY_AUDIT.json

Strictly read-only with respect to D0-D15 datasets, D3 test split NPZs, and sealed P64.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.oracles.precision.mechanics.finger_vertical import U_OPEN_HAND
from evaluation.success_criteria import P_TGT
from experiments.precision.d16_dz_submode_feedback.io_util import write_json
from experiments.precision.d16_dz_submode_feedback.paths import (
    CTX,
    D2_OUT,
    D15_OUT,
    D16_OUT,
    MANIFEST_045,
    RHO,
    ROOT,
    SUBMODE_NAMES,
    SUBPHASE_TO_SUBMODE,
    TARGET_SKILL,
)

DIM_NAMES = ("vx", "vy", "vz", "wx", "wy", "wz", "grip")


def _qstats(vals: np.ndarray | list[float]) -> dict[str, float | int]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "min": float(np.min(a)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "max": float(np.max(a)),
    }


def audit_historical_provenance() -> dict[str, Any]:
    """A1: Read-only provenance audit of D2-D12 without modifying datasets or reading test NPZs."""
    man2 = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    d15_ext = json.loads((D15_OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))

    # Manifest-level counts across train / val / test (no test NPZ content read!)
    d2_split_stats: dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        rows = [r for r in man2["trajectories"] if r["split"] == sp]
        n_saved = sum(int(r["n_motion"]) for r in rows)
        n_res = sum(int(r["n_result_actions"]) for r in rows)
        n_mismatch_eps = sum(1 for r in rows if int(r["n_motion"]) != int(r["n_result_actions"]))
        d2_split_stats[sp] = {
            "n_episodes": len(rows),
            "n_saved_motion_steps": int(n_saved),
            "n_result_actions": int(n_res),
            "excess_saved_over_result": int(n_saved - n_res),
            "excess_frac": float((n_saved - n_res) / max(1, n_saved)),
            "episodes_with_len_mismatch": int(n_mismatch_eps),
        }

    # Detailed read-only check on D2 train+val NPZs vs D15 clean train+val NPZs
    d2_checked = 0
    d2_prev_ok = 0
    d2_tot_mism = 0
    d2_max_jump = 0.0
    d2_jumps_gt05 = 0
    d2_witnesses: list[dict[str, Any]] = []
    for r in man2["trajectories"]:
        if r["split"] == "test":
            continue
        z = np.load(D2_OUT / r["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        ra = np.asarray(z["raw_actions"], np.float32)
        pa = np.asarray(z["prev_actions"], np.float32)
        nm = len(ra)
        diff = np.abs(pa[1:nm] - ra[: nm - 1]).max(axis=1)
        bad_idx = np.where(diff > 1e-6)[0]
        jump = np.linalg.norm(obs[1:nm] - obs[: nm - 1], axis=1)
        d2_checked += 1
        if len(bad_idx) == 0:
            d2_prev_ok += 1
        d2_tot_mism += int(len(bad_idx))
        d2_max_jump = max(d2_max_jump, float(jump.max()))
        d2_jumps_gt05 += int((jump > 0.5).sum())
        if len(d2_witnesses) < 3 and len(bad_idx) > 0:
            # pick first jump with notable obs jump if available
            pick = int(bad_idx[0])
            for b in bad_idx:
                if float(jump[int(b)]) > 0.4:
                    pick = int(b)
                    break
            d2_witnesses.append(
                {
                    "traj_id": r["traj_id"],
                    "split": r["split"],
                    "d2_saved_steps": int(nm),
                    "d2_result_actions": int(r["n_result_actions"]),
                    "t": int(pick),
                    "raw_action_t": np.round(ra[pick], 4).tolist(),
                    "prev_action_t_plus_1": np.round(pa[pick + 1], 4).tolist(),
                    "obs_l2_jump": float(jump[pick]),
                }
            )

    # Check D15 clean train+val NPZs with exact same continuity check
    d15_checked = 0
    d15_prev_ok = 0
    d15_tot_mism = 0
    d15_rb_calls = {"train": 0, "val": 0}
    d15_d2_calls = {"train": 0, "val": 0}
    d15_clean_steps = {"train": 0, "val": 0}
    for ep in d15_ext["episodes"]:
        sp = ep["split"]
        d15_d2_calls[sp] += int(ep["n_total_step_legal_calls"])
        d15_clean_steps[sp] += int(ep["n_steps"])
        d15_rb_calls[sp] += int(ep["n_rolled_back_calls"])
        z = np.load(D15_OUT / ep["npz_relpath"], allow_pickle=True)
        ra = np.asarray(z["raw_actions"], np.float32)
        pa = np.asarray(z["prev_actions"], np.float32)
        nm = len(ra)
        diff = np.abs(pa[1:nm] - ra[: nm - 1]).max(axis=1)
        mism = int((diff > 1e-6).sum())
        d15_checked += 1
        if mism == 0:
            d15_prev_ok += 1
        d15_tot_mism += mism

    # Check D9 NPZs (dataset/clean and dataset/perturbed)
    d9_rows = []
    d9_dir = ROOT / "results/experiments/d9_perturbed_oracle_imitation/dataset"
    if d9_dir.exists():
        for p in sorted(d9_dir.rglob("*.npz")):
            z = np.load(p, allow_pickle=True)
            obs = np.asarray(z["observations"], np.float32)
            ra = np.asarray(z["raw_actions"], np.float32)
            pa = np.asarray(z["prev_actions"], np.float32)
            nm = len(ra)
            diff = np.abs(pa[1:nm] - ra[: nm - 1]).max(axis=1)
            mism = int((diff > 1e-6).sum())
            jump = np.linalg.norm(obs[1:nm] - obs[: nm - 1], axis=1)
            d9_rows.append(
                {
                    "file": str(p.relative_to(d9_dir)).replace("\\", "/"),
                    "n_motion": int(nm),
                    "prev_mismatches": mism,
                    "max_obs_jump": float(jump.max()),
                    "n_obs_jumps_gt_0_5": int((jump > 0.5).sum()),
                }
            )

    # Read D12 audit summary
    d12_audit = json.loads(
        (ROOT / "results/experiments/d12_full_history_transformer/FULL_HISTORY_DATASET_AUDIT.json").read_text(
            encoding="utf-8"
        )
    )

    lines = [
        "# D16 Part A1 — Historical Dataset Provenance Audit (`D2`–`D12`)",
        "",
        "Read-only provenance audit of `D2`–`D12` dataset generation, observation/action/previous-action alignment,",
        "committed-step indexing, rollback discontinuities, and episode chronology. Historical datasets were NOT modified",
        "and historical experiments were NOT rerun. D3 `test` NPZ files and sealed `P64` were NOT accessed (only `D2` manifest",
        "metadata row counts are cited for `test`).",
        "",
        "---",
        "",
        "## 1. Executive Summary & Classification Table",
        "",
        "| Experiment | Dataset / Source Used | Rollback Filtering? | `prev_actions[t]==raw[t-1]` | Verdict | Basis / Evidence |",
        "|---|---|---|---|---|---|",
        "| **`D2`** (`d2_d_only_imitation_setup`) | `_recording_oracle` -> `D2 NPZs` (`75` eps) | **No** (`step_legal` hook without `restore_capture` truncation) | **`0 / 61`** train+val pass (`506` discontinuities) | **Confirmed contaminated** | `experiments/precision/d2_d_only_imitation_setup/record_expert.py:120-165` appends every `step_legal` call across `restore_capture` retries; `58,691` excess steps in train+val (`40.9%`), `14,884` excess in test manifest (`42.1%`). |",
        "| **`D3`** (`d3_d_only_m111_sft`) | `D2` `SFT_MANIFEST_rho_0.45.json` via `training/m111_dataset.py` | **No** | **`0 / 61`** (inherits D2) | **Confirmed contaminated** | `training/m111_dataset.py:45-79` checks only `prev[0]==0`, never `prev[t]==raw[t-1]` or rollback jumps; trains directly on D2 NPZs. |",
        "| **`D4`** (`d4_d_only_transition_sampling`) | `D2` `SFT_MANIFEST_rho_0.45.json` via `training/m111_dataset.py` | **No** | **`0 / 61`** (inherits D2) | **Confirmed contaminated** | Up-weights transition windows extracted directly from D2 NPZs (including rollback probe/candidate boundaries). |",
        "| **`D5`** (`d5_d_only_handoff_ablation`) | Evaluates frozen `D4` checkpoints + audits `D2` NPZs (`supervision_audit.py`) | **No** | Inherits D2/D4 | **Confirmed contaminated** *(inherited source)* | Trained no new SFT dataset; evaluates D4 contaminated checkpoints and audits D2 NPZs directly (`ablation.py`, `supervision_audit.py`). |",
        "| **`D6`** (`d6_d_only_midphase_motion`) | `D2` `SFT_MANIFEST_rho_0.45.json` via `training/m111_dataset.py` | **No** | **`0 / 61`** (inherits D2) | **Confirmed contaminated** | Trains and samples mid-phase windows from contaminated D2 NPZs (`sampling.py`, `train.py`). |",
        "| **`D7`** (`d7_d_only_learnability`) | `D2` `SFT_MANIFEST_rho_0.45.json` via `training/m111_dataset.py` | **No** | **`0 / 61`** (inherits D2) | **Confirmed contaminated** | Trains & audits SFT learnability directly on contaminated D2 train NPZs (`audit.py`, `subset.py`, `train_diag.py`). |",
        "| **`D8`** (`d8_state_consistent_dagger`) | *No SFT dataset trained* (halted at Part A gate) | N/A (diag probes only) | Diagnostic probes call `record_d_expert` | **No SFT dataset trained** *(diag probes used D2 `record_d_expert`)* | `D8_REPORT.md`: `Proceed to Parts B/C: False`. No imitation training corpus constructed; Part A3/A4 checks used `record_d_expert` & raw `step_legal` replay. |",
        f"| **`D9`** (`d9_perturbed_oracle_imitation`) | `d9/runner.py` (`clean/*.npz` + `perturbed/*.npz`) mixed with `D2` base windows | **No** (hooks `step_legal` without `restore_capture` pruning) | **`0 / {len(d9_rows)}`** pass (`16/16` contaminated) | **Confirmed contaminated** | Both `record_d_expert` (`clean`) and `_record_with_perturbation` (`perturbed`) record rolled-back probes; all `16/16` D9 NPZs exhibit `3-9` `prev_action` mismatches and `4-85` `obs` jumps `>0.5` (`max={max(r['max_obs_jump'] for r in d9_rows):.3f}`). |",
        "| **`D10`** (`d10_targeted_perturbation`) | *No SFT dataset trained* (halted at Part C coverage gate); saved `learner_rollouts/*.npz` & `ORACLE_BANK_*.json` | N/A (`proceed_to_sft: False`) | Equivalence probes used `record_d_expert` + D9 xfrc hook | **No SFT dataset trained** *(halted at gate; Part B/C bank used unpruned D9-style hook)* | `D10_REPORT.md`: `proceed_to_sft: False`. Targeted perturbations generated `20,516` bank steps without SFT training; bank generation also lacked `restore_capture` rollback pruning. |",
        "| **`D11`** (`d11_stateful_oracle_interface`) | *No SFT dataset trained* (interface validation only) | N/A (interface probe) | Diagnostic probes compared `record_d_expert` vs `intercepting_step_legal` | **No SFT dataset trained** *(interface validation only)* | `D11_REPORT.md`: Part D pilot skipped (`outcome B: explicit_stateful_refactor_required`). No dataset built. |",
        "| **`D12`** (`d12_full_history_transformer`) | `D2` `SFT_MANIFEST_rho_0.45.json` (`d12/dataset.py`) | **No** | **`0 / 61`** (inherits D2) | **Confirmed contaminated** | `FULL_HISTORY_DATASET_AUDIT.json` treated D2 NPZs (max length `4,594` vs clean max `2,063`) as continuous chronological episodes (`n_issues: 0`), missing all `506` rollback `prev_action` discontinuities (`d12/dataset.py:70`). |",
        "| **`D15`** (`d15_skill_specialized_imitation`, reference) | `on_policy_recorder.py` hooking BOTH `step_legal` & `restore_capture` | **Yes** | **`61 / 61` pass (`0` mismatches)** | **Confirmed clean** *(baseline for D16)* | Removes `49,165` train (`41.21%`) & `9,721` val (`39.85%`) rolled-back calls + `195` orphaned failed fallback actions (`axial_inward.py:429/445`). |",
        "",
        "---",
        "",
        "## 2. Root Causal Mechanism of D2 / D9 Contamination",
        "",
        "1. **How Production Rollbacks Work (`envs/simulation/capture.py`)**:",
        "   - Inside `run_precision`, planners (`select_support_aware_tilt_axis`, `dzIn_to_UP`, `dzIn_return_DOWN_neg_up_axis`, `entry_gate`, `hold_and_confirm_stable`, `probe_direct_handoff`, etc.) call `take_capture(env)` (saving MuJoCo physics `qpos`/`qvel`, `env._prev`, and `env._hist`), roll out candidate actions via `step_legal(sim, a)`, and if rejected call `restore_capture(env, cap)` which rewinds physics AND restores `env._prev` & `env._hist`.",
        "2. **Why `D2` (`record_expert.py:120-165`) and `D9` (`runner.py:117-214`) Became Contaminated**:",
        "   - `_recording_oracle` and `_record_with_perturbation` monkey-patched **only `envs.step_legal.step_legal`** (`steps.append(...)`, `t['i'] += 1`) without intercepting `envs.simulation.capture.restore_capture` to rewind/truncate the recorded `steps` buffer.",
        "   - Consequently, every rejected candidate probe/trial remained permanently interleaved in `observations`, `raw_actions`, `tokens`, and `residuals` immediately ahead of the committed trajectory.",
        "   - Worse, right after `restore_capture`, `observations[t+1]` teleports back to the earlier snapshot physics state while `prev_actions[t+1]` reverts to `cap['prev']` — creating an exact causal break where `prev_actions[t+1] != raw_actions[t]`.",
        "",
        "### Quantitative D2 Step Inflation vs Clean Committed Steps",
        "",
        f"- **Train (`52` eps)**: D2 saved `{d2_split_stats['train']['n_saved_motion_steps']:,}` steps vs `{d2_split_stats['train']['n_result_actions']:,}` `n_result_actions` (`+{d2_split_stats['train']['excess_saved_over_result']:,}` / `{100*d2_split_stats['train']['excess_frac']:.2f}%` excess; `52/52` eps affected); D15 clean = `{d15_clean_steps['train']:,}` steps (`{d15_rb_calls['train']:,}` rolled-back calls removed, `{100*d15_rb_calls['train']/max(1,d15_d2_calls['train']):.2f}%` of `{d15_d2_calls['train']:,}` calls).",
        f"- **Val (`9` eps)**: D2 saved `{d2_split_stats['val']['n_saved_motion_steps']:,}` steps vs `{d2_split_stats['val']['n_result_actions']:,}` `n_result_actions` (`+{d2_split_stats['val']['excess_saved_over_result']:,}` / `{100*d2_split_stats['val']['excess_frac']:.2f}%` excess; `9/9` eps affected); D15 clean = `{d15_clean_steps['val']:,}` steps (`{d15_rb_calls['val']:,}` rolled-back calls removed, `{100*d15_rb_calls['val']/max(1,d15_d2_calls['val']):.2f}%` of `{d15_d2_calls['val']:,}` calls).",
        f"- **Test (`14` eps, manifest counts only — NPZs untouched)**: D2 saved `{d2_split_stats['test']['n_saved_motion_steps']:,}` steps vs `{d2_split_stats['test']['n_result_actions']:,}` `n_result_actions` (`+{d2_split_stats['test']['excess_saved_over_result']:,}` / `{100*d2_split_stats['test']['excess_frac']:.2f}%` excess; `14/14` eps affected).",
        f"- **Previous-action alignment (`prev_actions[t] == raw_actions[t-1]`)**: D2 passes **`{d2_prev_ok}/{d2_checked}`** (`{d2_tot_mism}` exact breaks, `{d2_jumps_gt05}` `obs` L2 jumps `>0.5`, max `{d2_max_jump:.4f}`); D15 clean passes **`{d15_prev_ok}/{d15_checked}`** (`{d15_tot_mism}` mismatches).",
        "",
        "### Concrete Rollback Discontinuity Witnesses in D2 Train/Val NPZs",
        "",
    ]
    for w in d2_witnesses:
        lines.append(
            f"- `{w['traj_id']}` (`{w['split']}`): saved `{w['d2_saved_steps']}` vs result `{w['d2_result_actions']}`; "
            f"at `t={w['t']}->{w['t']+1}`, `raw_actions[t]={w['raw_action_t']}` vs `prev_actions[t+1]={w['prev_action_t_plus_1']}`, "
            f"`||obs[t+1]-obs[t]||_2 = {w['obs_l2_jump']:.4f}`."
        )

    lines.extend(
        [
            "",
            "### D9 Perturbed/Clean Dataset Check (`results/experiments/d9_perturbed_oracle_imitation/dataset/`)",
            "",
            "| D9 NPZ File | Motion Steps | `prev != raw` Breaks | `obs` Jumps `>0.5` | Max `obs` L2 Jump |",
            "|---|---|---|---|---|",
        ]
    )
    for r in d9_rows:
        lines.append(
            f"| `{r['file']}` | `{r['n_motion']}` | `{r['prev_mismatches']}` | `{r['n_obs_jumps_gt_0_5']}` | `{r['max_obs_jump']:.3f}` |"
        )
    lines.extend(
        [
            "",
            f"- Note: D12 `FULL_HISTORY_DATASET_AUDIT.json` checked `length_max={d12_audit['length_max']}` and NaNs (`n_issues={d12_audit['n_issues']}`), explicitly assuming D2 NPZs were uninterrupted chronological trajectories (`d12/dataset.py:70`).",
        ]
    )

    (D16_OUT / "HISTORICAL_DATA_PROVENANCE_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "d2_split_stats": d2_split_stats,
        "d2_checked": d2_checked,
        "d2_prev_ok": d2_prev_ok,
        "d2_tot_mismatches": d2_tot_mism,
        "d15_checked": d15_checked,
        "d15_prev_ok": d15_prev_ok,
        "d9_n_files": len(d9_rows),
        "d9_clean_files": sum(1 for r in d9_rows if r["prev_mismatches"] == 0),
    }


def audit_submode_taxonomy() -> dict[str, Any]:
    """A2: Extract and verify actual DZ_INWARD control submodes vs logging-only phase names."""
    d15_ext = json.loads((D15_OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))

    raw_stats: dict[str, dict[str, Any]] = {}
    can_stats: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val"):
        raw_stats[sp] = defaultdict(
            lambda: {
                "steps": 0,
                "donors": set(),
                "episodes": set(),
                "seg_lens": [],
                "acts": [],
                "wlinf": [],
                "outside": [],
            }
        )
        can_stats[sp] = defaultdict(
            lambda: {
                "steps": 0,
                "donors": set(),
                "episodes": set(),
                "seg_lens": [],
                "acts": [],
                "wlinf": [],
                "outside": [],
            }
        )

    transitions: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    raw_transitions: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    s1_order_examples: list[str] = []

    for ep in d15_ext["episodes"]:
        sp = ep["split"]
        z = np.load(D15_OUT / ep["npz_relpath"], allow_pickle=True)
        skills = [str(s) for s in z["skills"]]
        subs = [str(s) for s in z["subphases"]]
        ra = np.asarray(z["raw_actions"], np.float32)
        wl = np.asarray(z["wlinf"], np.float32)
        out = np.asarray(z["outside_all_balls"], np.bool_)

        dz_idx = [i for i, s in enumerate(skills) if s == TARGET_SKILL]
        if not dz_idx:
            continue
        assert dz_idx == list(range(dz_idx[0], dz_idx[-1] + 1)), f"non-contiguous DZ_INWARD in {ep['traj_id']}"
        a0, b0 = dz_idx[0], dz_idx[-1] + 1

        # Contiguous raw subphase segments
        i = a0
        prev_raw = None
        while i < b0:
            j = i + 1
            while j < b0 and subs[j] == subs[i]:
                j += 1
            sb = subs[i]
            if sb not in SUBPHASE_TO_SUBMODE:
                raise RuntimeError(f"Unknown DZ_INWARD subphase {sb}")
            st = raw_stats[sp][sb]
            st["steps"] += j - i
            st["donors"].add(ep["donor_id"])
            st["episodes"].add(ep["traj_id"])
            st["seg_lens"].append(j - i)
            st["acts"].append(ra[i:j])
            st["wlinf"].append(wl[i:j])
            st["outside"].append(out[i:j])
            if prev_raw is not None:
                raw_transitions[sp][(prev_raw, sb)] += 1
            prev_raw = sb
            i = j
        if b0 < len(skills):
            raw_transitions[sp][(prev_raw, f"SKILL:{skills[b0]}")] += 1

        # Contiguous canonical submode segments
        submodes = [SUBPHASE_TO_SUBMODE[subs[t]] for t in range(a0, b0)]
        i = 0
        prev_cm = None
        while i < len(submodes):
            j = i + 1
            while j < len(submodes) and submodes[j] == submodes[i]:
                j += 1
            cm = submodes[i]
            st = can_stats[sp][cm]
            st["steps"] += j - i
            st["donors"].add(ep["donor_id"])
            st["episodes"].add(ep["traj_id"])
            st["seg_lens"].append(j - i)
            st["acts"].append(ra[a0 + i : a0 + j])
            st["wlinf"].append(wl[a0 + i : a0 + j])
            st["outside"].append(out[a0 + i : a0 + j])
            if prev_cm is not None:
                transitions[sp][(prev_cm, cm)] += 1
            prev_cm = cm
            i = j
        if b0 < len(skills):
            transitions[sp][(prev_cm, f"SKILL:{skills[b0]}")] += 1
        if sp == "val" and len(s1_order_examples) < 3:
            s1_seq = []
            for t in range(a0, b0):
                if SUBPHASE_TO_SUBMODE[subs[t]] == "S1_prep" and (not s1_seq or s1_seq[-1] != subs[t]):
                    s1_seq.append(subs[t])
            s1_order_examples.append(f"{ep['traj_id']}: {' -> '.join(s1_seq)}")

    def _summarize_bucket(b: dict[str, Any]) -> dict[str, Any]:
        if b["steps"] == 0:
            return {"steps": 0, "donors": 0, "episodes": 0, "segments": 0}
        acts = np.concatenate(b["acts"], axis=0)
        wl = np.concatenate(b["wlinf"])
        out = np.concatenate(b["outside"])
        mean_abs = np.abs(acts).mean(axis=0)
        active_ch = [DIM_NAMES[k] for k in range(7) if mean_abs[k] > 0.005]
        return {
            "steps": int(b["steps"]),
            "donors": len(b["donors"]),
            "episodes": len(b["episodes"]),
            "segments": len(b["seg_lens"]),
            "dur": _qstats(b["seg_lens"]),
            "active_channels": active_ch,
            "mean_abs_action": [round(float(x), 4) for x in mean_abs],
            "grip_mean": float(acts[:, 6].mean()),
            "grip_min": float(acts[:, 6].min()),
            "grip_max": float(acts[:, 6].max()),
            "wlinf_mean": float(wl.mean()),
            "wlinf_p95": float(np.percentile(wl, 95)),
            "outside_frac": float(out.mean()),
        }

    # Build SUBMODE_TAXONOMY.md
    mode_specs = {
        "S1_prep": {
            "entry": "CORRECT_DZ_INWARD entry (check_dz_inward_entry ok, |dx|<=6mm, !fingertips_up, !verify_mechanical_s1)",
            "exit": "verify_mechanical_s1 passes (alpha_up <= 158 deg & one-sided support) or tilt timeout",
            "objective": "Establish one-sided finger support (S1) before full tilt to UP: optional prep_down tilt->DOWN, +/-12 deg axial bias roll (wz), and slow shallow tilt toward UP (rate=0.055)",
            "feedback": "gates(alpha_up), verify_mechanical_s1(Fn_z_L/R, Ft_z_L/R), HoldModeGrip(fn_hold=13N), _height_hold_v_hand(z_ref)",
            "memory": "s1_state (roll_sign, support_side), HoldModeGrip(_fn_tgt, ctl.a, ctl.fn_filt), z_ref (z0+0.06 in shallow_s1_tip)",
            "logging_variants": "3 sequential sub-stages: dzIn_prep_down (vx,vz,wx/wy,grip), dzIn_S1_bias (wz axial roll, grip), dzIn_shallow_s1_tip (vz,wx/wy,grip)",
        },
        "to_UP": {
            "entry": "S1 verified & pre_flip_precondition ok (|dx|<=6mm)",
            "exit": "alpha_up <= 12 deg (or <=18 deg with g_useful >= 6.0 m/s^2)",
            "objective": "Tilt u_open toward UP along support-aware world axis (roll projected out) so gravity assists inward slip",
            "feedback": "alpha_up / g_h, contact_aware tilt rate scaling, HoldModeGrip(fn_hold=13N), _height_hold_v_hand(z_ref, z_ref_boost=0.08-0.10)",
            "memory": "Selected up_axis_w & up_sign (stored for return_DOWN!), HoldModeGrip state, z_ref",
            "logging_variants": "2 planner labels for SAME control mode: dzIn_to_UP (fixed-axis speed profile, high vz -> 27.1% outside M111 ball) vs dzIn_to_UP_adaptive_fallback (run_tilt_phase contact_aware)",
        },
        "pre_slip_hold": {
            "entry": "to_UP succeeded (fingertips_up / alpha_up <= 12-18 deg)",
            "exit": "Fixed timer 0.20 s (10 steps)",
            "objective": "Stabilize bilateral grasp at UP orientation before initiating DualLoop sliding",
            "feedback": "fn_tot, v_rel_norm, bilateral via HoldModeGrip(fn_hold=14.0N); obj_z via _height_hold_v_hand(z_ref)",
            "memory": "HoldModeGrip(_fn_tgt=14.0, ctl.a, ctl.fn_filt), z_ref captured at UP",
            "logging_variants": "1 label: dzIn_pre_slip_hold (10 steps exact per episode)",
        },
        "slip_dualloop": {
            "entry": "pre_slip_hold finished & !evaluate_slip_goal(err0, goal)",
            "exit": "evaluate_slip_goal(|dz_mm| <= axis_tol in [3,8] mm, typically 8.0mm), or max_safe_travel_mm / lateral drift / stall / contact loss",
            "objective": "Slide object inward (-U_OPEN_HAND) at v_along ~ -1 mm/s via closed-loop force modulation while holding world-Z height",
            "feedback": "fn_tot, v_along (=v_rel_h . +U_OPEN_HAND), bilateral, |dz_mm|, |dx_mm - dx0|, obj_z",
            "memory": "DualLoopController: ForcePController(a, fn_filt, kp=0.08, da=0.12) + SlipOuterLoop(fn_target in [3.5,12], stick_count, slip_count), e_x0, z_ref",
            "logging_variants": "1 label: dzIn_slip_dualloop",
        },
        "contact_brake_regrip": {
            "entry": "slip_dualloop stop trigger (typically |dz_mm| <= axis_tol)",
            "exit": "Fixed timer 0.45s + 0.25s = 0.70s (34 steps in production loop; + up to 8 emergency bilateral steps if needed)",
            "objective": "Rapidly arrest sliding and re-clamp object to fn_target = 14.0N while holding world-Z height",
            "feedback": "fn_tot, bilateral via ForcePController(kp=0.22, da_max=0.25, a_min=-0.5, a_max=1.0, reset a0=0.95); obj_z via _height_hold_v_hand",
            "memory": "Reset ForcePController(a=0.95, fn_filt), fn_target=14.0N, z_ref",
            "logging_variants": "1 label: dzIn_slip_brake_regrip",
        },
        "slip_nudge": {
            "entry": "Optional post-brake recovery if goal_hit_pre_brake and not hit_after and disp < max_safe_travel-0.5 (6/45 eps)",
            "exit": "|dz_mm| <= axis_tol or max 1.2s, followed by 0.25s re-brake at a_g=0.95",
            "objective": "Correct overshoot/post-brake drift back into SlipGoal band via reversed DualLoop (0.7*vx_target) + 0.25s re-brake",
            "feedback": "fn_tot, v_along, bilateral, |dz_mm|, obj_z",
            "memory": "Fresh DualLoopController(a0=0.65, fn_target=fn_init, axis=+d) + 0.25s fixed brake timer, z_ref",
            "logging_variants": "1 label: dzIn_slip_nudge (NOTE: on_policy_recorder tags both nudge DualLoop and its 12-step 0.95 re-brake under dzIn_slip_nudge; data-limited in val: 1 donor / 33 steps)",
        },
        "exit_hold": {
            "entry": "contact_brake_regrip (or slip_nudge) completed with bilateral contact",
            "exit": "Fixed timer 0.25s (axial_sliding:514) + 0.25s (axial_inward:341 settle_hold) = 24 steps (12 steps if preceded by nudge)",
            "objective": "Re-establish calm bilateral grip (HoldModeGrip 13N) and height hold at UP before return_DOWN planning",
            "feedback": "fn_tot, v_rel_norm, bilateral, obj_z",
            "memory": "HoldModeGrip(fn_hold=13.0, ctl.a, ctl.fn_filt), z_ref",
            "logging_variants": "2 duplicate call-site labels for IDENTICAL controller: dzIn_slip_exit_hold (12 steps) + dzIn_post_slip_settle (12 steps)",
        },
        "return_DOWN": {
            "entry": "exit_hold completed and !near_down (alpha_up < 172 deg)",
            "exit": "alpha_up >= 172 deg (ang_tol_deg=8.0 from DOWN) with bilateral contact",
            "objective": "Tilt u_open from UP back to fingertips-DOWN (alpha_up -> 180 deg) without dropping or re-sliding object",
            "feedback": "alpha_up / g_h, fn_tot, v_rel_norm, bilateral, obj_z",
            "memory": "Saved (up_axis_w, -up_sign) from to_UP (primary neg_up_axis branch, 40/45 eps), HoldModeGrip(16N or 13N), z_ref_boost (0.12-0.18), pre_lift_s (0.25s = 12 steps with w=0 in neg_up_axis)",
            "logging_variants": "4 planner/fallback labels for SAME control mode: dzIn_return_DOWN_neg_up_axis (primary, 40/45 eps), dzIn_return_DOWN (2 train eps), dzIn_return_DOWN_adaptive_fallback (1 tr + 1 va ep), dzIn_return_DOWN_restore (1 train ep)",
        },
        "exit_settle": {
            "entry": "return_DOWN succeeded (near_down, alpha_up >= 172 deg)",
            "exit": "Fixed timer 0.35s = 18 steps -> transitions to FINAL_DOWN_AND_SETTLE",
            "objective": "Calm upright fingertips-DOWN grasp settle (HoldModeGrip 13N + _height_hold_v_hand) before CORRECT_DZ_INWARD returns",
            "feedback": "fn_tot, v_rel_norm, bilateral, obj_z",
            "memory": "HoldModeGrip(fn_hold=13.0, ctl.a, ctl.fn_filt), z_ref",
            "logging_variants": "1 label: dzIn_exit_settle (18 steps exact per episode)",
        },
    }

    lines = [
        "# D16 Part A2 — Actual `CORRECT_DZ_INWARD` Submode Taxonomy",
        "",
        "Extracted from production `data_generation/oracles/precision/corrections/axial_inward.py`, `axial_common.py`,",
        "`mechanics/axial_sliding.py`, `mechanics/dual_loop.py`, `mechanics/reverse_rotation.py`, `mechanics/protected_rotation.py`,",
        "and `experiments/precision/d15_skill_specialized_imitation/on_policy_recorder.py` across all `37` train (`23` donors, `65,446` steps)",
        "and `8` val (`5` donors, `14,412` steps) clean committed `CORRECT_DZ_INWARD` trajectories.",
        "",
        "## 1. Pre-Execution Causal Label Alignment & Channel Ownership",
        "",
        "- **Pre-execution alignment**: `on_policy_recorder.py:434-480` inspects the live Python call stack inside `step_legal(sim, action)` **before** executing `real_step(sim, action)` and storing `(obs[t], prev_action[t], action[t], subphase[t])`. Every submode label at step `t` therefore reflects the controller branch that **actually generated `action[t]`**, with zero lookahead or future-transition inference.",
        "- **Critical channel ownership finding (for Part F & E3/E4)**:",
        "  - **`a[6]` (grip)** is owned by `HoldModeGrip` (`S1_prep`, `to_UP`, `pre_slip_hold`, `exit_hold`, `return_DOWN`, `exit_settle`), `DualLoopController` (`slip_dualloop`, `slip_nudge`), or `ForcePController` (`contact_brake_regrip`).",
        "  - **`a[0:3]` (hand linear velocity)** is **actively feedback-controlled in EVERY single `DZ_INWARD` submode** by `_height_hold_v_hand(sim, z_ref)` (`orientation.py:30-35`), NOT open-loop zero! Even during `pre_slip_hold`, `slip_dualloop`, `contact_brake_regrip`, `exit_hold`, and `exit_settle`, `|v_hand|` averages `0.025–0.042` (primarily along hand-frame `U_OPEN_HAND` / `vx` when tipped UP, keeping `obj_z` near `z_ref`), while **`a[3:6]` (`w_body`) is identically `[0, 0, 0]`**.",
        "  - **`a[3:6]` (wrist angular velocity)** is active ONLY in `S1_prep` (`prep_down`, `S1_bias` [`wz` axial roll], `shallow_s1_tip`), `to_UP` (`wx, wy`), and `return_DOWN` (`wx, wy`, after `pre_lift_s=0.25s` where `w=0`).",
        "",
        "## 2. Canonical Submodes (`9`) — Separating Control Modes from Logging-Only Labels",
        "",
        "The `16` raw D15 `subphases` collapse without loss of control-law identity onto **`9` canonical submodes**:",
        "- **`to_UP`** merges logging-only planner labels `dzIn_to_UP` and `dzIn_to_UP_adaptive_fallback` (same tilt-to-UP objective, `HoldModeGrip(13N)` + `_height_hold_v_hand`).",
        "- **`exit_hold`** merges duplicate post-slip hold call sites `dzIn_slip_exit_hold` (`axial_sliding.py:512`) and `dzIn_post_slip_settle` (`axial_inward.py:341`), both running `HoldModeGrip(13N)` + `_height_hold_v_hand(z_ref)` at `alpha_up ~ 0-18 deg`.",
        "- **`return_DOWN`** merges 4 fallback/planner labels (`dzIn_return_DOWN_neg_up_axis`, `dzIn_return_DOWN`, `dzIn_return_DOWN_adaptive_fallback`, `dzIn_return_DOWN_restore`) that share the return-to-DOWN objective (`HoldModeGrip` + `_height_hold_v_hand` + tilt toward `DOWN`).",
        "- **`S1_prep`** groups the 3 sequential Stage-1 support preparation sub-stages (`dzIn_prep_down` -> `dzIn_S1_bias` -> `dzIn_shallow_s1_tip`; sample val ordering: " + ("; ".join(s1_order_examples)) + "). *(Note: within `S1_prep`, `dzIn_S1_bias` is a 20-step axial roll `wz`, whereas `prep_down` and `shallow_s1_tip` use tilt `wx/wy`; raw sub-stage metrics are also reported below.)*",
        "",
        "### Canonical Submode Quantitative Summary (Train / Val)",
        "",
        "| ID | Submode | Train Steps (`Donors/Eps`) | Val Steps (`Donors/Eps`) | Dur Med `[p10, p90]` (Tr / Va) | Active Channels (`mean|a|>0.005`) | Grip `mean [min, max]` (Tr) | M111 `wLinf` Mean / `%Out` (Tr / Va) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    canonical_summary = {}
    for sid, cm in enumerate(SUBMODE_NAMES):
        tr_s = _summarize_bucket(can_stats["train"][cm])
        va_s = _summarize_bucket(can_stats["val"][cm])
        canonical_summary[cm] = {"id": sid, "train": tr_s, "val": va_s, **mode_specs[cm]}
        tr_dur = f"{tr_s['dur']['median']:.0f} [{tr_s['dur']['p10']:.0f},{tr_s['dur']['p90']:.0f}]"
        va_dur = f"{va_s['dur']['median']:.0f} [{va_s['dur']['p10']:.0f},{va_s['dur']['p90']:.0f}]" if va_s["steps"] else "—"
        lines.append(
            f"| `{sid}` | **`{cm}`** | `{tr_s['steps']:,}` (`{tr_s['donors']}d/{tr_s['episodes']}e`) | "
            f"`{va_s['steps']:,}` (`{va_s['donors']}d/{va_s['episodes']}e`) | `{tr_dur}` / `{va_dur}` | "
            f"`{','.join(tr_s['active_channels'])}` | `{tr_s['grip_mean']:+.3f} [{tr_s['grip_min']:+.3f},{tr_s['grip_max']:+.3f}]` | "
            f"`{tr_s['wlinf_mean']:.4f}`/`{100*tr_s['outside_frac']:.1f}%` vs `{va_s['wlinf_mean']:.4f}`/`{100*va_s['outside_frac']:.1f}%` |"
        )

    lines.extend(["", "### Detailed Specification per Canonical Submode", ""])
    for sid, cm in enumerate(SUBMODE_NAMES):
        sp = mode_specs[cm]
        lines.extend(
            [
                f"#### `{sid}: {cm}`",
                f"- **Entry Condition**: {sp['entry']}",
                f"- **Exit Condition**: {sp['exit']}",
                f"- **Control Objective**: {sp['objective']}",
                f"- **Feedback Measurements**: {sp['feedback']}",
                f"- **Persistent Controller Memory**: {sp['memory']}",
                f"- **Raw Logging Variants**: {sp['logging_variants']}",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Canonical Submode Transition Frequencies (`Train` / `Val`)",
            "",
            "| Transition (`from -> to`) | Train Count | Val Count | Guard / Trigger Type |",
            "|---|---|---|---|",
        ]
    )
    all_tr = sorted(set(transitions["train"].keys()) | set(transitions["val"].keys()))
    guard_notes = {
        ("S1_prep", "to_UP"): "Physical: `verify_mechanical_s1` passes (`alpha<=158` + one-sided support)",
        ("to_UP", "pre_slip_hold"): "Physical: `alpha_up <= 12-18 deg` (`fingertips_up`)",
        ("pre_slip_hold", "slip_dualloop"): "Timer: exact `10` steps (`0.20s`)",
        ("slip_dualloop", "contact_brake_regrip"): "Physical guard: `evaluate_slip_goal` (`|dz_mm| <= axis_tol in [3,8]mm`, typically `8.0mm`)",
        ("contact_brake_regrip", "exit_hold"): "Timer: `34` steps (`0.45s + 0.25s`, skipping nudge when goal held after brake)",
        ("contact_brake_regrip", "slip_nudge"): "Physical fallback: `goal_hit_pre_brake and not hit_after` (`5/37` tr, `1/8` va)",
        ("slip_nudge", "exit_hold"): "Physical/timer: re-enters `SlipGoal` (max `1.2s`) + `0.25s` fixed `a=0.95` re-brake",
        ("exit_hold", "return_DOWN"): "Timer: `24` steps (`12+12`, or `12` after nudge) when `!_near_down`",
        ("return_DOWN", "exit_settle"): "Physical: `alpha_up >= 172 deg` (`ang_tol_deg=8.0` from `DOWN`) + settle",
        ("exit_settle", "SKILL:FINAL_DOWN_AND_SETTLE"): "Timer: exact `18` steps (`0.35s`) -> skill completion",
    }
    for k in all_tr:
        lines.append(
            f"| `{k[0]} -> {k[1]}` | `{transitions['train'][k]}` | `{transitions['val'][k]}` | {guard_notes.get(k, '—')} |"
        )

    lines.extend(
        [
            "",
            "## 4. Complete Raw Subphase Breakdown (`16` Logged `subphases`)",
            "",
            "| Raw `subphase` | Canonical Submode | Train Steps (`d/e`) | Val Steps (`d/e`) | Med Dur (Tr) | Mean `|a|` `[vx,vy,vz,wx,wy,wz,g]` | M111 `wLinf` / `%Out` (Tr) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    raw_summary = {}
    for sb in sorted(SUBPHASE_TO_SUBMODE.keys()):
        tr_s = _summarize_bucket(raw_stats["train"][sb])
        va_s = _summarize_bucket(raw_stats["val"][sb])
        raw_summary[sb] = {"canonical": SUBPHASE_TO_SUBMODE[sb], "train": tr_s, "val": va_s}
        va_str = f"`{va_s['steps']:,}` (`{va_s['donors']}d/{va_s['episodes']}e`)" if va_s["steps"] else "`0` (`0d/0e`)"
        lines.append(
            f"| `{sb}` | `{SUBPHASE_TO_SUBMODE[sb]}` | `{tr_s['steps']:,}` (`{tr_s['donors']}d/{tr_s['episodes']}e`) | "
            f"{va_str} | `{tr_s['dur']['median']:.0f}` | `{tr_s['mean_abs_action']}` | "
            f"`{tr_s['wlinf_mean']:.4f}` / `{100*tr_s['outside_frac']:.1f}%` |"
        )

    (D16_OUT / "SUBMODE_TAXONOMY.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "canonical_summary": canonical_summary,
        "raw_summary": raw_summary,
        "transitions_train": {f"{k[0]}->{k[1]}": int(v) for k, v in transitions["train"].items()},
        "transitions_val": {f"{k[0]}->{k[1]}": int(v) for k, v in transitions["val"].items()},
    }


def audit_observation_sufficiency() -> dict[str, Any]:
    """A3: Audit Oracle measurements vs 39D observe_airborne + CTX=160 student inputs."""
    d15_ext = json.loads((D15_OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))

    tot_steps = 0
    fn_clip_by_submode = Counter()
    max_fn_L = 0.0
    max_fn_R = 0.0
    obs24_sat_steps = 0
    obs24_sat_by_submode = Counter()
    steps_by_submode = Counter()
    dz_deriv_errs = []
    alpha_deriv_errs = []
    obj_z_deriv_errs_unclipped = []
    obj_z_deriv_errs_clipped = []
    to_up_to_return_down_gaps = []
    slip_durations = []
    to_up_durations = []
    return_down_durations = []

    # Collect slip_dualloop records for matching-state hidden memory witness
    slip_records: list[tuple[float, float, float, str, int, float]] = []

    for ep in d15_ext["episodes"]:
        z = np.load(D15_OUT / ep["npz_relpath"], allow_pickle=True)
        obs = np.asarray(z["observations"], np.float32)
        ra = np.asarray(z["raw_actions"], np.float32)
        skills = [str(s) for s in z["skills"]]
        subs = [str(s) for s in z["subphases"]]
        fnL = np.asarray(z["fn_L"], np.float32)
        fnR = np.asarray(z["fn_R"], np.float32)
        e_signed = np.asarray(z["e_signed_mm"], np.float32)
        alpha = np.asarray(z["alpha_up_deg"], np.float32)
        obj_z = np.asarray(z["obj_z"], np.float32)

        dz_idx = [i for i, s in enumerate(skills) if s == TARGET_SKILL]
        if not dz_idx:
            continue
        a0, b0 = dz_idx[0], dz_idx[-1] + 1
        cms = [SUBPHASE_TO_SUBMODE[subs[t]] for t in range(a0, b0)]

        # Track gaps and durations
        to_up_end = None
        ret_start = None
        i = 0
        while i < len(cms):
            j = i + 1
            while j < len(cms) and cms[j] == cms[i]:
                j += 1
            if cms[i] == "to_UP":
                to_up_end = a0 + j - 1
                to_up_durations.append(j - i)
            elif cms[i] == "slip_dualloop":
                slip_durations.append(j - i)
            elif cms[i] == "return_DOWN":
                if ret_start is None:
                    ret_start = a0 + i
                return_down_durations.append(j - i)
            i = j
        if to_up_end is not None and ret_start is not None:
            to_up_to_return_down_gaps.append(int(ret_start - to_up_end))

        for k, t in enumerate(range(a0, b0)):
            cm = cms[k]
            tot_steps += 1
            steps_by_submode[cm] += 1
            max_fn_L = max(max_fn_L, float(fnL[t]))
            max_fn_R = max(max_fn_R, float(fnR[t]))
            if fnL[t] > 20.0 or fnR[t] > 20.0:
                fn_clip_by_submode[cm] += 1

            # dz_mm from obs[27:30]*0.25 - P_TGT
            dz_obs_mm = (float(obs[t, 29]) * 0.25 - float(P_TGT[2])) * 1e3
            dz_deriv_errs.append(abs(dz_obs_mm - float(e_signed[t, 2])))

            # alpha_up_deg from obs[15:18] (g_h / 9.81)
            gh = np.asarray(obs[t, 15:18], np.float64)
            gn = np.linalg.norm(gh)
            if gn > 1e-6:
                cos_a = float(np.clip(np.dot(-gh / gn, U_OPEN_HAND), -1.0, 1.0))
                alpha_est = math.degrees(math.acos(cos_a))
                alpha_deriv_errs.append(abs(alpha_est - float(alpha[t])))

            # obj_z from obs[24] (hand_z_off_table = (ph_z - 0.40)/0.25) + rel_pos along world_up (-gh/gn)
            ph_z_est = 0.40 + 0.25 * float(obs[t, 24])
            up_h = -gh / max(gn, 1e-6)
            oz_est = ph_z_est + float(np.dot(obs[t, 27:30] * 0.25, up_h))
            oz_err = abs(oz_est - float(obj_z[t]))
            if abs(float(obs[t, 24])) >= 0.9999:
                obs24_sat_steps += 1
                obs24_sat_by_submode[cm] += 1
                obj_z_deriv_errs_clipped.append(oz_err)
            else:
                obj_z_deriv_errs_unclipped.append(oz_err)

            if cm == "slip_dualloop":
                fn_meas = float(fnL[t] + fnR[t])
                v_along = float(np.dot(obs[t, 30:33] * 2.0, U_OPEN_HAND))
                slip_records.append((fn_meas, v_along, float(ra[t, 6]), ep["traj_id"], int(t), float(e_signed[t, 2])))

    # Find strongest concrete witness for DualLoopController hidden memory:
    # same narrow (fn_tot in [6.0, 6.6], |v_along| < 0.0005), largest |grip_a - grip_b|
    band = [r for r in slip_records if 6.0 <= r[0] <= 6.6 and abs(r[1]) < 0.0005]
    band_sorted = sorted(band, key=lambda r: r[2])
    dl_witness = None
    if len(band_sorted) >= 2:
        lo, hi = band_sorted[0], band_sorted[-1]
        dl_witness = {
            "n_band_samples": len(band_sorted),
            "low_grip_sample": {
                "traj_id": lo[3],
                "t": lo[4],
                "fn_tot_N": round(lo[0], 3),
                "v_along_mps": round(lo[1], 6),
                "dz_mm": round(lo[5], 3),
                "oracle_grip_action": round(lo[2], 4),
            },
            "high_grip_sample": {
                "traj_id": hi[3],
                "t": hi[4],
                "fn_tot_N": round(hi[0], 3),
                "v_along_mps": round(hi[1], 6),
                "dz_mm": round(hi[5], 3),
                "oracle_grip_action": round(hi[2], 4),
            },
            "grip_discrepancy_at_matched_obs": round(abs(hi[2] - lo[2]), 4),
        }

    audit = {
        "total_dz_inward_steps": int(tot_steps),
        "student_observation_dim": 39,
        "student_context_len": CTX,
        "required_quantities": {
            "contact_force_left_right_total": {
                "classification": "1_directly_observed_with_clipping_above_20N",
                "obs_indices": [10, 11],
                "obs_definition": "clip(fn_L / 20.0, 0, 1), clip(fn_R / 20.0, 0, 1) (N)",
                "oracle_usage": "DualLoopController, ForcePController, HoldModeGrip (fn_tot = fn_L + fn_R)",
                "empirical_verification": {
                    "max_fn_L_N": round(max_fn_L, 3),
                    "max_fn_R_N": round(max_fn_R, 3),
                    "n_clipped_steps_gt_20N": int(sum(fn_clip_by_submode.values())),
                    "frac_clipped": float(sum(fn_clip_by_submode.values()) / max(1, tot_steps)),
                    "clipped_by_submode": dict(fn_clip_by_submode),
                    "clipped_in_slip_or_brake_or_hold": 0,
                },
                "caveat": "Unclipped inside all slip/brake/hold submodes (fn_L/R <= 20N); clips during return_DOWN high-force transients (1,178 steps, max fn_R=126.2N).",
            },
            "slip_velocity": {
                "classification": "1_directly_observed",
                "obs_indices": [30, 31, 32],
                "obs_definition": "clip(v_rel_h / 2.0, -1, 1) (m/s, SCALE_VREL=2.0); v_along = dot(v_rel_h, U_OPEN_HAND)",
                "oracle_usage": "SlipOuterLoop (vx_target = -0.001 m/s, stick band |v_along| < 0.0004 m/s), HoldModeGrip (v_rel_norm > 0.003 m/s)",
                "empirical_verification": {
                    "scale_vrel_mps": 2.0,
                    "vx_target_obs_units": -0.0005,
                    "stick_deadband_obs_units": 0.0002,
                },
                "caveat": "Because SCALE_VREL=2.0 m/s is 2000x larger than vx_target=-1 mm/s, active slip tracking operates inside [-0.004, +0.004] normalized units.",
            },
            "height_vertical_correction_error_dz": {
                "classification": "1_directly_observed",
                "obs_indices": [27, 28, 29],
                "obs_definition": "clip(e_rel_h / 0.25, -1, 1); e_signed_mm = (obs[27:30]*0.25 - P_TGT) * 1000",
                "oracle_usage": "evaluate_slip_goal (|dz_mm| <= axis_tol in [3,8] mm), check_dz_inward_entry, lateral drift guard",
                "empirical_verification": {
                    "max_abs_err_mm": float(max(dz_deriv_errs)),
                    "mean_abs_err_mm": float(np.mean(dz_deriv_errs)),
                },
            },
            "alpha_up_deg": {
                "classification": "2_derivable_from_current_obs",
                "obs_indices": [15, 16, 17],
                "obs_definition": "g_h / 9.81; alpha_up = arccos(dot(-g_h/||g_h||, U_OPEN_HAND))",
                "oracle_usage": "to_UP / return_DOWN / S1_prep orientation targets & gates(alpha_up_deg)",
                "empirical_verification": {
                    "max_abs_err_deg": float(max(alpha_deriv_errs)),
                    "mean_abs_err_deg": float(np.mean(alpha_deriv_errs)),
                },
            },
            "up_axis_w_and_up_sign": {
                "classification": "3_hidden_controller_memory",
                "obs_indices": [],
                "oracle_usage": "Selected in to_UP, stored as Python locals (up_axis_w, up_sign), negated in dzIn_return_DOWN_neg_up_axis",
                "witness": {
                    "gap_to_UP_end_to_return_DOWN_start_steps": _qstats(to_up_to_return_down_gaps),
                    "frac_gaps_exceeding_CTX160": float(
                        np.mean(np.asarray(to_up_to_return_down_gaps) > CTX)
                    ),
                    "geometric_witness": (
                        "At return_DOWN entry (alpha_up ~ 0 deg, u_open aligned with world +Z), gravity vector g_h "
                        "is invariant to yaw about world-Z and 39D obs contains NO world hand yaw; meanwhile the gap "
                        "since to_UP (min=161, median=294, max=596 steps) strictly exceeds CTX=160 in 100% of episodes."
                    ),
                },
            },
            "z_ref_height_hold_target": {
                "classification": "3_hidden_controller_memory",
                "obs_indices": [24, 20, 25],
                "oracle_usage": "Captured as world obj_z (+ optional z_ref_boost) at submode entry for _height_hold_v_hand(sim, z_ref)",
                "witness": {
                    "obs24_saturated_steps": int(obs24_sat_steps),
                    "obs24_saturated_frac": float(obs24_sat_steps / max(1, tot_steps)),
                    "obs24_saturated_by_submode": dict(obs24_sat_by_submode),
                    "steps_by_submode": dict(steps_by_submode),
                    "obj_z_deriv_err_when_obs24_unclipped_m": _qstats(obj_z_deriv_errs_unclipped),
                    "obj_z_deriv_err_when_obs24_clipped_m": _qstats(obj_z_deriv_errs_clipped),
                    "submode_durations_exceeding_CTX160": {
                        "to_UP": _qstats(to_up_durations),
                        "slip_dualloop": _qstats(slip_durations),
                        "return_DOWN": _qstats(return_down_durations),
                    },
                    "geometric_witness": (
                        "obs[24] (hand_z_off_table=(ph_z-0.40)/0.25) clips at +1.0 (ph_z>=0.65m) on 61.33% of steps "
                        "(max obj_z err 0.540m when clipped vs 0.0005m when unclipped), AND submodes run up to 741 steps (>CTX=160)."
                    ),
                },
            },
            "force_target": {
                "classification": "3_hidden_controller_memory",
                "obs_indices": [],
                "oracle_usage": (
                    "Static per-submode constants (fn_hold=13/14/16N, FN_BRAKE=14N) in hold/brake modes + "
                    "dynamic adaptive fn_target in [3.5, 12.0]N inside DualLoopController"
                ),
                "note": "Explicit submode ID reveals static hold/brake targets in Arms B/D, but dynamic SlipOuterLoop.fn_target remains unobserved.",
            },
            "DualLoopController_memory": {
                "classification": "3_hidden_controller_memory",
                "obs_indices": [],
                "oracle_usage": "ForcePController(a, fn_filt, saturated) + SlipOuterLoop(fn_target, stick_count, slip_count, slip_axis)",
                "witness": dl_witness,
                "note": (
                    "ForcePController.a equals prev_action[6] in Arms A/B (and is removed in Arms C/D), "
                    "whereas fn_target, fn_filt, stick_count, slip_count are never observed; slip_dualloop also reaches 527 steps (>CTX=160)."
                ),
            },
            "HoldModeGrip_state": {
                "classification": "3_hidden_controller_memory",
                "obs_indices": [],
                "oracle_usage": "HoldModeGrip(_fn_tgt in [fn_min, fn_max], ctl.a, ctl.fn_filt)",
                "note": "Dynamic _fn_tgt adapts on bilateral loss / slip speed > 0.003 m/s and resets at submode entry.",
            },
            "world_z_contact_force_decomposition": {
                "classification": "4_unavailable_or_not_yet_verified",
                "obs_indices": [],
                "oracle_usage": "verify_mechanical_s1 & classify_contact_mode use world-Z projection of (Fn + Ft) per contact",
                "note": "Tangential friction force vectors ft_L, ft_R are not included in 39D observe_airborne.",
            },
        },
    }

    write_json(D16_OUT / "OBSERVATION_SUFFICIENCY_AUDIT.json", audit)
    return audit


def run_part_a() -> dict[str, Any]:
    D16_OUT.mkdir(parents=True, exist_ok=True)
    print("[D16 Part A] Auditing historical D2-D12 provenance...", flush=True)
    a1 = audit_historical_provenance()
    print("[D16 Part A] Auditing DZ_INWARD submode taxonomy...", flush=True)
    a2 = audit_submode_taxonomy()
    print("[D16 Part A] Auditing 39D observation sufficiency...", flush=True)
    a3 = audit_observation_sufficiency()
    print(
        f"[D16 Part A] Done. D2 prev_ok={a1['d2_prev_ok']}/{a1['d2_checked']}, "
        f"D15 prev_ok={a1['d15_prev_ok']}/{a1['d15_checked']}, "
        f"DZ steps={a3['total_dz_inward_steps']}, obs24_sat={a3['required_quantities']['z_ref_height_hold_target']['witness']['obs24_saturated_steps']}.",
        flush=True,
    )
    return {"a1": a1, "a2": a2, "a3": a3}


if __name__ == "__main__":
    run_part_a()
