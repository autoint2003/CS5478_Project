"""Part A — Empirical Audit of Production Precision Oracle Skill Structure.

Reads clean rollback-free on-policy episodes (train + val) and generates:
- SKILL_TRANSITIONS.json
- SKILL_DATA_AUDIT.json
Does NOT touch D0-D14, test split, or sealed P64.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import dim_names
from experiments.precision.d15_skill_specialized_imitation.io_util import write_json
from experiments.precision.d15_skill_specialized_imitation.paths import MANIFEST_045, OUT, RHO
from models.m111_checkpoint import HANDOFF, MOTION_K


def _stats_list(vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def _active_channels(raw_acts: np.ndarray, thr: float = 1e-3) -> dict[str, Any]:
    names = dim_names()
    if raw_acts.shape[0] == 0:
        return {}
    out = {}
    for j, name in enumerate(names):
        col = raw_acts[:, j]
        nz = float(np.mean(np.abs(col) > thr))
        out[name] = {
            "active_frac": nz,
            "mean_abs": float(np.mean(np.abs(col))),
            "max_abs": float(np.max(np.abs(col))),
            "min": float(np.min(col)),
            "max": float(np.max(col)),
        }
    return out


def run_part_a_audit() -> tuple[dict[str, Any], dict[str, Any]]:
    ext_path = OUT / "episodes" / "EXTRACTION_SUMMARY.json"
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))

    # Aggregate transitions at BOTH skill level and subphase level
    transitions_by_split: dict[str, Any] = {}
    skill_data_by_split: dict[str, Any] = {}
    subphase_data_by_split: dict[str, Any] = {}

    # Track exact val/train episodes per skill
    for sp in ("train", "val"):
        ep_rows = [m for m in ext["episodes"] if m["split"] == sp]

        sk_raw_acts: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        sk_tokens: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        sk_resids: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        sk_wlinf: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        sk_outside: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        sk_recon_abs_err: defaultdict[str, list[np.ndarray]] = defaultdict(list)

        sk_entry_obs: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        sk_exit_obs: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        sk_seg_lens: defaultdict[str, list[int]] = defaultdict(list)
        sk_donors: defaultdict[str, set[str]] = defaultdict(set)
        sk_episodes: defaultdict[str, list[str]] = defaultdict(list)
        sk_contact_modes: defaultdict[str, Counter] = defaultdict(Counter)
        sk_support_sides: defaultdict[str, Counter] = defaultdict(Counter)
        sk_bilateral_frac: defaultdict[str, list[bool]] = defaultdict(list)
        sk_fb_ctrls: defaultdict[str, Counter] = defaultdict(Counter)
        sk_subphases: defaultdict[str, Counter] = defaultdict(Counter)

        sub_raw_acts: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        sub_seg_lens: defaultdict[str, list[int]] = defaultdict(list)
        sub_fb_ctrls: defaultdict[str, Counter] = defaultdict(Counter)
        sub_contact_modes: defaultdict[str, Counter] = defaultdict(Counter)
        sub_donors: defaultdict[str, set[str]] = defaultdict(set)

        sk_trans: Counter = Counter()
        sub_trans: Counter = Counter()
        fsm_case_counts: Counter = Counter()
        seg_sequences: Counter = Counter()

        for m in ep_rows:
            z = np.load(OUT / m["npz_relpath"], allow_pickle=True)
            obs = np.asarray(z["observations"], np.float32)
            raw = np.asarray(z["raw_actions"], np.float32)
            recon = np.asarray(z["recon_actions"], np.float32)
            toks = np.asarray(z["tokens"], np.int64)
            resids = np.asarray(z["residuals"], np.float32)
            wlinf = np.asarray(z["wlinf"], np.float32)
            outside = np.asarray(z["outside_all_balls"], np.bool_)
            skills = [str(x) for x in z["skills"]]
            subphases = [str(x) for x in z["subphases"]]
            fb_ctrls = [str(x) for x in z["feedback_ctrls"]]
            c_modes = [str(x) for x in z["contact_mode"]]
            s_sides = [str(x) for x in z["support_side"]]
            bil = np.asarray(z["bilateral"], np.bool_)
            e_signed = np.asarray(z["e_signed_mm"], np.float32)
            e_pos = np.asarray(z["e_pos_mm"], np.float32)
            dtheta = np.asarray(z["dtheta_deg"], np.float32)
            alpha = np.asarray(z["alpha_up_deg"], np.float32)
            fn_L = np.asarray(z["fn_L"], np.float32)
            fn_R = np.asarray(z["fn_R"], np.float32)
            fn_tot = np.asarray(z["fn_tot"], np.float32)
            v_rel = np.asarray(z["v_rel_norm"], np.float32)
            fsm_cases = [str(x) for x in z["fsm_cases"]]

            if len(fsm_cases) > 0:
                fsm_case_counts[fsm_cases[0]] += 1

            seq = " -> ".join(s["skill"] for s in m["segments"]) + " -> TERMINAL_HANDOFF"
            seg_sequences[seq] += 1

            # Skill segments
            seen_sk = set()
            for seg in m["segments"]:
                sk = seg["skill"]
                a, b = int(seg["start"]), int(seg["end"])
                sk_seg_lens[sk].append(b - a)
                sk_donors[sk].add(m["donor_id"])
                if sk not in seen_sk:
                    sk_episodes[sk].append(m["traj_id"])
                    seen_sk.add(sk)
                sk_trans[(sk, seg["next_skill"])] += 1

                sk_raw_acts[sk].append(raw[a:b])
                sk_tokens[sk].append(toks[a:b])
                sk_resids[sk].append(resids[a:b])
                sk_wlinf[sk].append(wlinf[a:b])
                sk_outside[sk].append(outside[a:b])
                sk_recon_abs_err[sk].append(np.abs(recon[a:b] - raw[a:b]))
                sk_bilateral_frac[sk].extend(bil[a:b].tolist())
                for k in range(a, b):
                    sk_contact_modes[sk][c_modes[k]] += 1
                    sk_support_sides[sk][s_sides[k] or "NONE"] += 1
                    sk_fb_ctrls[sk][fb_ctrls[k]] += 1
                    sk_subphases[sk][subphases[k]] += 1

                sk_entry_obs[sk].append(
                    {
                        "traj_id": m["traj_id"],
                        "t": a,
                        "dx_mm": float(e_signed[a, 0]),
                        "dy_mm": float(e_signed[a, 1]),
                        "dz_mm": float(e_signed[a, 2]),
                        "e_pos_mm": float(e_pos[a]),
                        "dtheta_deg": float(dtheta[a]),
                        "alpha_up_deg": float(alpha[a]),
                        "bilateral": bool(bil[a]),
                        "fn_tot": float(fn_tot[a]),
                        "v_rel_norm": float(v_rel[a]),
                    }
                )
                sk_exit_obs[sk].append(
                    {
                        "traj_id": m["traj_id"],
                        "t": b - 1,
                        "dx_mm": float(e_signed[b - 1, 0]),
                        "dy_mm": float(e_signed[b - 1, 1]),
                        "dz_mm": float(e_signed[b - 1, 2]),
                        "e_pos_mm": float(e_pos[b - 1]),
                        "dtheta_deg": float(dtheta[b - 1]),
                        "alpha_up_deg": float(alpha[b - 1]),
                        "bilateral": bool(bil[b - 1]),
                        "fn_tot": float(fn_tot[b - 1]),
                        "v_rel_norm": float(v_rel[b - 1]),
                    }
                )

            # Subphase runs
            n = len(subphases)
            if n > 0:
                s0 = 0
                for i in range(1, n + 1):
                    if i == n or subphases[i] != subphases[s0] or skills[i] != skills[s0]:
                        sub_key = f"{skills[s0]}::{subphases[s0]}"
                        sub_seg_lens[sub_key].append(i - s0)
                        sub_raw_acts[sub_key].append(raw[s0:i])
                        sub_donors[sub_key].add(m["donor_id"])
                        for k in range(s0, i):
                            sub_fb_ctrls[sub_key][fb_ctrls[k]] += 1
                            sub_contact_modes[sub_key][c_modes[k]] += 1
                        nxt = (
                            f"{skills[i]}::{subphases[i]}"
                            if i < n
                            else "TERMINAL_HANDOFF"
                        )
                        sub_trans[(sub_key, nxt)] += 1
                        s0 = i

        transitions_by_split[sp] = {
            "n_episodes": len(ep_rows),
            "fsm_initial_cases": dict(fsm_case_counts),
            "episode_skill_sequences": dict(seg_sequences),
            "skill_transitions": {f"{a} -> {b}": c for (a, b), c in sk_trans.most_common()},
            "subphase_transitions": {f"{a} -> {b}": c for (a, b), c in sub_trans.most_common()},
        }

        sk_summary: dict[str, Any] = {}
        for sk in sorted(sk_seg_lens.keys()):
            raw_cat = np.concatenate(sk_raw_acts[sk], axis=0)
            tok_cat = np.concatenate(sk_tokens[sk], axis=0)
            res_cat = np.concatenate(sk_resids[sk], axis=0)
            wl_cat = np.concatenate(sk_wlinf[sk], axis=0)
            out_cat = np.concatenate(sk_outside[sk], axis=0)
            abs_err_cat = np.concatenate(sk_recon_abs_err[sk], axis=0)

            en = sk_entry_obs[sk]
            ex = sk_exit_obs[sk]
            n_steps = int(raw_cat.shape[0])
            sk_summary[sk] = {
                "n_donors": len(sk_donors[sk]),
                "donors": sorted(sk_donors[sk]),
                "n_episodes": len(sk_episodes[sk]),
                "episodes": sk_episodes[sk],
                "n_segments": len(sk_seg_lens[sk]),
                "n_steps": n_steps,
                "fraction_of_split_steps": float(n_steps / max(1, sum(m["n_steps"] for m in ep_rows))),
                "segment_length_stats": _stats_list(sk_seg_lens[sk]),
                "entry_state_stats": {
                    "dx_mm": _stats_list([x["dx_mm"] for x in en]),
                    "dz_mm": _stats_list([x["dz_mm"] for x in en]),
                    "e_pos_mm": _stats_list([x["e_pos_mm"] for x in en]),
                    "dtheta_deg": _stats_list([x["dtheta_deg"] for x in en]),
                    "alpha_up_deg": _stats_list([x["alpha_up_deg"] for x in en]),
                    "bilateral_frac": float(np.mean([x["bilateral"] for x in en])),
                },
                "exit_state_stats": {
                    "dx_mm": _stats_list([x["dx_mm"] for x in ex]),
                    "dz_mm": _stats_list([x["dz_mm"] for x in ex]),
                    "e_pos_mm": _stats_list([x["e_pos_mm"] for x in ex]),
                    "dtheta_deg": _stats_list([x["dtheta_deg"] for x in ex]),
                    "alpha_up_deg": _stats_list([x["alpha_up_deg"] for x in ex]),
                    "bilateral_frac": float(np.mean([x["bilateral"] for x in ex])),
                },
                "active_channels": _active_channels(raw_cat),
                "feedback_controller_steps": dict(sk_fb_ctrls[sk]),
                "subphase_steps": dict(sk_subphases[sk]),
                "contact_mode_steps": dict(sk_contact_modes[sk]),
                "support_side_steps": dict(sk_support_sides[sk]),
                "bilateral_step_frac": float(np.mean(sk_bilateral_frac[sk])),
                "m111_rho_045": {
                    "n_unique_tokens": len(set(tok_cat.tolist())),
                    "top10_tokens": [[int(k), int(v)] for k, v in Counter(tok_cat.tolist()).most_common(10)],
                    "outside_ball_frac": float(np.mean(out_cat)),
                    "mean_wlinf": float(np.mean(wl_cat)),
                    "max_wlinf": float(np.max(wl_cat)),
                    "per_channel_mean_abs_recon_err": {
                        name: float(np.mean(abs_err_cat[:, j]))
                        for j, name in enumerate(dim_names())
                    },
                    "residual_abs_mean": float(np.mean(np.abs(res_cat))),
                },
            }
        skill_data_by_split[sp] = sk_summary

        sub_summary: dict[str, Any] = {}
        for sub_k in sorted(sub_seg_lens.keys()):
            raw_cat = np.concatenate(sub_raw_acts[sub_k], axis=0)
            sub_summary[sub_k] = {
                "n_donors": len(sub_donors[sub_k]),
                "n_runs": len(sub_seg_lens[sub_k]),
                "n_steps": int(raw_cat.shape[0]),
                "run_length_stats": _stats_list(sub_seg_lens[sub_k]),
                "feedback_controller_steps": dict(sub_fb_ctrls[sub_k]),
                "contact_mode_steps": dict(sub_contact_modes[sub_k]),
                "active_channels": _active_channels(raw_cat),
            }
        subphase_data_by_split[sp] = sub_summary

    # Check donor overlap nuances in original SFT_MANIFEST
    train_donors = {m["donor_id"] for m in ext["episodes"] if m["split"] == "train"}
    val_donors = {m["donor_id"] for m in ext["episodes"] if m["split"] == "val"}
    exact_donor_overlap = sorted(train_donors & val_donors)
    train_suffix = {d.rsplit("_", 1)[-1]: d for d in train_donors}
    val_suffix = {d.rsplit("_", 1)[-1]: d for d in val_donors}
    shared_numeric_suffix = {
        suf: {"train_donor_id": train_suffix[suf], "val_donor_id": val_suffix[suf]}
        for suf in sorted(set(train_suffix) & set(val_suffix))
    }

    # Unobserved production skills (0 samples in D2 train & val)
    unobserved_production_skills = {
        "CORRECT_DX": {
            "source": "data_generation/oracles/precision/mechanics/support_transfer.py::correct_dx_support_transfer",
            "train_steps": 0,
            "val_steps": 0,
            "reason": "AXIS_V1 ex_tol_mm=12.0 and dz_safe_ex_mm=6.0; all D2 ICs have |dx| <= 6.0 mm, so assess_need sets dx_needed=False.",
            "status": "NO_SUPPORT_IN_CORPUS",
        },
        "CORRECT_DZ_OUTWARD": {
            "source": "data_generation/oracles/precision/corrections/axial_outward.py::correct_dz_outward",
            "train_steps": 0,
            "val_steps": 0,
            "reason": "All D2 DZ ICs have inward axial error (dz >= +10 mm); outward branch A_outward never triggered.",
            "status": "NO_SUPPORT_IN_CORPUS",
        },
        "ENTRY_GRIP_SETTLE": {
            "source": "data_generation/oracles/precision/state_machine.py::run_precision:346-386",
            "train_steps": 0,
            "val_steps": 0,
            "reason": "All 61 D2 ICs satisfy stable_instant=True at entry.",
            "status": "NO_SUPPORT_IN_CORPUS",
        },
        "RESTORE_DOWN_STANDALONE": {
            "source": "data_generation/oracles/precision/state_machine.py::run_precision:1006,1205",
            "train_steps": 0,
            "val_steps": 0,
            "reason": "Only triggered post-DX-S1 before outward DZ or exit; DX never ran.",
            "status": "NO_SUPPORT_IN_CORPUS",
        },
        "RECONFIGURE_A_B_C": {
            "source": "data_generation/oracles/precision/state_machine.py::run_precision:672-779",
            "train_steps": 0,
            "val_steps": 0,
            "reason": "allow_mid_precision_reconfigure=False in production PrecisionConfig; Case 3 falls through to sequential DZ/DX.",
            "status": "DISABLED_IN_PRODUCTION",
        },
    }

    # Specialist eligibility decision for D15
    specialist_decisions = {
        "CORRECT_DZ_INWARD": {
            "role": "HIGH_LEVEL_MOTION_SKILL",
            "split_or_unified": "SINGLE_SKILL_WITH_INTERNAL_SUBMODES",
            "rationale": (
                "Inside correct_dz_inward, S1_prep -> flip_to_UP -> pre_slip_hold -> "
                "slip_dualloop+brake+exit_hold -> return_to_DOWN -> exit_settle execute as one "
                "atomic temporal macro with S1/up_axis_w/up_tilt_actions memory carried across subphases. "
                "Only dzIn_slip_* has non-zero DualLoop slip (~13.9% of skill steps), while ~84% is "
                "support-aware rotation/settle. Well-supported in BOTH train (23 donors, 37 eps, 65,446 steps) "
                "and val (5 donors, 8 eps, 14,412 steps)."
            ),
            "train_adequate": True,
            "val_adequate": True,
            "data_limited": False,
        },
        "CORRECT_DTHETA": {
            "role": "HIGH_LEVEL_MOTION_SKILL",
            "split_or_unified": "SEPARATE_SPECIALIST_WITH_VAL_DATA_WARNING",
            "rationale": (
                "Distinct motion skill (pivot -> settle -> conditional restore_fingertips_down). "
                "Train has 12 donors / 15 episodes / 3,399 steps (4.85% of clean train steps). "
                "CRITICAL VALIDATION LIMITATION: D2's original val split has 0 pure DTHETA-family episodes; "
                "only 1 val episode (p34_ball_train_0019_COMBINED_dx2_dy0_dz10_th12, 1 donor, 35 steps) "
                "executes CORRECT_DTHETA, and it skips dtheta_restore_down_tilt (0 val steps vs 2,718 train steps). "
                "Must train/eval Arm C specialist for completeness, but mark val generalization DATA-LIMITED."
            ),
            "train_adequate": True,
            "val_adequate": False,
            "data_limited": True,
            "data_limited_scope": "validation (n_donors=1, n_episodes=1, n_steps=35, missing restore_down subphase)",
        },
        "FINAL_DOWN_AND_SETTLE": {
            "role": "PRE_HANDOFF_STABILIZATION_SKILL",
            "split_or_unified": "SEPARATE_SPECIALIST_SHORT_HORIZON",
            "rationale": (
                "Executes run_final_down_handoff_gate -> prepare_stable_handoff (settle_hold 25 steps / 0.50s) "
                "immediately before terminal HANDOFF across ALL 52 train (33 donors, 1,300 steps) and "
                "9 val (5 donors, 225 steps) episodes. Distinct control objective: bilateral force regulation "
                "(HoldModeGrip fn_hold=13N) + height hold (_height_hold_v_hand) + zero angular velocity -> "
                "stabilize object before HANDOFF. Short fixed segment length (25 steps < H=40), so local "
                "closed-loop eval tests stabilization survival at H=25/40 and readiness for HANDOFF."
            ),
            "train_adequate": True,
            "val_adequate": True,
            "data_limited": False,
            "note": "In all 61 D2 episodes, posture was already fingertips-DOWN at entry so final_restore_down did not execute (0 steps); all 1,525 steps are final_settle_hold.",
        },
        "CORRECT_DX": {"role": "UNOBSERVED_HIGH_LEVEL_SKILL", "train_adequate": False, "val_adequate": False, "data_limited": True},
        "CORRECT_DZ_OUTWARD": {"role": "UNOBSERVED_HIGH_LEVEL_SKILL", "train_adequate": False, "val_adequate": False, "data_limited": True},
    }

    skill_transitions = {
        "source_extraction": "results/experiments/d15_skill_specialized_imitation/episodes/EXTRACTION_SUMMARY.json",
        "d2_baseline_comparison": {
            "train_d2_raw_calls": int(ext["by_split"]["train"]["total_d2_step_legal_calls"]),
            "train_clean_on_policy_steps": int(ext["by_split"]["train"]["total_motion_steps"]),
            "train_rolled_back_calls_removed": int(ext["by_split"]["train"]["total_rolled_back_calls"]),
            "val_d2_raw_calls": int(ext["by_split"]["val"]["total_d2_step_legal_calls"]),
            "val_clean_on_policy_steps": int(ext["by_split"]["val"]["total_motion_steps"]),
            "val_rolled_back_calls_removed": int(ext["by_split"]["val"]["total_rolled_back_calls"]),
        },
        "by_split": transitions_by_split,
    }

    skill_data_audit = {
        "corpus": {
            "manifest": str(MANIFEST_045).replace("\\", "/"),
            "rho": RHO,
            "m111_motion_vocab": MOTION_K,
            "handoff_token": HANDOFF,
            "train_episodes": ext["by_split"]["train"]["n_episodes"],
            "train_donors": ext["by_split"]["train"]["n_donors"],
            "val_episodes": ext["by_split"]["val"]["n_episodes"],
            "val_donors": ext["by_split"]["val"]["n_donors"],
            "all_success_new": bool(ext["by_split"]["train"]["all_success_new"] and ext["by_split"]["val"]["all_success_new"]),
            "exact_donor_id_overlap": exact_donor_overlap,
            "donor_id_caveat_shared_numeric_suffix": shared_numeric_suffix,
            "test_and_p64_accessed": False,
        },
        "rollback_cleanup_audit": {
            "train_rolled_back_frac": float(
                ext["by_split"]["train"]["total_rolled_back_calls"]
                / max(1, ext["by_split"]["train"]["total_d2_step_legal_calls"])
            ),
            "val_rolled_back_frac": float(
                ext["by_split"]["val"]["total_rolled_back_calls"]
                / max(1, ext["by_split"]["val"]["total_d2_step_legal_calls"])
            ),
            "orphaned_res_actions_cleaned": [
                {
                    "traj_id": m["traj_id"],
                    "n_res_actions": m["n_result_actions"],
                    "n_clean_steps": m["n_steps"],
                    "n_orphaned_actions": m["n_result_actions"] - m["n_steps"],
                    "cause": "axial_inward.py:429/445 failed adaptive_fallback appended actions before restore_capture without del actions[-n_fail:]",
                }
                for m in ext["episodes"]
                if m["n_result_actions"] != m["n_steps"]
            ],
        },
        "observed_skills_by_split": skill_data_by_split,
        "observed_subphases_by_split": subphase_data_by_split,
        "unobserved_production_skills": unobserved_production_skills,
        "specialist_decisions": specialist_decisions,
    }

    write_json(OUT / "SKILL_TRANSITIONS.json", skill_transitions)
    write_json(OUT / "SKILL_DATA_AUDIT.json", skill_data_audit)
    return skill_transitions, skill_data_audit


if __name__ == "__main__":
    tr, da = run_part_a_audit()
    print("[Part A] Wrote SKILL_TRANSITIONS.json and SKILL_DATA_AUDIT.json")
    for sp in ("train", "val"):
        print(f"\n=== {sp} transitions ===")
        print(json.dumps(tr["by_split"][sp]["episode_skill_sequences"], indent=2))
        print(f"=== {sp} skills ===")
        for sk, info in da["observed_skills_by_split"][sp].items():
            print(
                f"  {sk}: donors={info['n_donors']} eps={info['n_episodes']} "
                f"segs={info['n_segments']} steps={info['n_steps']} ({100*info['fraction_of_split_steps']:.1f}%) "
                f"len_med={info['segment_length_stats']['median']:.0f} "
                f"uniq_tok={info['m111_rho_045']['n_unique_tokens']} out={info['m111_rho_045']['outside_ball_frac']:.4f}"
            )
            ch_str = ", ".join(
                f"{k}:{v['active_frac']:.2f}/{v['mean_abs']:.3f}"
                for k, v in info["active_channels"].items()
            )
            print(f"    channels (active_frac/mean_abs): {ch_str}")
            print(f"    entry dx={info['entry_state_stats']['dx_mm']['min']:.1f}..{info['entry_state_stats']['dx_mm']['max']:.1f}, "
                  f"dz={info['entry_state_stats']['dz_mm']['min']:.1f}..{info['entry_state_stats']['dz_mm']['max']:.1f}, "
                  f"th={info['entry_state_stats']['dtheta_deg']['min']:.1f}..{info['entry_state_stats']['dtheta_deg']['max']:.1f}, "
                  f"alpha={info['entry_state_stats']['alpha_up_deg']['min']:.1f}..{info['entry_state_stats']['alpha_up_deg']['max']:.1f}")
            print(f"    exit  dx={info['exit_state_stats']['dx_mm']['min']:.1f}..{info['exit_state_stats']['dx_mm']['max']:.1f}, "
                  f"dz={info['exit_state_stats']['dz_mm']['min']:.1f}..{info['exit_state_stats']['dz_mm']['max']:.1f}, "
                  f"th={info['exit_state_stats']['dtheta_deg']['min']:.1f}..{info['exit_state_stats']['dtheta_deg']['max']:.1f}, "
                  f"alpha={info['exit_state_stats']['alpha_up_deg']['min']:.1f}..{info['exit_state_stats']['alpha_up_deg']['max']:.1f}")
    print("\ndonor suffix caveat:", da["corpus"]["donor_id_caveat_shared_numeric_suffix"])
