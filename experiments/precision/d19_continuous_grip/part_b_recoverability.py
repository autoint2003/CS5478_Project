"""Part B — Local Expert Recoverability Audit on Matched Existing D18 Training-Donor Learner States."""

from __future__ import annotations

import json
import pickle
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from envs.observations.airborne_obs import observe_airborne
from envs.simulation.capture import take_snapshot
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d17_goal_conditioned_feedback.features import (
    extract_raw_phys,
    normalize_phys,
    normalize_ref,
)
from experiments.precision.d18_slip_dagger.build_train_bank import BANK_PATH
from experiments.precision.d18_slip_dagger.dagger_collect import select_balanced_train_restarts
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    check_local_slip_domain,
    make_slip_goal,
    restore_d18_ic,
    restore_d18_snapshot,
)
from experiments.precision.d18_slip_dagger.models_d18 import (
    D18_ARM_LABELS,
    D18ClosedLoopPolicy,
    load_d18_checkpoint,
)
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D17_DATASET_DIR,
    D18_CKPT_DIR,
    D18_DATASET_DIR,
    D19_OUT,
    MAX_SLIP_STEPS,
    RHO,
    SLIP_SUBMODE_ID,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
from models.m111_checkpoint import load_m111_book

CATEGORIES = (
    "over_squeezed_stalled",
    "high_force_oscillatory",
    "normal_slip",
    "approaching_contact_loss",
)


def _sample_matched_learner_states(
    env,
    defaults,
    clean_b: dict[str, Any],
    bank: dict[str, Any],
    norm_stats: dict[str, Any],
    book: np.ndarray,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically harvest 10 matched learner states per category from existing D18 policies."""
    dev = torch.device("cpu")
    ep_clean_map = {e["traj_id"]: e for e in clean_b["episodes"]["train"]}
    ep_restarts = {tid: rec["restarts"] for tid, rec in bank.items()}

    # Use existing D18 ArmB (seed 20, 21) + ArmA (seed 20) checkpoints across balanced train restarts
    pols: list[tuple[str, D18ClosedLoopPolicy]] = []
    for sd, arm in ((20, "B"), (21, "B"), (20, "A")):
        ck = D18_CKPT_DIR / f"seed_{sd}" / f"{D18_ARM_LABELS[arm]}_round2_upd2400.pt"
        mdl, _, _ = load_d18_checkpoint(ck, device=dev, arm_override=arm)
        pols.append((f"D18_Arm{arm}_s{sd}", D18ClosedLoopPolicy(mdl, book, dev, max_pos=CTX)))

    sched = select_balanced_train_restarts(clean_b, ep_restarts, n_rollouts=25, round_offset=0)
    buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    max_pool = 30  # harvest up to 30 candidates per bucket, then select 10 donor/traj-diverse

    for pol_name, pol in pols:
        for item in sched:
            if all(len(buckets[c]) >= max_pool for c in CATEGORIES):
                break
            tid = item["traj_id"]
            tr = int(item["t_restart"])
            ep_c = ep_clean_map[tid]
            ov = restore_d18_ic(env, item["cap"], tid, defaults)
            dl = LocalSlipDualLoop()
            dl.restore(item["dl_snap"])

            pol.prefill(
                ep_c["observations"][:tr],
                ep_c["prev_actions"][:tr],
                ep_c["enh_obs"][:tr],
                ep_c["ref_obs"][:tr],
                ep_c["mem_obs"][:tr],
                ep_c["submode_ids"][:tr],
            )
            prev_act = np.asarray(ep_c["prev_actions"][tr], np.float32).copy()
            cur_ref = np.asarray(item["raw_ref"], np.float32).copy()
            z_ref = float(item["z_ref"])
            dx_entry = float(item["dx_entry"])
            step0 = int(item["step_from_entry"])
            tol = float(item["slip_axis_tol_mm"])
            goal = make_slip_goal(tol)
            fn_hist: deque[float] = deque(maxlen=5)
            took_cat_this_rollout: set[str] = set()

            max_k = MAX_SLIP_STEPS - step0
            for k in range(max_k):
                st = sample_state(env.sim)
                dom = check_local_slip_domain(
                    env.sim,
                    st,
                    goal,
                    dx_entry=dx_entry,
                    step_from_entry=step0 + k,
                    max_steps=MAX_SLIP_STEPS,
                    require_bilateral=True,
                )
                if not dom.valid_for_query:
                    break

                if k == 0:
                    _ = observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist)
                    obs_k = np.asarray(item["obs0"], np.float32)
                    rp_k = np.asarray(item["raw_phys0"], np.float32)
                else:
                    obs_k = np.asarray(
                        observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                        np.float32,
                    )
                    rp_k = extract_raw_phys(env.sim)
                enh_k = normalize_phys(rp_k, norm_stats)
                ref_k = normalize_ref(cur_ref, norm_stats)

                fn_tot = float(st["fn_tot"])
                fn_L = float(st["fn_L"])
                fn_R = float(st["fn_R"])
                min_fn = min(fn_L, fn_R)
                va = float(rp_k[12])
                dz = float(rp_k[15])
                stick = int(dl.ctl.slip.stick_count)
                fn_hist.append(fn_tot)
                fn_rng5 = float(max(fn_hist) - min(fn_hist)) if len(fn_hist) >= 3 else 0.0

                prop, a_exp = dl.propose_local_expert(env.sim, st, z_ref)

                # Classify candidate state cleanly (1 sample per category per rollout to maximize donor diversity)
                matched_cat = None
                if k >= 2:
                    if min_fn <= 1.2 or fn_tot <= 3.5:
                        matched_cat = "approaching_contact_loss"
                    elif fn_tot >= 12.0 and (abs(va) < 0.4 or stick >= 2):
                        matched_cat = "over_squeezed_stalled"
                    elif len(fn_hist) == 5 and max(fn_hist) >= 12.0 and fn_rng5 >= 4.0:
                        matched_cat = "high_force_oscillatory"
                    elif 4.0 <= fn_tot <= 9.5 and -3.0 <= va <= -0.3 and min_fn >= 1.2 and stick == 0 and abs(dz) >= 2.0 and fn_rng5 < 3.0:
                        matched_cat = "normal_slip"

                if matched_cat is not None and matched_cat not in took_cat_this_rollout and len(buckets[matched_cat]) < max_pool:
                    buckets[matched_cat].append(
                        {
                            "category": matched_cat,
                            "source_policy": pol_name,
                            "traj_id": tid,
                            "donor_id": item["donor_id"],
                            "condition": item["condition"],
                            "k_in_rollout": int(k),
                            "step_from_entry": int(step0 + k),
                            "z_ref": z_ref,
                            "dx_entry": dx_entry,
                            "tol_mm": tol,
                            "ov": ov,
                            "sim_snap": take_snapshot(env),
                            "dl_snap": dl.snapshot(),
                            "saved_fn_tot": fn_tot,
                            "saved_fn_L": fn_L,
                            "saved_fn_R": fn_R,
                            "saved_min_fn": min_fn,
                            "saved_va": va,
                            "saved_dz": dz,
                            "saved_stick": stick,
                            "saved_fn_rng5": fn_rng5,
                            "saved_a_exp6": float(a_exp[6]),
                            "saved_prev6": float(prev_act[6]),
                        }
                    )
                    took_cat_this_rollout.add(matched_cat)

                _, _, a_stu = pol.step(obs_k, prev_act, enh_k, ref_k, np.zeros(6, np.float32), SLIP_SUBMODE_ID)
                step_legal(env.sim, a_stu)
                env._prev = a_stu.copy()
                prev_act = a_stu.copy()
                dl.commit_executed(prop, a_stu)

    # Select 10 matched states per category prioritizing unique donors, then unique trajectories
    selected: dict[str, list[dict[str, Any]]] = {}
    for cat in CATEGORIES:
        cands = buckets[cat]
        if cat == "approaching_contact_loss":
            cands = sorted(cands, key=lambda r: (r["saved_min_fn"], r["saved_fn_tot"]))
        elif cat == "over_squeezed_stalled":
            cands = sorted(cands, key=lambda r: (-r["saved_fn_tot"], -r["saved_stick"]))
        elif cat == "high_force_oscillatory":
            cands = sorted(cands, key=lambda r: (-r["saved_fn_rng5"], -r["saved_fn_tot"]))
        # Greedy donor diversity pass
        chosen = []
        used_donors: set[str] = set()
        used_trajs: set[str] = set()
        for r in cands:
            if r["donor_id"] not in used_donors:
                chosen.append(r)
                used_donors.add(r["donor_id"])
                used_trajs.add(r["traj_id"])
                if len(chosen) == 10:
                    break
        if len(chosen) < 10:
            for r in cands:
                if r not in chosen and r["traj_id"] not in used_trajs:
                    chosen.append(r)
                    used_trajs.add(r["traj_id"])
                    if len(chosen) == 10:
                        break
        if len(chosen) < 10:
            for r in cands:
                if r not in chosen:
                    chosen.append(r)
                    if len(chosen) == 10:
                        break
        selected[cat] = chosen
        print(
            f"  [Sampled {cat:24s}] pool={len(cands):2d} selected={len(chosen):2d} donors={len({r['donor_id'] for r in chosen})}",
            flush=True,
        )
    return selected


def _run_local_takeover(
    env,
    defaults,
    rec: dict[str, Any],
    *,
    mode: str,
    codec: M111Codec,
) -> dict[str, Any]:
    """Execute Raw or M111 local Oracle takeover from exact physical+memory snapshot."""
    restore_d18_snapshot(env, rec["sim_snap"], rec["ov"], defaults)
    dl = LocalSlipDualLoop()
    dl.restore(rec["dl_snap"])

    st0 = sample_state(env.sim)
    prop0, a0 = dl.propose_local_expert(env.sim, st0, rec["z_ref"])
    assert abs(float(st0["fn_tot"]) - rec["saved_fn_tot"]) < 1e-5, f"fn mismatch: {st0['fn_tot']} vs {rec['saved_fn_tot']}"
    assert abs(float(a0[6]) - rec["saved_a_exp6"]) < 1e-5, f"a0 mismatch: {a0[6]} vs {rec['saved_a_exp6']}"

    goal = make_slip_goal(rec["tol_mm"])
    dx_entry = float(rec["dx_entry"])
    step0 = int(rec["step_from_entry"])
    rem_steps = MAX_SLIP_STEPS - step0

    fns, vas, dzs, bils = [], [], [], []
    sat_steps = 0
    max_rep_err = 0.0
    da_abs_list = []
    reason = "time_budget"
    goal_valid = False
    hit_k = None
    stable_k = None

    for k in range(rem_steps):
        st = sample_state(env.sim)
        dom = check_local_slip_domain(
            env.sim,
            st,
            goal,
            dx_entry=dx_entry,
            step_from_entry=step0 + k,
            max_steps=MAX_SLIP_STEPS,
            require_bilateral=True,
        )
        fns.append(float(st["fn_tot"]))
        vas.append(float(st["v_x"]) * 1000.0)
        dzs.append(float(st["e_signed_mm"][2]))
        bils.append(bool(st["bilateral"]))

        if dom.goal_hit and dom.bilateral:
            goal_valid = True
            hit_k = k
            reason = "goal_reached"
            break
        if not dom.valid_for_query:
            reason = str(dom.stop_reason)
            break

        prop, a_raw = dl.propose_local_expert(env.sim, st, rec["z_ref"])
        ed = codec.encode_decode(a_raw)
        rep_diff = abs(float(ed["recon"][6]) - float(a_raw[6]))
        max_rep_err = max(max_rep_err, rep_diff)
        if abs(float(ed["residual"][6])) >= 0.449:
            sat_steps += 1

        a_prev_clip = float(np.clip(dl.ctl.force.a, -0.80, 1.0))
        a_cmd = a_raw if mode == "raw" else np.asarray(ed["recon"], dtype=np.float32)
        da_abs_list.append(abs(float(a_cmd[6]) - a_prev_clip))

        step_legal(env.sim, a_cmd)
        dl.commit_executed(prop, a_cmd)

        st_post = sample_state(env.sim)
        if stable_k is None and 3.5 <= float(st_post["fn_tot"]) <= 12.0 and abs(float(st_post["fn_tot"]) - float(dl.ctl.slip.fn_target)) <= 2.0:
            stable_k = k + 1

    fns_arr = np.asarray(fns, float)
    fn_tail = fns_arr[-min(20, len(fns_arr)):]
    force_stabilized = bool(
        len(fns_arr) > 0
        and 3.5 <= float(np.mean(fn_tail)) <= 12.0
        and float(np.max(fn_tail) - np.min(fn_tail)) <= 3.0
        and all(bils)
    )
    useful_demo = bool(
        goal_valid
        and (
            (max(da_abs_list) >= 0.02 if da_abs_list else False)
            or abs(float(fns_arr[-1]) - float(fns_arr[0])) >= 1.0
            or rec["category"] == "normal_slip"
        )
    )

    return {
        "mode": mode,
        "goal_valid": bool(goal_valid),
        "contact_survival": bool(all(bils)),
        "immediate_loss_le5": bool((not all(bils)) and (bils.index(False) <= 5 if False in bils else False)),
        "stop_reason": reason,
        "hit_k": hit_k,
        "time_to_recovery_s": float(hit_k * 0.02) if hit_k is not None else None,
        "time_to_force_stable_s": float(stable_k * 0.02) if stable_k is not None else None,
        "n_steps_executed": int(len(da_abs_list)),
        "fn_start": float(fns_arr[0]) if len(fns_arr) else None,
        "fn_end": float(fns_arr[-1]) if len(fns_arr) else None,
        "fn_peak": float(np.max(fns_arr)) if len(fns_arr) else None,
        "fn_tail_mean": float(np.mean(fn_tail)) if len(fn_tail) else None,
        "fn_tail_std": float(np.std(fn_tail)) if len(fn_tail) else None,
        "force_stabilized": force_stabilized,
        "m111_sat_steps": int(sat_steps),
        "m111_max_rep_err": float(max_rep_err),
        "useful_recovery_demo": useful_demo,
    }


def _agg_takeover(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    times = [r["time_to_recovery_s"] for r in rows if r["time_to_recovery_s"] is not None]
    ftimes = [r["time_to_force_stable_s"] for r in rows if r["time_to_force_stable_s"] is not None]
    reasons: dict[str, int] = {}
    for r in rows:
        reasons[r["stop_reason"]] = reasons.get(r["stop_reason"], 0) + 1
    return {
        "n": len(rows),
        "valid_goal_completion_rate": float(np.mean([r["goal_valid"] for r in rows])),
        "contact_survival_rate": float(np.mean([r["contact_survival"] for r in rows])),
        "immediate_loss_le5_rate": float(np.mean([r["immediate_loss_le5"] for r in rows])),
        "force_stabilized_rate": float(np.mean([r["force_stabilized"] for r in rows])),
        "useful_recovery_demo_rate": float(np.mean([r["useful_recovery_demo"] for r in rows])),
        "time_to_recovery_median_s": float(np.median(times)) if times else None,
        "time_to_recovery_mean_s": float(np.mean(times)) if times else None,
        "time_to_force_stable_median_s": float(np.median(ftimes)) if ftimes else None,
        "fn_start_mean": float(np.mean([r["fn_start"] for r in rows])),
        "fn_end_mean": float(np.mean([r["fn_end"] for r in rows])),
        "fn_tail_std_mean": float(np.mean([r["fn_tail_std"] for r in rows])),
        "m111_any_sat_rate": float(np.mean([r["m111_sat_steps"] > 0 for r in rows])),
        "stop_reasons": reasons,
    }


def run_part_b() -> dict[str, Any]:
    t0 = time.time()
    print("=== PART B: Local Expert Recoverability Audit ===", flush=True)
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    bank = pickle.loads(BANK_PATH.read_bytes())
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    codec = M111Codec.load(rho=RHO)
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    selected = _sample_matched_learner_states(env, defaults, clean_b, bank, norm_stats, book)

    raw_rows_all, m111_rows_all = [], []
    by_category: dict[str, Any] = {}
    paired_states: list[dict[str, Any]] = []

    for cat in CATEGORIES:
        c_raw, c_m111 = [], []
        for idx, rec in enumerate(selected[cat]):
            r_raw = _run_local_takeover(env, defaults, rec, mode="raw", codec=codec)
            r_m111 = _run_local_takeover(env, defaults, rec, mode="m111", codec=codec)
            c_raw.append(r_raw)
            c_m111.append(r_m111)
            raw_rows_all.append(r_raw)
            m111_rows_all.append(r_m111)
            paired_states.append(
                {
                    "category": cat,
                    "idx": idx,
                    "traj_id": rec["traj_id"],
                    "donor_id": rec["donor_id"],
                    "step_from_entry": rec["step_from_entry"],
                    "saved_fn_tot": rec["saved_fn_tot"],
                    "saved_min_fn": rec["saved_min_fn"],
                    "saved_va": rec["saved_va"],
                    "saved_dz": rec["saved_dz"],
                    "saved_stick": rec["saved_stick"],
                    "saved_fn_rng5": rec["saved_fn_rng5"],
                    "raw": r_raw,
                    "m111": r_m111,
                }
            )
        by_category[cat] = {
            "n_states": len(selected[cat]),
            "n_donors": len({r["donor_id"] for r in selected[cat]}),
            "valid_expert_queries": len(selected[cat]),
            "physically_recoverable_raw": sum(1 for r in c_raw if r["goal_valid"]),
            "physically_recoverable_m111": sum(1 for r in c_m111 if r["goal_valid"]),
            "useful_recovery_demos_raw": sum(1 for r in c_raw if r["useful_recovery_demo"]),
            "useful_recovery_demos_m111": sum(1 for r in c_m111 if r["useful_recovery_demo"]),
            "raw_oracle": _agg_takeover(c_raw),
            "m111_oracle": _agg_takeover(c_m111),
        }
        print(
            f"  [{cat:24s}] n={len(selected[cat]):2d} | Raw: goal={by_category[cat]['raw_oracle']['valid_goal_completion_rate']:.2f} "
            f"surv={by_category[cat]['raw_oracle']['contact_survival_rate']:.2f} f_stab={by_category[cat]['raw_oracle']['force_stabilized_rate']:.2f} "
            f"reasons={by_category[cat]['raw_oracle']['stop_reasons']} | "
            f"M111: goal={by_category[cat]['m111_oracle']['valid_goal_completion_rate']:.2f} "
            f"surv={by_category[cat]['m111_oracle']['contact_survival_rate']:.2f} "
            f"sat_any={by_category[cat]['m111_oracle']['m111_any_sat_rate']:.2f}",
            flush=True,
        )

    out = {
        "elapsed_sec": float(time.time() - t0),
        "n_total_sampled_states": len(paired_states),
        "distinction_summary": {
            "valid_expert_queries": len(paired_states),
            "physically_recoverable_raw": sum(1 for r in raw_rows_all if r["goal_valid"]),
            "physically_recoverable_m111": sum(1 for r in m111_rows_all if r["goal_valid"]),
            "useful_recovery_demos_raw": sum(1 for r in raw_rows_all if r["useful_recovery_demo"]),
            "useful_recovery_demos_m111": sum(1 for r in m111_rows_all if r["useful_recovery_demo"]),
            "raw_recoverable_m111_failed": sum(
                1 for p in paired_states if p["raw"]["goal_valid"] and not p["m111"]["goal_valid"]
            ),
            "both_unrecoverable": sum(
                1 for p in paired_states if (not p["raw"]["goal_valid"]) and (not p["m111"]["goal_valid"])
            ),
        },
        "overall_raw_oracle": _agg_takeover(raw_rows_all),
        "overall_m111_oracle": _agg_takeover(m111_rows_all),
        "by_category": by_category,
        "states": paired_states,
    }
    return out


if __name__ == "__main__":
    res = run_part_b()
    res_p = D19_OUT / "d19_results.json"
    blob = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else {}
    blob["part_b"] = res
    res_p.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    print("PART B SAVED ->", res_p)
