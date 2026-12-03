"""Part D — Training-only snapshot bank, balanced restarts, D1 Pilot, and D2 Local DAgger collector."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d17_goal_conditioned_feedback.features import (
    extract_raw_phys,
    normalize_phys,
    normalize_ref,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import DATASET_DIR as D17_DATASET_DIR
from experiments.precision.d18_slip_dagger.build_train_bank import BANK_PATH
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    check_local_slip_domain,
    make_slip_goal,
    normalize_legal_mem,
    restore_d18_ic,
)
from experiments.precision.d18_slip_dagger.models_d18 import D18ClosedLoopPolicy, load_d18_checkpoint
from experiments.precision.d18_slip_dagger.paths import (
    CTX,
    D18_DATASET_DIR,
    D18_OUT,
    MAX_SLIP_STEPS,
    RHO,
    SLIP_SUBMODE_ID,
)
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
from models.m111_checkpoint import load_m111_book

RESTART_CONDITIONS = (
    "slip_dualloop_entry",
    "large_dz_error",
    "mid_slip",
    "near_slip_goal",
    "contact_sensitive",
)


def _select_episode_restarts(ep_replay: dict[str, Any], donor_id: str) -> dict[str, dict[str, Any]]:
    """Select the 5 balanced training restart steps inside slip_dualloop for one train episode."""
    t0 = int(ep_replay["t_entry"])
    t1 = int(ep_replay["t_end"])
    rp = ep_replay["raw_phys"]
    snaps = ep_replay["snapshots"]
    tid = ep_replay["traj_id"]
    span = t1 - t0

    # 1. entry
    t_entry = t0
    # 2. large vertical correction error (early-to-mid max |dz| with remaining room)
    cand_lg = range(min(t0 + 2, t1), max(t0 + 3, t1 - 10))
    t_large = max(cand_lg, key=lambda t: abs(float(rp[t, 15])))
    # 3. mid-slip
    t_mid = t0 + int(round(0.45 * span))
    # 4. near slip-goal completion (dz closest to 9.0mm, leaving >=10 steps before t1)
    cand_near = [t for t in range(t0, max(t0 + 1, t1 - 6)) if 8.3 <= abs(float(rp[t, 15])) <= 10.5]
    if cand_near:
        t_near = min(cand_near, key=lambda t: abs(abs(float(rp[t, 15])) - 9.0))
    else:
        t_near = max(t0, t1 - 20)
    # 5. contact-sensitive (lowest min(fn_L, fn_R) avoiding final 6 steps)
    cand_cs = range(min(t0 + 2, t1), max(t0 + 3, t1 - 6))
    t_cs = min(cand_cs, key=lambda t: min(float(rp[t, 2]), float(rp[t, 3])))

    chosen = {
        "slip_dualloop_entry": t_entry,
        "large_dz_error": int(t_large),
        "mid_slip": int(t_mid),
        "near_slip_goal": int(t_near),
        "contact_sensitive": int(t_cs),
    }
    out = {}
    for cond, t_sel in chosen.items():
        assert t_sel in snaps, f"{tid} {cond} t={t_sel} missing snap"
        out[cond] = {
            "traj_id": tid,
            "donor_id": donor_id,
            "condition": cond,
            "t_restart": int(t_sel),
            "dz_mm": float(rp[t_sel, 15]),
            "fn_tot": float(rp[t_sel, 2] + rp[t_sel, 3]),
            "step_from_entry": int(t_sel - t0),
        }
    return out


def load_train_slip_restart_bank(
    clean_bundle: dict[str, Any],
) -> tuple[dict[str, dict[str, dict[str, Any]]], Any, Any]:
    """Load cached exact 37x5=185 training-only slip_dualloop restart bank."""
    t0 = time.time()
    bank = pickle.loads(BANK_PATH.read_bytes()) if "pickle" in globals() else __import__("pickle").loads(BANK_PATH.read_bytes())
    assert len(bank) == 37, f"expected 37 train eps in bank, got {len(bank)}"
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    ep_restarts = {tid: rec["restarts"] for tid, rec in bank.items()}
    print(f"[Train Bank] loaded 37 eps x 5 restarts = 185 cached snapshots in {time.time() - t0:.2f}s", flush=True)
    return ep_restarts, env, defaults


def select_balanced_train_restarts(
    clean_bundle: dict[str, Any],
    ep_restarts: dict[str, dict[str, dict[str, Any]]],
    *,
    n_rollouts: int,
    round_offset: int = 0,
) -> list[dict[str, Any]]:
    """Select balanced restarts across training donors and all 5 restart conditions."""
    by_donor: dict[str, list[str]] = {}
    for ep in clean_bundle["episodes"]["train"]:
        by_donor.setdefault(ep["donor_id"], []).append(ep["traj_id"])
    donors = sorted(by_donor.keys())  # 23 training donors

    schedule: list[dict[str, Any]] = []
    for i in range(n_rollouts):
        d = donors[(i + round_offset * 7) % len(donors)]
        tids = sorted(by_donor[d])
        tid = tids[(i // len(donors) + round_offset) % len(tids)]
        cond = RESTART_CONDITIONS[(i + round_offset * 2) % len(RESTART_CONDITIONS)]
        schedule.append(dict(ep_restarts[tid][cond]))
    return schedule


def collect_dagger_rollout(
    *,
    env,
    defaults,
    pol: D18ClosedLoopPolicy,
    ep_clean: dict[str, Any],
    restart_item: dict[str, Any],
    norm_stats: dict[str, Any],
    mem_stats: dict[str, Any],
    codec: M111Codec,
    round_id: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one state-consistent local DAgger rollout inside slip_dualloop."""
    tid = restart_item["traj_id"]
    tr = int(restart_item["t_restart"])

    restore_d18_ic(env, restart_item["cap"], tid, defaults)
    local_dl = LocalSlipDualLoop()
    local_dl.restore(restart_item["dl_snap"])

    # Prefill causal CTX=160 sliding window with true expert prefix before t_restart
    pol.prefill(
        ep_clean["observations"][:tr],
        ep_clean["prev_actions"][:tr],
        ep_clean["enh_obs"][:tr],
        ep_clean["ref_obs"][:tr],
        ep_clean["mem_obs"][:tr],
        ep_clean["submode_ids"][:tr],
    )
    prev_act = np.asarray(ep_clean["prev_actions"][tr], dtype=np.float32).copy()
    cur_raw_ref = np.asarray(restart_item["raw_ref"], dtype=np.float32).copy()
    z_ref = float(restart_item["z_ref"])
    dx_entry = float(restart_item["dx_entry"])
    step0 = int(restart_item["step_from_entry"])
    goal = make_slip_goal(float(restart_item["slip_axis_tol_mm"]))

    obs_l, prev_l, enh_l, ref_l, mem_l, pre_raw_l = [], [], [], [], [], []
    tok_l, res_l, exp_raw_l, stu_l, sub_l = [], [], [], [], []
    rep_errs, grip_errs = [], []
    dz_vals, fn_vals, va_vals = [], [], []
    n_valid = 0
    n_rejected = 0
    stop_reason = "unknown"
    mem_consistency_err = 0.0

    max_k = MAX_SLIP_STEPS - step0
    for k in range(max_k + 1):
        st = sample_state(env.sim)
        status = check_local_slip_domain(
            env.sim,
            st,
            goal,
            dx_entry=dx_entry,
            step_from_entry=step0 + k,
            max_steps=MAX_SLIP_STEPS,
            require_bilateral=(k > 0),
        )
        if not status.valid_for_query:
            n_rejected += 1
            stop_reason = str(status.stop_reason)
            break

        if k == 0:
            # Advance env._hist.prev_e cleanly via observe_airborne, while feeding exact pre-mj_forward obs0
            _ = observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist)
            obs_k = np.asarray(restart_item["obs0"], dtype=np.float32)
        else:
            obs_k = np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                dtype=np.float32,
            )
        rp_k = (
            np.asarray(restart_item["raw_phys0"], dtype=np.float32)
            if k == 0
            else extract_raw_phys(env.sim)
        )
        enh_k = normalize_phys(rp_k, norm_stats)
        ref_k = normalize_ref(cur_raw_ref, norm_stats)

        pre_raw_k = local_dl.pre_memory()
        if k > 0:
            mem_consistency_err = max(
                mem_consistency_err,
                abs(float(pre_raw_k[2]) - float(np.clip(prev_act[6], -0.80, 1.0))),
            )
        mem_k = normalize_legal_mem(pre_raw_k, True, mem_stats)

        # Propose state-consistent local expert action WITHOUT mutating committed memory
        prop, a_exp_raw = local_dl.propose_local_expert(env.sim, st, z_ref)
        assert np.allclose(local_dl.pre_memory(), pre_raw_k, atol=1e-7), "propose mutated committed mem!"
        ed = codec.encode_decode(a_exp_raw)
        rep_errs.append(float(ed["l2"]))

        # Query student policy (never sees expert action or post-action memory)
        _, _, a_stu = pol.step(obs_k, prev_act, enh_k, ref_k, mem_k, SLIP_SUBMODE_ID)
        grip_errs.append(abs(float(a_stu[6]) - float(a_exp_raw[6])))

        obs_l.append(obs_k)
        prev_l.append(prev_act.copy())
        enh_l.append(enh_k)
        ref_l.append(ref_k)
        mem_l.append(mem_k)
        pre_raw_l.append(pre_raw_k)
        tok_l.append(int(ed["token"]))
        res_l.append(np.asarray(ed["residual"], dtype=np.float32))
        exp_raw_l.append(a_exp_raw.copy())
        stu_l.append(a_stu.copy())
        sub_l.append(SLIP_SUBMODE_ID)
        dz_vals.append(float(rp_k[15]))
        fn_vals.append(float(rp_k[2] + rp_k[3]))
        va_vals.append(float(rp_k[12]))
        n_valid += 1

        # Execute ONLY student action & commit physical + controller transition
        step_legal(env.sim, a_stu)
        env._prev = a_stu.copy()
        prev_act = a_stu.copy()
        local_dl.commit_executed(prop, a_stu)

    # Verify causal prev_actions == executed student actions
    if len(prev_l) >= 2:
        assert np.allclose(np.stack(prev_l[1:]), np.stack(stu_l[:-1]), atol=1e-6)

    rollout_data = {
        "traj_id": tid,
        "donor_id": restart_item["donor_id"],
        "condition": restart_item["condition"],
        "t_restart": tr,
        "round_id": int(round_id),
        "observations": np.stack(obs_l).astype(np.float32) if obs_l else np.zeros((0, 39), np.float32),
        "prev_actions": np.stack(prev_l).astype(np.float32) if prev_l else np.zeros((0, 7), np.float32),
        "enh_obs": np.stack(enh_l).astype(np.float32) if enh_l else np.zeros((0, 31), np.float32),
        "ref_obs": np.stack(ref_l).astype(np.float32) if ref_l else np.zeros((0, 19), np.float32),
        "mem_obs": np.stack(mem_l).astype(np.float32) if mem_l else np.zeros((0, 6), np.float32),
        "tokens": np.asarray(tok_l, dtype=np.int64),
        "residuals": np.stack(res_l).astype(np.float32) if res_l else np.zeros((0, 7), np.float32),
        "submode_ids": np.asarray(sub_l, dtype=np.int64),
    }
    stats = {
        "traj_id": tid,
        "donor_id": restart_item["donor_id"],
        "condition": restart_item["condition"],
        "t_restart": tr,
        "n_valid_labels": n_valid,
        "n_rejected": n_rejected,
        "stop_reason": stop_reason,
        "mean_m111_rep_l2": float(np.mean(rep_errs)) if rep_errs else None,
        "mean_student_grip_err": float(np.mean(grip_errs)) if grip_errs else None,
        "mem_consistency_err": float(mem_consistency_err),
        "dz_range": [float(min(dz_vals)), float(max(dz_vals))] if dz_vals else None,
        "fn_range": [float(min(fn_vals)), float(max(fn_vals))] if fn_vals else None,
        "va_range": [float(min(va_vals)), float(max(va_vals))] if va_vals else None,
    }
    return rollout_data, stats


def run_d1_collection_pilot(
    *,
    stage0_ckpts: dict[str, Path],
    clean_bundle: dict[str, Any],
    ep_restarts: dict[str, dict[str, dict[str, Any]]],
    env,
    defaults,
) -> dict[str, Any]:
    """D1 Pilot: Verify expert-query quality and state consistency on 10 training rollouts."""
    print("\n=== PART D1: Local DAgger Collection Pilot (Train Donors Only) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mem_stats = json.loads((D18_DATASET_DIR / "mem_norm_stats.json").read_text(encoding="utf-8"))
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    codec = M111Codec.load(rho=RHO)
    ep_clean_map = {e["traj_id"]: e for e in clean_bundle["episodes"]["train"]}

    schedule = select_balanced_train_restarts(clean_bundle, ep_restarts, n_rollouts=10, round_offset=0)
    pilot_stats: dict[str, Any] = {}
    for arm_name, ckpt_path in stage0_ckpts.items():
        mdl, _, _ = load_d18_checkpoint(ckpt_path, device=device)
        pol = D18ClosedLoopPolicy(mdl, book, device, max_pos=CTX)
        rows = []
        tot_valid, tot_rej = 0, 0
        reasons: dict[str, int] = {}
        all_dz, all_fn, all_va, all_rep, all_gerr = [], [], [], [], []
        lrn_enh_list = []
        max_mem_err = 0.0
        for item in schedule:
            tid = item["traj_id"]
            rdata, st = collect_dagger_rollout(
                env=env,
                defaults=defaults,
                pol=pol,
                ep_clean=ep_clean_map[tid],
                restart_item=item,
                norm_stats=norm_stats,
                mem_stats=mem_stats,
                codec=codec,
                round_id=0,
            )
            rows.append(st)
            if len(rdata["enh_obs"]) > 0:
                lrn_enh_list.append(rdata["enh_obs"])
            tot_valid += st["n_valid_labels"]
            tot_rej += st["n_rejected"]
            reasons[st["stop_reason"]] = reasons.get(st["stop_reason"], 0) + 1
            max_mem_err = max(max_mem_err, st["mem_consistency_err"])
            if st["mean_m111_rep_l2"] is not None:
                all_rep.append(st["mean_m111_rep_l2"])
                all_gerr.append(st["mean_student_grip_err"])
                all_dz.extend(st["dz_range"])
                all_fn.extend(st["fn_range"])
                all_va.extend(st["va_range"])

        valid_frac = float(tot_valid / max(1, tot_valid + tot_rej))
        exp_pts = np.concatenate(
            [
                np.column_stack(
                    [
                        ep["raw_phys"][ep["submode_ids"] == SLIP_SUBMODE_ID, 15],
                        ep["raw_phys"][ep["submode_ids"] == SLIP_SUBMODE_ID, 2]
                        + ep["raw_phys"][ep["submode_ids"] == SLIP_SUBMODE_ID, 3],
                        ep["raw_phys"][ep["submode_ids"] == SLIP_SUBMODE_ID, 12],
                    ]
                )
                for ep in clean_bundle["episodes"]["train"]
            ],
            axis=0,
        )
        exp_enh = np.concatenate(
            [ep["enh_obs"][ep["submode_ids"] == SLIP_SUBMODE_ID] for ep in clean_bundle["episodes"]["train"]],
            axis=0,
        )
        lrn_enh = np.concatenate(lrn_enh_list, axis=0) if lrn_enh_list else np.zeros((0, 31), np.float32)
        if len(lrn_enh) > 0:
            # Nearest-neighbor L2 distance in normalized 31D physical observation space
            dists = np.sqrt(
                np.min(
                    ((lrn_enh[:, None, :] - exp_enh[None, ::4, :]) ** 2).sum(axis=-1),
                    axis=1,
                )
            )
            cov_nn_mean = float(np.mean(dists))
            cov_novel_frac = float(np.mean(dists > 1.0))
        else:
            cov_nn_mean, cov_novel_frac = 0.0, 0.0
        pilot_stats[arm_name] = {
            "n_rollouts": len(schedule),
            "n_valid_labels": tot_valid,
            "n_rejected_queries": tot_rej,
            "valid_query_fraction": valid_frac,
            "stop_reasons": reasons,
            "max_mem_consistency_err": max_mem_err,
            "causal_alignment_verified": True,
            "mean_m111_rep_l2": float(np.mean(all_rep)) if all_rep else None,
            "mean_student_grip_err": float(np.mean(all_gerr)) if all_gerr else None,
            "learner_enh_nn_dist_mean": cov_nn_mean,
            "learner_novel_state_frac_gt1sigma": cov_novel_frac,
            "learner_dz_range": [float(min(all_dz)), float(max(all_dz))] if all_dz else None,
            "learner_fn_range": [float(min(all_fn)), float(max(all_fn))] if all_fn else None,
            "learner_va_range": [float(min(all_va)), float(max(all_va))] if all_va else None,
            "expert_dz_range": [float(np.min(exp_pts[:, 0])), float(np.max(exp_pts[:, 0]))],
            "expert_fn_range": [float(np.min(exp_pts[:, 1])), float(np.max(exp_pts[:, 1]))],
            "expert_va_range": [float(np.min(exp_pts[:, 2])), float(np.max(exp_pts[:, 2]))],
        }
        print(
            f"  [D1 Pilot {arm_name}] rollouts={len(schedule)} valid_labels={tot_valid} "
            f"valid_frac={valid_frac:.4f} rep_L2={pilot_stats[arm_name]['mean_m111_rep_l2']:.4f} "
            f"grip_err={pilot_stats[arm_name]['mean_student_grip_err']:.4f} "
            f"mem_err={max_mem_err:.2e} reasons={reasons}",
            flush=True,
        )
        assert valid_frac > 0.70 and tot_valid >= 100 and max_mem_err < 1e-6

    return {"pass": True, "by_arm": pilot_stats}
