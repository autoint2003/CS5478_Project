"""Part E & F — fp32 Closed-Loop Evaluation on Corrected Validation Panel & Factorial Contrasts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.residuals import evaluate_slip_goal, measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import (
    _measure_step,
    select_restart_panel,
)
from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
from experiments.precision.d17_goal_conditioned_feedback.features import (
    extract_raw_phys,
    normalize_phys,
    normalize_ref,
)
from experiments.precision.d17_goal_conditioned_feedback.part_e_closed_loop import (
    D17ClosedLoopPolicy,
    _load_val_episode_data,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import D17_OUT
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    check_local_slip_domain,
    make_slip_goal,
    normalize_legal_mem,
    restore_d18_ic,
)
from experiments.precision.d18_slip_dagger.models_d18 import (
    D18_ARM_LABELS,
    D18ClosedLoopPolicy,
    load_d18_checkpoint,
)
from experiments.precision.d18_slip_dagger.paths import (
    CTX,
    D17_DATASET_DIR,
    D18_CKPT_DIR,
    D18_DATASET_DIR,
    D18_OUT,
    MAX_SLIP_STEPS,
    SEEDS,
    SLIP_SUBMODE_ID,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
from models.m111_checkpoint import load_m111_book


def _summarize_trace(
    states: list[dict[str, Any]],
    actions: list[np.ndarray],
    exp_raw_actions: list[np.ndarray | None],
    valid_queries: list[bool],
    z_ref: float,
    tol: float,
) -> dict[str, Any]:
    dz = np.array([s["dz_mm"] for s in states], float)
    bil = np.array([s["bilateral"] for s in states], bool)
    fn = np.array([s["fn_tot"] for s in states], float)
    va = np.array([s["v_along_mm_s"] for s in states], float)
    oz = np.array([s["obj_z"] for s in states], float)
    grip = np.array([float(a[6]) for a in actions], float) if actions else np.zeros(0)

    hit_k = None
    raw_hit_k = None
    loss_k = None
    for k in range(len(states)):
        if raw_hit_k is None and abs(dz[k]) <= tol:
            raw_hit_k = k
        if hit_k is None and abs(dz[k]) <= tol and bool(np.all(bil[: k + 1])):
            hit_k = k
        if loss_k is None and not bil[k]:
            loss_k = k

    w_end = hit_k if hit_k is not None else (len(states) - 1)
    w_end = max(1, min(w_end, len(grip))) if len(grip) > 0 else 0

    act_l2s, grip_biases = [], []
    for k in range(min(w_end, len(exp_raw_actions))):
        ex = exp_raw_actions[k]
        if ex is not None:
            act_l2s.append(float(np.linalg.norm(actions[k] - ex)))
            grip_biases.append(float(actions[k][6] - ex[6]))

    h160 = min(160, len(states) - 1)
    return {
        "goal_valid": hit_k is not None,
        "goal_raw": raw_hit_k is not None,
        "hit_k": hit_k,
        "hit_time_s": (hit_k * 0.02) if hit_k is not None else None,
        "strict_bilateral_long": bool(np.all(bil)),
        "irreversible_loss": loss_k is not None,
        "loss_k": loss_k,
        "bilateral_H160": bool(np.all(bil[: h160 + 1])) and (h160 == 160 or (hit_k is not None and hit_k <= 160)),
        "dz_progress_H160_mm": float(dz[0] - dz[h160]),
        "v_along_mean_mm_s": float(np.mean(va[: w_end + 1])),
        "v_along_target_rms_err_mm_s": float(np.sqrt(np.mean((va[: w_end + 1] + 1.0) ** 2))),
        "fn_mean": float(np.mean(fn[: w_end + 1])),
        "fn_var": float(np.var(fn[: w_end + 1])),
        "height_hold_err_mm": float(np.mean(np.abs(oz[: w_end + 1] - z_ref)) * 1000.0),
        "dz_progress_mm": float(dz[0] - dz[w_end]),
        "hold_like_frac": float(
            np.mean(
                np.logical_or(
                    grip[:w_end] > 0.20,
                    np.logical_and(np.abs(va[:w_end]) < 0.4, fn[:w_end] > 12.0),
                )
            )
        )
        if w_end > 0
        else 0.0,
        "valid_query_coverage": float(np.mean(valid_queries[:w_end])) if w_end > 0 else 0.0,
        "decoded_action_l2_err": float(np.mean(act_l2s)) if act_l2s else None,
        "grip_action_bias": float(np.mean(grip_biases)) if grip_biases else None,
    }


def _agg_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {"n": 0}
    times = [r["hit_time_s"] for r in runs if r["hit_time_s"] is not None]
    l2s = [r["decoded_action_l2_err"] for r in runs if r["decoded_action_l2_err"] is not None]
    gbs = [r["grip_action_bias"] for r in runs if r["grip_action_bias"] is not None]
    return {
        "n": len(runs),
        "goal_completion_bilateral_rate": float(np.mean([r["goal_valid"] for r in runs])),
        "goal_trigger_raw_rate": float(np.mean([r["goal_raw"] for r in runs])),
        "strict_bilateral_survival_long": float(np.mean([r["strict_bilateral_long"] for r in runs])),
        "irreversible_contact_loss_rate": float(np.mean([r["irreversible_loss"] for r in runs])),
        "bilateral_survival_H160": float(np.mean([r["bilateral_H160"] for r in runs])),
        "dz_progress_H160_mm": float(np.mean([r["dz_progress_H160_mm"] for r in runs])),
        "time_to_goal_median_s": float(np.median(times)) if times else None,
        "time_to_goal_mean_s": float(np.mean(times)) if times else None,
        "v_along_mean_mm_s": float(np.mean([r["v_along_mean_mm_s"] for r in runs])),
        "v_along_target_rms_err_mm_s": float(np.mean([r["v_along_target_rms_err_mm_s"] for r in runs])),
        "fn_mean": float(np.mean([r["fn_mean"] for r in runs])),
        "fn_var": float(np.mean([r["fn_var"] for r in runs])),
        "height_hold_err_mm": float(np.mean([r["height_hold_err_mm"] for r in runs])),
        "dz_progress_mean_mm": float(np.mean([r["dz_progress_mm"] for r in runs])),
        "hold_like_frac": float(np.mean([r["hold_like_frac"] for r in runs])),
        "valid_query_coverage": float(np.mean([r["valid_query_coverage"] for r in runs])),
        "decoded_action_l2_err": float(np.mean(l2s)) if l2s else None,
        "grip_action_bias": float(np.mean(gbs)) if gbs else None,
    }


def _macro_by_donor(runs: list[dict[str, Any]]) -> dict[str, Any]:
    donors = sorted({r["donor_id"] for r in runs})
    per_d = {d: _agg_runs([r for r in runs if r["donor_id"] == d]) for d in donors}
    keys = (
        "goal_completion_bilateral_rate",
        "goal_trigger_raw_rate",
        "strict_bilateral_survival_long",
        "irreversible_contact_loss_rate",
        "bilateral_survival_H160",
    )
    return {
        "n_donors": len(donors),
        "donor_macro": {k: float(np.mean([per_d[d][k] for d in donors])) for k in keys},
        "per_donor": per_d,
    }


def _eval_one_rollout(
    *,
    env,
    defaults,
    item: dict[str, Any],
    z: dict[str, Any],
    cap: dict[int, Any],
    step_fn,
    norm_stats: dict[str, Any],
    mem_stats: dict[str, Any],
    use_online_mem: bool,
) -> dict[str, Any]:
    tid = item["traj_id"]
    tr = int(item["t_restart"])
    restore_d18_ic(env, cap, tid, defaults)
    s0 = sample_state(env.sim)

    # Online memory state updater (used by Arms C/D ONLY; never reads expert action)
    online_dl = LocalSlipDualLoop()
    online_dl.reset_entry(s0["fn_tot"])

    # Shadow expert observer for Part E secondary learner-state error metrics (never fed to student!)
    shadow_dl = LocalSlipDualLoop()
    shadow_dl.reset_entry(s0["fn_tot"])

    cur_ref = np.asarray(z["raw_ref"][tr], np.float32).copy()
    z_ref = float(cur_ref[1])
    tol = float(item["slip_axis_tol_mm"])
    dx_entry = float(z["raw_phys"][tr, 13])
    goal = make_slip_goal(tol)
    prev = np.asarray(z["prev_actions"][tr], np.float32)

    states = [_measure_step(env.sim)]
    actions: list[np.ndarray] = []
    exp_raw_actions: list[np.ndarray | None] = []
    valid_queries: list[bool] = []
    domain_alive = True

    for k in range(MAX_SLIP_STEPS):
        err = measure_errors(env.sim)
        hit, _ = evaluate_slip_goal(err, goal)
        if hit and states[-1]["bilateral"]:
            break

        obs_k = (
            np.asarray(z["observations"][tr], np.float32)
            if k == 0
            else np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                np.float32,
            )
        )
        rp_k = np.asarray(z["raw_phys"][tr], np.float32) if k == 0 else extract_raw_phys(env.sim)
        enh_k = normalize_phys(rp_k, norm_stats)
        ref_k = normalize_ref(cur_ref, norm_stats)
        mem_k = (
            normalize_legal_mem(online_dl.pre_memory(), True, mem_stats)
            if use_online_mem
            else np.zeros(6, np.float32)
        )

        st_sim = sample_state(env.sim)
        if domain_alive:
            dom = check_local_slip_domain(
                env.sim, st_sim, goal, dx_entry=dx_entry, step_from_entry=k, max_steps=MAX_SLIP_STEPS
            )
            domain_alive = dom.valid_for_query
        valid_queries.append(bool(domain_alive))
        if domain_alive:
            s_prop, a_exp = shadow_dl.propose_local_expert(env.sim, st_sim, z_ref)
            exp_raw_actions.append(a_exp)
        else:
            s_prop = None
            exp_raw_actions.append(None)

        act_k = np.asarray(step_fn(k, obs_k, prev, enh_k, ref_k, mem_k), np.float32)
        step_legal(env.sim, act_k)
        env._prev = act_k.copy()
        prev = act_k.copy()
        actions.append(act_k)

        if use_online_mem:
            online_dl.update_online_memory_from_executed(st_sim, act_k)
        if s_prop is not None:
            shadow_dl.commit_executed(s_prop, act_k)

        st_m = _measure_step(env.sim)
        states.append(st_m)
        if st_m["support_drop"]:
            break

    res = _summarize_trace(states, actions, exp_raw_actions, valid_queries, z_ref, tol)
    res.update({"traj_id": tid, "donor_id": item["donor_id"], "restart_id": item["restart_id"]})
    return res


def run_worker_ref() -> None:
    t0 = time.time()
    out_dir = D18_OUT / "part_e_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mem_stats = json.loads((D18_DATASET_DIR / "mem_norm_stats.json").read_text(encoding="utf-8"))
    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    val_cache = {it["traj_id"]: _load_val_episode_data(it, norm_stats) for it in panel}
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    rows = []
    for it in panel:
        tid = it["traj_id"]
        z, caps = val_cache[tid]
        tr = int(it["t_restart"])
        cap = caps[tr]
        for ref_name, key in (("RawOracle", "raw_actions"), ("M111Oracle", "recon_actions")):
            arr = z[key]
            r = _eval_one_rollout(
                env=env,
                defaults=defaults,
                item=it,
                z=z,
                cap=cap,
                step_fn=lambda k, _o, _p, _e, _r, _m, a=arr, t0_=tr: a[min(t0_ + k, len(a) - 1)],
                norm_stats=norm_stats,
                mem_stats=mem_stats,
                use_online_mem=False,
            )
            r["arm"] = ref_name
            r["seed"] = 0
            rows.append(r)

    (out_dir / "ref.json").write_text(json.dumps({"wall_sec": time.time() - t0, "rollouts": rows}), encoding="utf-8")
    print(f"[Part E ref] done in {time.time() - t0:.1f}s", flush=True)


def run_worker_seed(seed: int) -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    out_dir = D18_OUT / "part_e_shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mem_stats = json.loads((D18_DATASET_DIR / "mem_norm_stats.json").read_text(encoding="utf-8"))
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_val_map = {e["traj_id"]: e for e in clean_b["episodes"]["val"]}

    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    val_cache = {it["traj_id"]: _load_val_episode_data(it, norm_stats) for it in panel}
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    # Load D17 Arm A reference + D18 Arms A, B, C, D (round2 upd=2400)
    cm17 = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    ck_d17a = Path(next(r["snapshots"]["1600"] for r in cm17["runs"] if r["arm"] == "A" and int(r["seed"]) == seed))
    mdl_d17a, _, _ = load_d17_checkpoint(ck_d17a, device=device, arm_override="A")

    d18_models = {}
    for arm in ("A", "B", "C", "D"):
        ck = D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS[arm]}_round2_upd2400.pt"
        mdl, _, _ = load_d18_checkpoint(ck, device=device, arm_override=arm)
        d18_models[arm] = mdl

    rows = []
    for it in panel:
        tid = it["traj_id"]
        z, caps = val_cache[tid]
        ev = clean_val_map[tid]
        tr = int(it["t_restart"])
        cap = caps[tr]

        # 1. D17 Arm A external reference
        pol17 = D17ClosedLoopPolicy(mdl_d17a, "A", book, device, max_pos=CTX)
        pol17.prefill(z["observations"][:tr], z["prev_actions"][:tr], z["enh_obs"][:tr], z["ref_obs"][:tr], z["submode_ids"][:tr])
        r17 = _eval_one_rollout(
            env=env,
            defaults=defaults,
            item=it,
            z=z,
            cap=cap,
            step_fn=lambda _k, o, p, e, r, _m, pol=pol17: pol.step(o, p, e, r, SLIP_SUBMODE_ID)[2],
            norm_stats=norm_stats,
            mem_stats=mem_stats,
            use_online_mem=False,
        )
        r17.update({"arm": "D17_ArmA_Ref", "seed": int(seed)})
        rows.append(r17)

        # 2. D18 Arms A, B, C, D
        for arm in ("A", "B", "C", "D"):
            pol = D18ClosedLoopPolicy(d18_models[arm], book, device, max_pos=CTX)
            pol.prefill(
                ev["observations"][:tr],
                ev["prev_actions"][:tr],
                ev["enh_obs"][:tr],
                ev["ref_obs"][:tr],
                ev["mem_obs"][:tr],
                ev["submode_ids"][:tr],
            )
            r = _eval_one_rollout(
                env=env,
                defaults=defaults,
                item=it,
                z=z,
                cap=cap,
                step_fn=lambda _k, o, p, e, r_, m, pol_=pol: pol_.step(o, p, e, r_, m, SLIP_SUBMODE_ID)[2],
                norm_stats=norm_stats,
                mem_stats=mem_stats,
                use_online_mem=(arm in ("C", "D")),
            )
            r.update({"arm": D18_ARM_LABELS[arm], "arm_code": arm, "seed": int(seed)})
            rows.append(r)

    (out_dir / f"seed_{seed}.json").write_text(json.dumps({"wall_sec": time.time() - t0, "seed": int(seed), "rollouts": rows}), encoding="utf-8")
    print(f"[Part E seed={seed}] done in {time.time() - t0:.1f}s ({len(rows)} rollouts)", flush=True)


def aggregate_part_e() -> dict[str, Any]:
    out_dir = D18_OUT / "part_e_shards"
    all_rows: list[dict[str, Any]] = []
    all_rows.extend(json.loads((out_dir / "ref.json").read_text(encoding="utf-8"))["rollouts"])
    for sd in SEEDS:
        all_rows.extend(json.loads((out_dir / f"seed_{sd}.json").read_text(encoding="utf-8"))["rollouts"])

    arms_order = (
        "RawOracle",
        "M111Oracle",
        "D17_ArmA_Ref",
        D18_ARM_LABELS["A"],
        D18_ARM_LABELS["B"],
        D18_ARM_LABELS["C"],
        D18_ARM_LABELS["D"],
    )
    by_arm: dict[str, Any] = {}
    by_arm_seed: dict[str, Any] = {}
    by_arm_donor: dict[str, Any] = {}
    for arm in arms_order:
        ar = [r for r in all_rows if r["arm"] == arm]
        by_arm[arm] = _agg_runs(ar)
        by_arm_donor[arm] = _macro_by_donor(ar)
        if arm not in ("RawOracle", "M111Oracle"):
            by_arm_seed[arm] = {str(sd): _agg_runs([r for r in ar if r["seed"] == sd]) for sd in SEEDS}

    # Part F paired contrasts (across episode-seed pairs AND donor-macro means)
    def _contrast(a1: str, a2: str) -> dict[str, Any]:
        k1 = D18_ARM_LABELS[a1]
        k2 = D18_ARM_LABELS[a2]
        m1, m2 = by_arm[k1], by_arm[k2]
        dm1, dm2 = by_arm_donor[k1]["donor_macro"], by_arm_donor[k2]["donor_macro"]
        s1 = by_arm_seed[k1]
        s2 = by_arm_seed[k2]
        per_seed_diff = {
            str(sd): {
                "goal_valid": float(s1[str(sd)]["goal_completion_bilateral_rate"] - s2[str(sd)]["goal_completion_bilateral_rate"]),
                "bil_long": float(s1[str(sd)]["strict_bilateral_survival_long"] - s2[str(sd)]["strict_bilateral_survival_long"]),
            }
            for sd in SEEDS
        }
        return {
            "goal_completion_bilateral_delta": float(m1["goal_completion_bilateral_rate"] - m2["goal_completion_bilateral_rate"]),
            "strict_bilateral_survival_delta": float(m1["strict_bilateral_survival_long"] - m2["strict_bilateral_survival_long"]),
            "irreversible_loss_delta": float(m1["irreversible_contact_loss_rate"] - m2["irreversible_contact_loss_rate"]),
            "donor_macro_goal_valid_delta": float(dm1["goal_completion_bilateral_rate"] - dm2["goal_completion_bilateral_rate"]),
            "donor_macro_bil_long_delta": float(dm1["strict_bilateral_survival_long"] - dm2["strict_bilateral_survival_long"]),
            "per_seed_delta": per_seed_diff,
        }

    contrasts = {
        "B_minus_A_dagger_no_mem": _contrast("B", "A"),
        "C_minus_A_mem_under_sft": _contrast("C", "A"),
        "D_minus_C_dagger_with_mem": _contrast("D", "C"),
        "D_minus_B_mem_under_dagger": _contrast("D", "B"),
    }

    out = {
        "experiment": "D18",
        "precision_dtype": "fp32",
        "max_slip_steps": MAX_SLIP_STEPS,
        "by_arm": by_arm,
        "by_arm_seed": by_arm_seed,
        "by_arm_donor": by_arm_donor,
        "part_f_contrasts": contrasts,
    }
    (D18_OUT / "d18_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== D18 PART E SUMMARY ===", flush=True)
    for arm in arms_order:
        s = by_arm[arm]
        dm = by_arm_donor[arm]["donor_macro"]
        print(
            f"  {arm:22s}: goal_valid={s['goal_completion_bilateral_rate']:.3f} (donor_macro={dm['goal_completion_bilateral_rate']:.3f}) "
            f"raw={s['goal_trigger_raw_rate']:.3f} bil_long={s['strict_bilateral_survival_long']:.3f} "
            f"loss={s['irreversible_contact_loss_rate']:.3f} H160_bil={s['bilateral_survival_H160']:.3f} "
            f"va={s['v_along_mean_mm_s']:.2f} fn={s['fn_mean']:.2f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=["ref", "seed_20", "seed_21", "seed_22", "agg"])
    args = ap.parse_args()
    if args.worker == "ref":
        run_worker_ref()
    elif args.worker.startswith("seed_"):
        run_worker_seed(int(args.worker.split("_")[1]))
    elif args.worker == "agg":
        aggregate_part_e()


if __name__ == "__main__":
    main()
