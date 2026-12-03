"""Part E (fp32 Closed-Loop Eval), Part F (Conditional Channel Isolation), and Part G (Contrasts & Decision)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.residuals import evaluate_slip_goal, measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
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
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    check_local_slip_domain,
    make_slip_goal,
    restore_d18_ic,
)
from experiments.precision.d19_continuous_grip.models_d19 import (
    D19ClosedLoopPolicy,
    load_d19_checkpoint,
)
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D17_DATASET_DIR,
    D17_OUT,
    D18_DATASET_DIR,
    D19_ARM_LABELS,
    D19_CKPT_DIR,
    D19_OUT,
    MAX_SLIP_STEPS,
    RHO,
    SEEDS,
    SLIP_SUBMODE_ID,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
from models.m111_checkpoint import load_m111_book


def _summarize_trace(
    states: list[dict[str, Any]],
    actions: list[np.ndarray],
    prev_actions_list: list[np.ndarray],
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

    act_l2s, a06_l2s, g_biases, g_maes, da_maes = [], [], [], [], []
    valid_g_seq, valid_e_seq = [], []
    for k in range(min(w_end, len(exp_raw_actions))):
        ex = exp_raw_actions[k]
        if ex is not None:
            ak = actions[k]
            act_l2s.append(float(np.linalg.norm(ak - ex)))
            a06_l2s.append(float(np.linalg.norm(ak[:6] - ex[:6])))
            g_biases.append(float(ak[6] - ex[6]))
            g_maes.append(abs(float(ak[6] - ex[6])))
            p6 = float(prev_actions_list[k][6])
            da_maes.append(abs((float(ak[6]) - p6) - (float(ex[6]) - p6)))
            valid_g_seq.append(float(ak[6]))
            valid_e_seq.append(float(ex[6]))

    temp_dg_mae = (
        float(np.mean(np.abs(np.diff(valid_g_seq) - np.diff(valid_e_seq))))
        if len(valid_g_seq) >= 2
        else None
    )

    fn_w = fn[: w_end + 1]
    fn_osc_std = float(np.std(fn_w)) if len(fn_w) else 0.0
    fn_osc_iqr = float(np.quantile(fn_w, 0.95) - np.quantile(fn_w, 0.05)) if len(fn_w) >= 2 else 0.0
    fn_osc_p2p = float(np.max(fn_w) - np.min(fn_w)) if len(fn_w) else 0.0
    fn_osc_hf = float(np.sqrt(np.mean(np.diff(fn_w) ** 2))) if len(fn_w) >= 2 else 0.0

    # Failure mode categorization (mutually exclusive & exhaustive)
    if hit_k is not None:
        failure_mode = "valid_goal_completion"
    elif raw_hit_k is not None:
        failure_mode = "fall_cross_raw_only"
    elif loss_k is not None:
        failure_mode = "drop_before_raw"
    else:
        failure_mode = "timeout_stuck_bilateral"

    h160 = min(160, len(states) - 1)
    return {
        "goal_valid": hit_k is not None,
        "goal_raw": raw_hit_k is not None,
        "failure_mode": failure_mode,
        "hit_k": hit_k,
        "hit_time_s": (hit_k * 0.02) if hit_k is not None else None,
        "strict_bilateral_long": bool(np.all(bil)),
        "any_bilateral_loss": loss_k is not None,
        "loss_k": loss_k,
        "bilateral_H160": bool(np.all(bil[: h160 + 1])) and (h160 == 160 or (hit_k is not None and hit_k <= 160)),
        "dz_progress_H160_mm": float(dz[0] - dz[h160]),
        "v_along_mean_mm_s": float(np.mean(va[: w_end + 1])),
        "v_along_target_rms_err_mm_s": float(np.sqrt(np.mean((va[: w_end + 1] + 1.0) ** 2))),
        "v_along_target_mae_mm_s": float(np.mean(np.abs(va[: w_end + 1] + 1.0))),
        "fn_mean": float(np.mean(fn_w)),
        "fn_var": float(np.var(fn_w)),
        "fn_osc_amp_std": fn_osc_std,
        "fn_osc_amp_iqr_95_05": fn_osc_iqr,
        "fn_osc_amp_p2p": fn_osc_p2p,
        "fn_osc_highfreq_rms": fn_osc_hf,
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
        "a06_l2_err": float(np.mean(a06_l2s)) if a06_l2s else None,
        "grip_action_bias": float(np.mean(g_biases)) if g_biases else None,
        "grip_action_mae": float(np.mean(g_maes)) if g_maes else None,
        "grip_step_change_mae": float(np.mean(da_maes)) if da_maes else None,
        "grip_temporal_diff_mae": temp_dg_mae,
    }


def _agg_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {"n": 0}
    times = [r["hit_time_s"] for r in runs if r["hit_time_s"] is not None]

    def _m(key: str):
        vals = [r[key] for r in runs if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    fm_counts = {
        "valid_goal_completion": sum(1 for r in runs if r["failure_mode"] == "valid_goal_completion"),
        "fall_cross_raw_only": sum(1 for r in runs if r["failure_mode"] == "fall_cross_raw_only"),
        "drop_before_raw": sum(1 for r in runs if r["failure_mode"] == "drop_before_raw"),
        "timeout_stuck_bilateral": sum(1 for r in runs if r["failure_mode"] == "timeout_stuck_bilateral"),
    }
    return {
        "n": len(runs),
        "goal_completion_bilateral_rate": float(np.mean([r["goal_valid"] for r in runs])),
        "goal_trigger_raw_rate": float(np.mean([r["goal_raw"] for r in runs])),
        "strict_bilateral_survival_long": float(np.mean([r["strict_bilateral_long"] for r in runs])),
        "any_bilateral_loss_rate": float(np.mean([r["any_bilateral_loss"] for r in runs])),
        "bilateral_survival_H160": float(np.mean([r["bilateral_H160"] for r in runs])),
        "dz_progress_H160_mm": float(np.mean([r["dz_progress_H160_mm"] for r in runs])),
        "time_to_goal_median_s": float(np.median(times)) if times else None,
        "time_to_goal_mean_s": float(np.mean(times)) if times else None,
        "v_along_mean_mm_s": float(np.mean([r["v_along_mean_mm_s"] for r in runs])),
        "v_along_target_rms_err_mm_s": float(np.mean([r["v_along_target_rms_err_mm_s"] for r in runs])),
        "v_along_target_mae_mm_s": float(np.mean([r["v_along_target_mae_mm_s"] for r in runs])),
        "fn_mean": float(np.mean([r["fn_mean"] for r in runs])),
        "fn_var": float(np.mean([r["fn_var"] for r in runs])),
        "fn_osc_amp_std": float(np.mean([r["fn_osc_amp_std"] for r in runs])),
        "fn_osc_amp_iqr_95_05": float(np.mean([r["fn_osc_amp_iqr_95_05"] for r in runs])),
        "fn_osc_amp_p2p": float(np.mean([r["fn_osc_amp_p2p"] for r in runs])),
        "fn_osc_highfreq_rms": float(np.mean([r["fn_osc_highfreq_rms"] for r in runs])),
        "height_hold_err_mm": float(np.mean([r["height_hold_err_mm"] for r in runs])),
        "dz_progress_mean_mm": float(np.mean([r["dz_progress_mm"] for r in runs])),
        "hold_like_frac": float(np.mean([r["hold_like_frac"] for r in runs])),
        "valid_query_coverage": float(np.mean([r["valid_query_coverage"] for r in runs])),
        "decoded_action_l2_err": _m("decoded_action_l2_err"),
        "a06_l2_err": _m("a06_l2_err"),
        "grip_action_bias": _m("grip_action_bias"),
        "grip_action_mae": _m("grip_action_mae"),
        "grip_step_change_mae": _m("grip_step_change_mae"),
        "grip_temporal_diff_mae": _m("grip_temporal_diff_mae"),
        "failure_modes": fm_counts,
    }


def _macro_by_donor(runs: list[dict[str, Any]]) -> dict[str, Any]:
    donors = sorted({r["donor_id"] for r in runs})
    per_d = {d: _agg_runs([r for r in runs if r["donor_id"] == d]) for d in donors}
    keys = (
        "goal_completion_bilateral_rate",
        "goal_trigger_raw_rate",
        "strict_bilateral_survival_long",
        "any_bilateral_loss_rate",
        "bilateral_survival_H160",
        "fn_mean",
        "fn_osc_amp_iqr_95_05",
        "height_hold_err_mm",
        "grip_action_bias",
    )
    dm = {}
    for k in keys:
        vals = [per_d[d][k] for d in donors if per_d[d][k] is not None]
        dm[k] = float(np.mean(vals)) if vals else None
    return {
        "n_donors": len(donors),
        "donor_macro": dm,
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
    oracle_mode: str | None = None,
    codec: M111Codec | None = None,
) -> dict[str, Any]:
    """Run one fp32 closed-loop slip_dualloop rollout without advancing the global FSM."""
    tid = item["traj_id"]
    tr = int(item["t_restart"])
    restore_d18_ic(env, cap, tid, defaults)
    s0 = sample_state(env.sim)

    shadow_dl = LocalSlipDualLoop()
    shadow_dl.reset_entry(s0["fn_tot"])

    cur_ref = np.asarray(z["raw_ref"][tr], np.float32).copy()
    z_ref = float(cur_ref[1])
    tol = float(item["slip_axis_tol_mm"])
    dx_entry = float(z["raw_phys"][tr, 13])
    goal = make_slip_goal(tol)
    prev = np.asarray(z["prev_actions"][tr], np.float32).copy()

    states = [_measure_step(env.sim)]
    actions: list[np.ndarray] = []
    prev_actions_list: list[np.ndarray] = []
    exp_raw_actions: list[np.ndarray | None] = []
    valid_queries: list[bool] = []
    domain_alive = True

    for k in range(MAX_SLIP_STEPS):
        err = measure_errors(env.sim)
        hit, _ = evaluate_slip_goal(err, goal)
        if hit and states[-1]["bilateral"]:
            break

        if k == 0:
            _ = observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist)
            obs_k = np.asarray(z["observations"][tr], np.float32)
            rp_k = np.asarray(z["raw_phys"][tr], np.float32)
        else:
            obs_k = np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                np.float32,
            )
            rp_k = extract_raw_phys(env.sim)
        enh_k = normalize_phys(rp_k, norm_stats)
        ref_k = normalize_ref(cur_ref, norm_stats)

        st_sim = sample_state(env.sim)
        if domain_alive:
            dom = check_local_slip_domain(
                env.sim,
                st_sim,
                goal,
                dx_entry=dx_entry,
                step_from_entry=k,
                max_steps=MAX_SLIP_STEPS,
                require_bilateral=(k > 0),
            )
            domain_alive = dom.valid_for_query
        valid_queries.append(bool(domain_alive))

        # Transactional proposal using shadow_dl (or active oracle_dl for Oracles & Part F interventions)
        s_prop, a_exp = shadow_dl.propose_local_expert(env.sim, st_sim, z_ref)
        exp_raw_actions.append(a_exp if domain_alive else None)

        if oracle_mode == "raw":
            act_k = np.asarray(a_exp, np.float32)
        elif oracle_mode == "m111":
            assert codec is not None
            act_k = np.asarray(codec.encode_decode(a_exp)["recon"], np.float32)
        else:
            act_k = np.asarray(step_fn(k, obs_k, prev, enh_k, ref_k, a_exp), np.float32)

        prev_actions_list.append(prev.copy())
        step_legal(env.sim, act_k)
        env._prev = act_k.copy()
        prev = act_k.copy()
        actions.append(act_k)
        shadow_dl.commit_executed(s_prop, act_k)

        st_m = _measure_step(env.sim)
        states.append(st_m)
        if st_m["support_drop"]:
            break

    res = _summarize_trace(states, actions, prev_actions_list, exp_raw_actions, valid_queries, z_ref, tol)
    res.update({"traj_id": tid, "donor_id": item["donor_id"], "restart_id": item["restart_id"]})
    return res


def run_worker_ref() -> None:
    t0 = time.time()
    out_dir = D19_OUT / "_tmp_part_e_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    val_cache = {it["traj_id"]: _load_val_episode_data(it, norm_stats) for it in panel}
    codec = M111Codec.load(rho=RHO)
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    rows = []
    for it in panel:
        tid = it["traj_id"]
        z, caps = val_cache[tid]
        tr = int(it["t_restart"])
        cap = caps[tr]
        for ref_name, om in (("RawOracle", "raw"), ("M111Oracle", "m111")):
            r = _eval_one_rollout(
                env=env,
                defaults=defaults,
                item=it,
                z=z,
                cap=cap,
                step_fn=None,
                norm_stats=norm_stats,
                oracle_mode=om,
                codec=codec,
            )
            r["arm"] = ref_name
            r["seed"] = 0
            rows.append(r)

    (out_dir / "ref.json").write_text(json.dumps({"wall_sec": time.time() - t0, "rollouts": rows}), encoding="utf-8")
    print(f"[D19 Part E ref] done in {time.time() - t0:.1f}s", flush=True)


def run_worker_seed(seed: int) -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    out_dir = D19_OUT / "_tmp_part_e_shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_val_map = {e["traj_id"]: e for e in clean_b["episodes"]["val"]}
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)

    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    val_cache = {it["traj_id"]: _load_val_episode_data(it, norm_stats) for it in panel}
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    cm17 = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    ck_d17a = Path(next(r["snapshots"]["1600"] for r in cm17["runs"] if r["arm"] == "A" and int(r["seed"]) == seed))
    mdl_d17a, _, _ = load_d17_checkpoint(ck_d17a, device=device, arm_override="A")

    d19_models = {}
    for arm in ("A", "B", "C", "D"):
        ck = D19_CKPT_DIR / f"seed_{seed}" / f"{D19_ARM_LABELS[arm]}_round2_upd2400.pt"
        mdl, _, _ = load_d19_checkpoint(ck, device=device, arm_override=arm)
        d19_models[arm] = mdl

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
            step_fn=lambda _k, o, p, e, r_, _ae, pol=pol17: pol.step(o, p, e, r_, SLIP_SUBMODE_ID)[2],
            norm_stats=norm_stats,
        )
        r17.update({"arm": "D17_ArmA_Ref", "seed": int(seed)})
        rows.append(r17)

        # 2. D19 Arms A, B, C, D
        for arm in ("A", "B", "C", "D"):
            pol = D19ClosedLoopPolicy(d19_models[arm], book, device, max_pos=CTX)
            pol.prefill(
                ev["observations"][:tr],
                ev["prev_actions"][:tr],
                ev["enh_obs"][:tr],
                ev["ref_obs"][:tr],
                ev["submode_ids"][:tr],
            )
            r = _eval_one_rollout(
                env=env,
                defaults=defaults,
                item=it,
                z=z,
                cap=cap,
                step_fn=lambda _k, o, p, e, r_, _ae, pol_=pol: pol_.step(o, p, e, r_, SLIP_SUBMODE_ID)["act"],
                norm_stats=norm_stats,
            )
            r.update({"arm": D19_ARM_LABELS[arm], "arm_code": arm, "seed": int(seed)})
            rows.append(r)

    (out_dir / f"seed_{seed}.json").write_text(json.dumps({"wall_sec": time.time() - t0, "seed": int(seed), "rollouts": rows}), encoding="utf-8")
    print(f"[D19 Part E seed={seed}] done in {time.time() - t0:.1f}s ({len(rows)} rollouts)", flush=True)


_PART_F_MODES = (
    ("SFT_M111_Neural_a06_Plus_Oracle_a6", "A", "neural_06_oracle_6"),
    ("SFT_ContArm_Neural_a06_Plus_Oracle_a6", "B", "neural_06_oracle_6"),
    ("SFT_Oracle_a06_Plus_M111_a6", "A", "oracle_06_neural_6"),
    ("SFT_Oracle_a06_Plus_ContGrip_a6", "B", "oracle_06_neural_6"),
    ("DAgger_M111_Neural_a06_Plus_Oracle_a6", "C", "neural_06_oracle_6"),
    ("DAgger_ContArm_Neural_a06_Plus_Oracle_a6", "D", "neural_06_oracle_6"),
    ("DAgger_Oracle_a06_Plus_M111_a6", "C", "oracle_06_neural_6"),
    ("DAgger_Oracle_a06_Plus_ContGrip_a6", "D", "oracle_06_neural_6"),
)


def run_part_f_worker(seed: int, arm_group: str) -> None:
    """Run one (seed, arm_group) shard of Part F Channel Isolation."""
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_val_map = {e["traj_id"]: e for e in clean_b["episodes"]["val"]}
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)

    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    val_cache = {it["traj_id"]: _load_val_episode_data(it, norm_stats) for it in panel}
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    if arm_group == "sft":
        arm_set = ("A", "B")
    elif arm_group == "dagger":
        arm_set = ("C", "D")
    else:
        arm_set = ("A", "B", "C", "D")

    modes = [m for m in _PART_F_MODES if m[1] in arm_set]
    mdls = {}
    for arm in arm_set:
        ck = D19_CKPT_DIR / f"seed_{seed}" / f"{D19_ARM_LABELS[arm]}_round2_upd2400.pt"
        mdl, _, _ = load_d19_checkpoint(ck, device=device, arm_override=arm)
        mdls[arm] = mdl

    rows = []
    for it in panel:
        tid = it["traj_id"]
        z, caps = val_cache[tid]
        ev = clean_val_map[tid]
        tr = int(it["t_restart"])
        cap = caps[tr]
        for mode_name, arm_code, kind in modes:
            pol = D19ClosedLoopPolicy(mdls[arm_code], book, device, max_pos=CTX)
            pol.prefill(
                ev["observations"][:tr],
                ev["prev_actions"][:tr],
                ev["enh_obs"][:tr],
                ev["ref_obs"][:tr],
                ev["submode_ids"][:tr],
            )

            def _step(_k, o, p, e, r_, a_exp, pol_=pol, knd=kind):
                a_stu = pol_.step(o, p, e, r_, SLIP_SUBMODE_ID)["act"]
                out_a = a_stu.copy()
                if knd == "neural_06_oracle_6":
                    out_a[6] = float(a_exp[6])
                elif knd == "oracle_06_neural_6":
                    out_a[:6] = a_exp[:6]
                return out_a

            r = _eval_one_rollout(
                env=env,
                defaults=defaults,
                item=it,
                z=z,
                cap=cap,
                step_fn=_step,
                norm_stats=norm_stats,
            )
            r.update({"mode": mode_name, "arm_code": arm_code, "kind": kind, "seed": int(seed)})
            rows.append(r)

    out_dir = D19_OUT / "_tmp_part_e_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = {"wall_sec": float(time.time() - t0), "seed": int(seed), "arm_group": arm_group, "rollouts": rows}
    (out_dir / f"part_f_{arm_group}_{seed}.json").write_text(json.dumps(shard), encoding="utf-8")
    print(f"[D19 Part F {arm_group} seed={seed}] done in {shard['wall_sec']:.1f}s ({len(rows)} rollouts)", flush=True)


def aggregate_part_f() -> dict[str, Any]:
    out_dir = D19_OUT / "_tmp_part_e_shards"
    all_rows: list[dict[str, Any]] = []
    max_wall = 0.0
    for p in sorted(out_dir.glob("part_f_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        all_rows.extend(d["rollouts"])
        max_wall = max(max_wall, float(d.get("wall_sec", 0.0)))
    by_mode = {}
    by_mode_donor = {}
    by_mode_seed = {}
    for mode_name, _, _ in _PART_F_MODES:
        mr = [r for r in all_rows if r["mode"] == mode_name]
        if not mr:
            continue
        by_mode[mode_name] = _agg_runs(mr)
        by_mode_donor[mode_name] = _macro_by_donor(mr)
        by_mode_seed[mode_name] = {str(sd): _agg_runs([r for r in mr if r["seed"] == sd]) for sd in SEEDS}
    out = {"max_worker_wall_sec": max_wall, "by_mode": by_mode, "by_mode_seed": by_mode_seed, "by_mode_donor": by_mode_donor}
    (out_dir / "part_f.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_part_f_isolation() -> dict[str, Any]:
    for sd in SEEDS:
        run_part_f_worker(sd, "all")
    return aggregate_part_f()


def aggregate_part_e_and_finalize() -> dict[str, Any]:
    out_dir = D19_OUT / "_tmp_part_e_shards"
    all_rows: list[dict[str, Any]] = []
    all_rows.extend(json.loads((out_dir / "ref.json").read_text(encoding="utf-8"))["rollouts"])
    for sd in SEEDS:
        all_rows.extend(json.loads((out_dir / f"seed_{sd}.json").read_text(encoding="utf-8"))["rollouts"])

    arms_order = (
        "RawOracle",
        "M111Oracle",
        "D17_ArmA_Ref",
        D19_ARM_LABELS["A"],
        D19_ARM_LABELS["B"],
        D19_ARM_LABELS["C"],
        D19_ARM_LABELS["D"],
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

    def _contrast(a1: str, a2: str) -> dict[str, Any]:
        k1, k2 = D19_ARM_LABELS[a1], D19_ARM_LABELS[a2]
        m1, m2 = by_arm[k1], by_arm[k2]
        dm1, dm2 = by_arm_donor[k1]["donor_macro"], by_arm_donor[k2]["donor_macro"]
        s1, s2 = by_arm_seed[k1], by_arm_seed[k2]
        per_seed = {
            str(sd): {
                "goal_valid": float(s1[str(sd)]["goal_completion_bilateral_rate"] - s2[str(sd)]["goal_completion_bilateral_rate"]),
                "bil_long": float(s1[str(sd)]["strict_bilateral_survival_long"] - s2[str(sd)]["strict_bilateral_survival_long"]),
                "loss": float(s1[str(sd)]["any_bilateral_loss_rate"] - s2[str(sd)]["any_bilateral_loss_rate"]),
                "grip_bias_delta": float(s1[str(sd)]["grip_action_bias"] - s2[str(sd)]["grip_action_bias"]),
            }
            for sd in SEEDS
        }
        return {
            "goal_completion_bilateral_delta": float(m1["goal_completion_bilateral_rate"] - m2["goal_completion_bilateral_rate"]),
            "strict_bilateral_survival_delta": float(m1["strict_bilateral_survival_long"] - m2["strict_bilateral_survival_long"]),
            "any_bilateral_loss_delta": float(m1["any_bilateral_loss_rate"] - m2["any_bilateral_loss_rate"]),
            "bilateral_H160_delta": float(m1["bilateral_survival_H160"] - m2["bilateral_survival_H160"]),
            "grip_bias_delta": float(m1["grip_action_bias"] - m2["grip_action_bias"]),
            "fn_mean_delta": float(m1["fn_mean"] - m2["fn_mean"]),
            "donor_macro_goal_valid_delta": float(dm1["goal_completion_bilateral_rate"] - dm2["goal_completion_bilateral_rate"]),
            "donor_macro_bil_long_delta": float(dm1["strict_bilateral_survival_long"] - dm2["strict_bilateral_survival_long"]),
            "donor_macro_loss_delta": float(dm1["any_bilateral_loss_rate"] - dm2["any_bilateral_loss_rate"]),
            "per_seed_delta": per_seed,
        }

    contrasts = {
        "B_minus_A_ContGrip_under_SFT": _contrast("B", "A"),
        "D_minus_C_ContGrip_under_DAgger": _contrast("D", "C"),
        "C_minus_A_DAgger_under_M111": _contrast("C", "A"),
        "D_minus_B_DAgger_under_ContGrip": _contrast("D", "B"),
    }

    part_e = {
        "precision_dtype": "fp32",
        "max_slip_steps": MAX_SLIP_STEPS,
        "by_arm": by_arm,
        "by_arm_seed": by_arm_seed,
        "by_arm_donor": by_arm_donor,
    }

    res_p = D19_OUT / "d19_results.json"
    blob = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else {}
    blob["part_e"] = part_e
    if not (out_dir / "part_f.json").is_file() and list(out_dir.glob("part_f_*.json")):
        aggregate_part_f()
    if (out_dir / "part_f.json").is_file():
        blob["part_f"] = json.loads((out_dir / "part_f.json").read_text(encoding="utf-8"))
    blob["part_g_contrasts"] = contrasts
    res_p.write_text(json.dumps(blob, indent=2), encoding="utf-8")

    # Build single clean reproducibility config
    repro = {
        "experiment": "D19_Continuous_Grip_vs_M111_Action_Parameterization",
        "target_submode": "slip_dualloop",
        "fixed_conditions": {
            "dataset_clean": str(D18_DATASET_DIR / "d18_clean_ctx160.pt"),
            "dagger_enriched_pattern": str(D19_OUT / "dataset/d19_dagger_armB_seed{seed}.pt"),
            "heldout_val_learner_bank": str(D19_OUT / "dataset/val_learner_query_bank.pt"),
            "ctx": CTX,
            "rho": RHO,
            "arch": {"layers": 2, "heads": 4, "d_model": 64, "dim_feedforward": 128, "input_dim": 102, "explicit_mem_masked": True},
            "seeds": list(SEEDS),
            "eval_dtype": "fp32",
            "eval_max_slip_steps": MAX_SLIP_STEPS,
        },
        "training_schedule_and_loss": blob.get("part_c", {}).get("schedule_audit"),
        "final_checkpoints": {
            str(sd): blob["part_c"]["by_seed"][str(sd)]["final_ckpts"] for sd in SEEDS
        }
        if "part_c" in blob
        else {},
    }
    (D19_OUT / "d19_repro_config.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    # Remove temporary shard directory so only clean artifacts remain
    shutil.rmtree(out_dir, ignore_errors=True)

    print("\n=== D19 PART E SUMMARY ===", flush=True)
    for arm in arms_order:
        s = by_arm[arm]
        dm = by_arm_donor[arm]["donor_macro"]
        print(
            f"  {arm:30s}: goal_valid={s['goal_completion_bilateral_rate']:.3f} (donor={dm['goal_completion_bilateral_rate']:.3f}) "
            f"raw={s['goal_trigger_raw_rate']:.3f} bil_long={s['strict_bilateral_survival_long']:.3f} "
            f"loss={s['any_bilateral_loss_rate']:.3f} t_med={s['time_to_goal_median_s']} "
            f"fn={s['fn_mean']:.2f} g_bias={s['grip_action_bias']} fm={s['failure_modes']}",
            flush=True,
        )
    return blob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--worker",
        required=True,
        choices=[
            "ref",
            "seed_20",
            "seed_21",
            "seed_22",
            "part_f",
            "part_f_sft_20",
            "part_f_dag_20",
            "part_f_sft_21",
            "part_f_dag_21",
            "part_f_sft_22",
            "part_f_dag_22",
            "agg",
        ],
    )
    args = ap.parse_args()
    if args.worker == "ref":
        run_worker_ref()
    elif args.worker.startswith("seed_"):
        run_worker_seed(int(args.worker.split("_")[1]))
    elif args.worker == "part_f":
        run_part_f_isolation()
    elif args.worker.startswith("part_f_"):
        _, _, grp, sd_str = args.worker.split("_")
        grp_full = "sft" if grp == "sft" else "dagger"
        run_part_f_worker(int(sd_str), grp_full)
    elif args.worker == "agg":
        aggregate_part_e_and_finalize()


if __name__ == "__main__":
    main()
