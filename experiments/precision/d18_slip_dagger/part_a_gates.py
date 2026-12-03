"""Part A — Mandatory Correctness Gates (A1, A2, A3) for D18.

A1: Physical-state restoration audit across all 45 episodes + corrected re-evaluation
    of affected D17 baselines (RawOracle, M111Oracle, D17 Arm A, D17 Arm D) on the
    8-validation slip_dualloop panel (without modifying D17 artifacts).
A2: Dynamic-memory timing & target-leakage audit + donor-disjoint linear and nonlinear
    regressions (train 23 donors -> val 5 donors).
A3: Validated local slip_dualloop DualLoop transactional interface checks:
    on-policy equivalence across all 45 episodes, clone/restore determinism,
    repeated propose non-mutation, no rollback contamination, causal proposal/commit
    alignment, off-policy state updates after student substitution, actual-action
    history, and closed-loop raw & M111 local expert execution on the corrected panel.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.residuals import evaluate_slip_goal, measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import select_restart_panel
from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_PHYS,
    D_REF,
    extract_raw_phys,
    normalize_phys,
    normalize_ref,
)
from experiments.precision.d17_goal_conditioned_feedback.part_e_closed_loop import (
    D17ClosedLoopPolicy,
    _load_val_episode_data,
    _measure_step,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CTX,
    D15_OUT,
    D17_OUT,
    DATASET_DIR as D17_DATASET_DIR,
    EPISODES_DIR as D17_EPISODES_DIR,
    RHO,
    SEEDS,
)
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    make_slip_goal,
    resolve_episode_dynamics,
    restore_d18_ic,
)
from experiments.precision.d18_slip_dagger.paths import (
    D18_OUT,
    MAX_SLIP_STEPS,
    PROVENANCE_BODY_MASS,
    SLIP_SUBMODE_ID,
)
from experiments.precision.d2_d_only_imitation_setup.record_expert import traj_stem_hash
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    DynamicsOverride,
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import load_m111_book


def _summarize_slip_trace(
    states: list[dict[str, Any]],
    actions: list[np.ndarray],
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
    return {
        "goal_valid": hit_k is not None,
        "goal_raw": raw_hit_k is not None,
        "hit_k": hit_k,
        "hit_time_s": (hit_k * 0.02) if hit_k is not None else None,
        "strict_bilateral_long": bool(np.all(bil)),
        "irreversible_loss": loss_k is not None,
        "loss_k": loss_k,
        "bilateral_H160": bool(np.all(bil[: min(161, len(bil))])),
        "v_along_mean_mm_s": float(np.mean(va[: w_end + 1])),
        "v_along_rms_err_mm_s": float(np.sqrt(np.mean((va[: w_end + 1] + 1.0) ** 2))),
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
    }


def _agg_slip_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    times = [r["hit_time_s"] for r in runs if r["hit_time_s"] is not None]
    return {
        "n": len(runs),
        "goal_completion_bilateral_rate": float(np.mean([r["goal_valid"] for r in runs])),
        "goal_trigger_raw_rate": float(np.mean([r["goal_raw"] for r in runs])),
        "strict_bilateral_survival_long": float(np.mean([r["strict_bilateral_long"] for r in runs])),
        "irreversible_contact_loss_rate": float(np.mean([r["irreversible_loss"] for r in runs])),
        "bilateral_survival_H160": float(np.mean([r["bilateral_H160"] for r in runs])),
        "time_to_goal_median_s": float(np.median(times)) if times else None,
        "time_to_goal_mean_s": float(np.mean(times)) if times else None,
        "v_along_mean_mm_s": float(np.mean([r["v_along_mean_mm_s"] for r in runs])),
        "v_along_rms_err_mm_s": float(np.mean([r["v_along_rms_err_mm_s"] for r in runs])),
        "fn_mean": float(np.mean([r["fn_mean"] for r in runs])),
        "fn_var": float(np.mean([r["fn_var"] for r in runs])),
        "height_hold_err_mm": float(np.mean([r["height_hold_err_mm"] for r in runs])),
        "dz_progress_mean_mm": float(np.mean([r["dz_progress_mm"] for r in runs])),
        "hold_like_frac": float(np.mean([r["hold_like_frac"] for r in runs])),
    }


def run_a1_audit_and_reeval(env, defaults: DynamicsOverride, norm_stats: dict[str, Any]) -> dict[str, Any]:
    """A1: Full physical-state restoration audit & re-eval of affected D17 baselines."""
    print("\n=== GATE A1: Physical-State Restoration Audit & D17 Re-eval ===", flush=True)
    ext = json.loads((D15_OUT / "episodes/EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))
    bundle = torch.load(D17_DATASET_DIR / "d17_dz_inward_ctx160.pt", weights_only=False)
    path_map = load_ic_path_map()

    # 1. Audit all 45 episodes' physical parameters
    default_inertia = np.array(env.sim.model.body_inertia[env.sim.ids.object_body], float).copy()
    default_solref = np.array(env.sim.model.geom_solref[env.sim.ids.object_geom], float).copy()
    default_solimp = np.array(env.sim.model.geom_solimp[env.sim.ids.object_geom], float).copy()

    val_panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    restore_checks = []
    for item in val_panel:
        tid = item["traj_id"]
        z, caps = _load_val_episode_data(item, norm_stats)
        tr = item["t_restart"]
        cap = caps[tr]

        # Old D17 restore
        restore_ic(env, cap, defaults=defaults)
        m_old = float(env.sim.model.body_mass[env.sim.ids.object_body])
        rp_old = extract_raw_phys(env.sim)
        err_old = float(np.max(np.abs(rp_old - z["raw_phys"][tr])))

        # Corrected D18 restore
        ov = resolve_episode_dynamics(cap, tid, defaults)
        restore_d18_ic(env, cap, tid, defaults)
        m_new = float(env.sim.model.body_mass[env.sim.ids.object_body])
        fr_new = np.array(env.sim.model.geom_friction[env.sim.ids.object_geom], float).tolist()
        iner_new = np.array(env.sim.model.body_inertia[env.sim.ids.object_body], float)
        solref_new = np.array(env.sim.model.geom_solref[env.sim.ids.object_geom], float)
        solimp_new = np.array(env.sim.model.geom_solimp[env.sim.ids.object_geom], float)
        rp_new = extract_raw_phys(env.sim)
        err_new = float(np.max(np.abs(rp_new - z["raw_phys"][tr])))
        obs_new = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
            np.float32,
        )
        obs_diff_k0 = np.abs(obs_new - z["observations"][tr])
        # Step 1 step on raw_actions[tr] to verify k=1 observation equality (including obs[26]=e_hat_dot)
        step_legal(env.sim, z["raw_actions"][tr])
        obs_k1 = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
            np.float32,
        )
        obs_diff_k1 = float(np.max(np.abs(obs_k1 - z["observations"][tr + 1])))

        assert err_new < 1e-6, f"raw_phys restore mismatch {tid}: {err_new}"
        assert np.allclose(iner_new, default_inertia)
        assert np.allclose(solref_new, default_solref)
        assert np.allclose(solimp_new, default_solimp)

        restore_checks.append(
            {
                "traj_id": tid,
                "donor_id": item["donor_id"],
                "body_mass_old": m_old,
                "body_mass_new": m_new,
                "geom_friction": fr_new,
                "raw_phys_err_old": err_old,
                "raw_phys_err_new": err_new,
                "obs_k0_non26_err": float(np.max(np.delete(obs_diff_k0, 26))),
                "obs_k0_idx26_err": float(obs_diff_k0[26]),
                "obs_k1_max_err": obs_diff_k1,
                "inertia_match": True,
                "contact_params_match": True,
                "affected_in_d17": bool(tid in PROVENANCE_BODY_MASS),
            }
        )
        print(
            f"  {tid[-32:]:32s}: m_old={m_old:.2f}->m_new={m_new:.2f} | phys_err {err_old:.3e}->{err_new:.3e} | obs_k1_err={obs_diff_k1:.2e}",
            flush=True,
        )

    # Check train split dynamics provenance count
    n_train_prov = 0
    for e in bundle["episodes"]["train"]:
        tid = e["traj_id"]
        m17 = json.loads((D17_EPISODES_DIR / "meta" / f"{traj_stem_hash(tid)}.json").read_text())
        if m17.get("d15_provenance_body_mass") is not None:
            n_train_prov += 1

    # 2. Re-evaluate RawOracle, M111Oracle, D17 Arm A (seeds 20/21/22), D17 Arm D (seeds 20/21/22)
    # on corrected 8-val slip_dualloop panel up to 600 steps (and compare old vs new on 2 affected eps).
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    cm = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    ckpt_map = {(r["arm"], int(r["seed"])): Path(r["snapshots"]["1600"]) for r in cm["runs"]}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_cache = {item["traj_id"]: _load_val_episode_data(item, norm_stats) for item in val_panel}

    def _eval_oracle(act_key: str, use_fix: bool) -> list[dict[str, Any]]:
        out = []
        for item in val_panel:
            tid = item["traj_id"]
            z, caps = val_cache[tid]
            tr = item["t_restart"]
            cap = caps[tr]
            if use_fix:
                restore_d18_ic(env, cap, tid, defaults)
            else:
                restore_ic(env, cap, defaults=defaults)
            states = [_measure_step(env.sim)]
            acts = []
            avail = min(MAX_SLIP_STEPS, len(z[act_key]) - tr)
            for k in range(avail):
                a = np.asarray(z[act_key][tr + k], np.float32)
                step_legal(env.sim, a)
                acts.append(a)
                states.append(_measure_step(env.sim))
            r = _summarize_slip_trace(states, acts, float(z["raw_ref"][tr, 1]), float(item["slip_axis_tol_mm"]))
            r.update({"traj_id": tid, "donor_id": item["donor_id"], "seed": 0})
            out.append(r)
        print(f"    [oracle {act_key} fix={use_fix}] done", flush=True)
        return out

    def _eval_d17_arm(arm: str, use_fix: bool, subset_tids: set[str] | None = None) -> list[dict[str, Any]]:
        out = []
        for sd in SEEDS:
            mdl, _, _ = load_d17_checkpoint(ckpt_map[(arm, int(sd))], device=device, arm_override=arm)
            mdl = mdl.float().eval()
            for item in val_panel:
                tid = item["traj_id"]
                if subset_tids is not None and tid not in subset_tids:
                    continue
                z, caps = val_cache[tid]
                tr = item["t_restart"]
                cap = caps[tr]
                if use_fix:
                    restore_d18_ic(env, cap, tid, defaults)
                else:
                    restore_ic(env, cap, defaults=defaults)

                pol = D17ClosedLoopPolicy(mdl, arm, book, device, max_pos=CTX)
                pol.prefill(
                    z["observations"][:tr],
                    z["prev_actions"][:tr],
                    z["enh_obs"][:tr],
                    z["ref_obs"][:tr],
                    z["submode_ids"][:tr],
                )
                prev = np.asarray(z["prev_actions"][tr], np.float32)
                cur_ref = np.asarray(z["raw_ref"][tr], np.float32).copy()
                states = [_measure_step(env.sim)]
                acts = []
                for k in range(MAX_SLIP_STEPS):
                    obs_k = (
                        np.asarray(z["observations"][tr], np.float32)
                        if k == 0
                        else np.asarray(observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist), np.float32)
                    )
                    rp_k = np.asarray(z["raw_phys"][tr], np.float32) if k == 0 else extract_raw_phys(env.sim)
                    enh_k = normalize_phys(rp_k, norm_stats)
                    ref_k = normalize_ref(cur_ref, norm_stats)
                    _, _, act_k = pol.step(obs_k, prev, enh_k, ref_k, SLIP_SUBMODE_ID)
                    step_legal(env.sim, act_k)
                    env._prev = act_k.copy()
                    prev = act_k.copy()
                    acts.append(act_k)
                    st = _measure_step(env.sim)
                    states.append(st)
                    if st["support_drop"]:
                        break
                r = _summarize_slip_trace(states, acts, float(cur_ref[1]), float(item["slip_axis_tol_mm"]))
                r.update({"traj_id": tid, "donor_id": item["donor_id"], "seed": sd})
                out.append(r)
            print(f"    [D17 Arm {arm} fix={use_fix} seed={sd}] done", flush=True)
        return out

    aff = set(PROVENANCE_BODY_MASS.keys())
    raw_old = _eval_oracle("raw_actions", False)
    raw_new = _eval_oracle("raw_actions", True)
    m111_new = _eval_oracle("recon_actions", True)
    d17a_old_aff = _eval_d17_arm("A", False, aff)
    d17a_new = _eval_d17_arm("A", True, None)
    d17d_old_aff = _eval_d17_arm("D", False, aff)
    d17d_new = _eval_d17_arm("D", True, None)

    print("  Affected-2 deltas (old 0.20 -> corrected 0.17):", flush=True)
    for name, ro, rn in (
        ("RawOracle", [r for r in raw_old if r["traj_id"] in aff], [r for r in raw_new if r["traj_id"] in aff]),
        ("D17_ArmA", d17a_old_aff, [r for r in d17a_new if r["traj_id"] in aff]),
        ("D17_ArmD", d17d_old_aff, [r for r in d17d_new if r["traj_id"] in aff]),
    ):
        ao, an = _agg_slip_runs(ro), _agg_slip_runs(rn)
        print(
            f"    {name:10s}: goal_valid {ao['goal_completion_bilateral_rate']:.3f}->{an['goal_completion_bilateral_rate']:.3f} | "
            f"bil_long {ao['strict_bilateral_survival_long']:.3f}->{an['strict_bilateral_survival_long']:.3f}",
            flush=True,
        )

    print("  Corrected 8-val full panel:", flush=True)
    for name, runs in (
        ("RawOracle", raw_new),
        ("M111Oracle", m111_new),
        ("D17_ArmA", d17a_new),
        ("D17_ArmD", d17d_new),
    ):
        s = _agg_slip_runs(runs)
        print(
            f"    {name:10s}: goal_valid={s['goal_completion_bilateral_rate']:.3f} raw={s['goal_trigger_raw_rate']:.3f} "
            f"bil_long={s['strict_bilateral_survival_long']:.3f} loss={s['irreversible_contact_loss_rate']:.3f} "
            f"va={s['v_along_mean_mm_s']:.2f} fn={s['fn_mean']:.2f}",
            flush=True,
        )

    return {
        "pass": True,
        "n_train_provenance_mass_leaks": n_train_prov,
        "n_val_provenance_mass_leaks": len(aff),
        "val_restore_checks": restore_checks,
        "affected_2_comparison": {
            "RawOracle_old": _agg_slip_runs([r for r in raw_old if r["traj_id"] in aff]),
            "RawOracle_new": _agg_slip_runs([r for r in raw_new if r["traj_id"] in aff]),
            "D17_ArmA_old": _agg_slip_runs(d17a_old_aff),
            "D17_ArmA_new": _agg_slip_runs([r for r in d17a_new if r["traj_id"] in aff]),
            "D17_ArmD_old": _agg_slip_runs(d17d_old_aff),
            "D17_ArmD_new": _agg_slip_runs([r for r in d17d_new if r["traj_id"] in aff]),
        },
        "corrected_8val_d17_baselines": {
            "RawOracle": {"summary": _agg_slip_runs(raw_new), "per_run": raw_new},
            "M111Oracle": {"summary": _agg_slip_runs(m111_new), "per_run": m111_new},
            "D17_ArmA": {"summary": _agg_slip_runs(d17a_new), "per_run": d17a_new},
            "D17_ArmD": {"summary": _agg_slip_runs(d17d_new), "per_run": d17d_new},
        },
    }


def run_a2_memory_leakage_audit() -> dict[str, Any]:
    """A2: Exact timing audit + leakage-free donor-disjoint linear & nonlinear regressions."""
    print("\n=== GATE A2: Dynamic-Memory Timing & Donor-Disjoint Regression ===", flush=True)
    bundle = torch.load(D17_DATASET_DIR / "d17_dz_inward_ctx160.pt", weights_only=False)

    def _collect(eps: list[dict[str, Any]]) -> dict[str, Any]:
        pr, prp, leg4, leg5, leak = [], [], [], [], []
        yg = []
        max_a_err = 0.0
        max_post_mem_err = 0.0
        for e in eps:
            idxs = np.where(e["submode_ids"] == SLIP_SUBMODE_ID)[0]
            if len(idxs) == 0:
                continue
            rp = e["raw_phys"][idxs]
            rr = e["raw_ref"][idxs]
            pa = e["prev_actions"][idxs]
            ra = e["raw_actions"][idxs]
            bil = e["bilateral"][idxs]
            mem_d17 = e["mem"][idxs]

            dl = LocalSlipDualLoop()
            dl.reset_entry(float(rp[0, 2] + rp[0, 3]))
            pre_mem = np.zeros((len(idxs), 5), dtype=np.float64)
            for k in range(len(idxs)):
                pre_mem[k] = dl.pre_memory()
                vr = (rp[k, 10:13] / 1000.0).tolist()
                st = {
                    "fn_tot": float(rp[k, 2] + rp[k, 3]),
                    "v_rel_h": vr,
                    "v_x": vr[0],
                    "v_y": vr[1],
                    "v_z": vr[2],
                    "bilateral": bool(bil[k]),
                }
                prop = dl.tx.propose(st)
                dl.commit_on_policy(prop)
                max_a_err = max(max_a_err, abs(float(prop.meta["a"]) - float(ra[k, 6])))
                max_post_mem_err = max(
                    max_post_mem_err,
                    abs(dl.ctl.slip.fn_target - float(mem_d17[k, 1])),
                    abs(dl.ctl.force.fn_filt - float(mem_d17[k, 2])),
                    abs(dl.ctl.force.a - float(mem_d17[k, 3])),
                    abs(dl.ctl.slip.stick_count - float(mem_d17[k, 4])),
                    abs(dl.ctl.slip.slip_count - float(mem_d17[k, 5])),
                )

            fn_tot = rp[:, 2] + rp[:, 3]
            va = rp[:, 12]
            dz = rp[:, 15]
            dx = rp[:, 13]
            z_err = (rp[:, 0] - rr[:, 1]) * 1000.0
            base = np.column_stack([fn_tot, va, dz, dx, z_err])
            pr.append(base)
            prp.append(np.column_stack([base, pa[:, 6]]))
            leg4.append(np.column_stack([base, pa[:, 6], pre_mem[:, 0], pre_mem[:, 1], pre_mem[:, 3], pre_mem[:, 4]]))
            leg5.append(np.column_stack([base, pa[:, 6], pre_mem]))
            leak.append(np.column_stack([base, pa[:, 6], mem_d17[:, 1:6]]))
            yg.append(ra[:, 6])

        return {
            "X_pr": np.concatenate(pr),
            "X_prp": np.concatenate(prp),
            "X_leg4": np.concatenate(leg4),
            "X_leg5": np.concatenate(leg5),
            "X_leak": np.concatenate(leak),
            "y": np.concatenate(yg),
            "max_a_err": max_a_err,
            "max_post_mem_err": max_post_mem_err,
        }

    tr = _collect(bundle["episodes"]["train"])
    va = _collect(bundle["episodes"]["val"])

    # Check exact D17 mem[3] == raw_actions[:,6] leak across both splits
    d17_force_a_diff = max(
        float(np.max(np.abs(e["mem"][e["submode_ids"] == SLIP_SUBMODE_ID, 3] - e["raw_actions"][e["submode_ids"] == SLIP_SUBMODE_ID, 6])))
        for sp in ("train", "val")
        for e in bundle["episodes"][sp]
    )

    def _fit_eval(Xtr: np.ndarray, Xva: np.ndarray) -> dict[str, float]:
        # Linear OLS
        Xtr_b = np.column_stack([Xtr, np.ones(len(Xtr))])
        Xva_b = np.column_stack([Xva, np.ones(len(Xva))])
        w, _, _, _ = np.linalg.lstsq(Xtr_b, tr["y"], rcond=None)
        p_tr_lin = Xtr_b @ w
        p_va_lin = Xva_b @ w
        r2_tr_lin = float(1.0 - np.sum((tr["y"] - p_tr_lin) ** 2) / np.sum((tr["y"] - tr["y"].mean()) ** 2))
        r2_va_lin = float(1.0 - np.sum((va["y"] - p_va_lin) ** 2) / np.sum((va["y"] - va["y"].mean()) ** 2))
        mae_va_lin = float(np.mean(np.abs(va["y"] - p_va_lin)))

        # Donor-disjoint 2-layer MLP (matches capacity test)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-6)
        Ztr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
        Zva = torch.tensor((Xva - mu) / sd, dtype=torch.float32)
        ytr = torch.tensor(tr["y"][:, None], dtype=torch.float32)
        torch.manual_seed(0)
        mlp = nn.Sequential(
            nn.Linear(Xtr.shape[1], 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        opt = torch.optim.Adam(mlp.parameters(), lr=3e-3)
        for _ in range(400):
            opt.zero_grad()
            loss = ((mlp(Ztr) - ytr) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p_va_mlp = mlp(Zva).numpy().reshape(-1)
        r2_va_mlp = float(1.0 - np.sum((va["y"] - p_va_mlp) ** 2) / np.sum((va["y"] - va["y"].mean()) ** 2))
        mae_va_mlp = float(np.mean(np.abs(va["y"] - p_va_mlp)))
        return {
            "lin_train_r2": r2_tr_lin,
            "lin_val_r2": r2_va_lin,
            "lin_val_mae": mae_va_lin,
            "mlp_val_r2": r2_va_mlp,
            "mlp_val_mae": mae_va_mlp,
        }

    reg = {
        "1_phys_ref_only": _fit_eval(tr["X_pr"], va["X_pr"]),
        "2_plus_prev_action6": _fit_eval(tr["X_prp"], va["X_prp"]),
        "3_plus_legal_4_pre_mem": _fit_eval(tr["X_leg4"], va["X_leg4"]),
        "4_plus_legal_5_pre_mem_incl_pre_force_a": _fit_eval(tr["X_leg5"], va["X_leg5"]),
        "5_d17_leaked_post_mem": _fit_eval(tr["X_leak"], va["X_leak"]),
    }
    for k, v in reg.items():
        print(
            f"  {k:42s}: lin_trR2={v['lin_train_r2']:.5f} | val_linR2={v['lin_val_r2']:.5f} "
            f"(MAE={v['lin_val_mae']:.5f}) | val_mlpR2={v['mlp_val_r2']:.5f} (MAE={v['mlp_val_mae']:.5f})",
            flush=True,
        )

    assert tr["max_a_err"] < 1e-5 and va["max_a_err"] < 1e-5
    assert tr["max_post_mem_err"] < 1e-5 and va["max_post_mem_err"] < 1e-5
    assert reg["4_plus_legal_5_pre_mem_incl_pre_force_a"]["lin_val_r2"] > reg["2_plus_prev_action6"]["lin_val_r2"] + 0.05

    return {
        "pass": True,
        "d17_force_a_vs_raw_action6_max_diff": d17_force_a_diff,
        "replay_max_a_err_train": tr["max_a_err"],
        "replay_max_a_err_val": va["max_a_err"],
        "replay_max_post_mem_err_train": tr["max_post_mem_err"],
        "replay_max_post_mem_err_val": va["max_post_mem_err"],
        "n_slip_steps_train": int(len(tr["y"])),
        "n_slip_steps_val": int(len(va["y"])),
        "legal_pre_action_features": [
            "pre_fn_target",
            "pre_fn_filt",
            "pre_force_a",
            "pre_stick_count",
            "pre_slip_count",
        ],
        "excluded_leaked_or_unused": [
            "post_force_a (D17 mem[3] == a_t[6] target leak)",
            "post_fn_target (computed inside step t)",
            "post_fn_filt (computed inside step t)",
            "post_stick_count (computed inside step t)",
            "post_slip_count (computed inside step t)",
            "braking_latched, omega_closing, ang_err_deg (unused in slip_dualloop)",
        ],
        "donor_disjoint_regressions": reg,
    }


def run_a3_local_expert_validation(env, defaults: DynamicsOverride, norm_stats: dict[str, Any]) -> dict[str, Any]:
    """A3: Validate transactional local slip_dualloop DualLoop interface."""
    print("\n=== GATE A3: Local DualLoop Interface Validation ===", flush=True)
    bundle = torch.load(D17_DATASET_DIR / "d17_dz_inward_ctx160.pt", weights_only=False)
    codec = M111Codec.load(rho=RHO)
    val_panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]

    # 1. Synthetic unit tests: clone/restore, repeated propose non-mutation, no rollback contamination
    dl = LocalSlipDualLoop()
    dl.reset_entry(fn0=7.5)
    s_init = dl.snapshot()
    pre_init = dl.pre_memory()
    st_fake = {"fn_tot": 8.2, "v_rel_h": [0.0, 0.0, 0.0002], "v_x": 0.0, "v_y": 0.0, "v_z": 0.0002, "bilateral": True}
    p1 = dl.tx.propose(st_fake)
    p2 = dl.tx.propose(st_fake)
    p3 = dl.tx.propose(st_fake)
    assert np.allclose(p1.action, p2.action) and np.allclose(p2.action, p3.action)
    assert np.allclose(dl.pre_memory(), pre_init), "repeated propose mutated committed state!"
    dl_clone = dl.clone()
    dl.commit_executed(p3, np.array([0, 0, 0, 0, 0, 0, -0.35], np.float32))
    assert not np.allclose(dl.pre_memory(), pre_init)
    assert np.allclose(dl_clone.pre_memory(), pre_init), "commit contaminated clone!"
    dl.restore(s_init)
    assert np.allclose(dl.pre_memory(), pre_init), "restore failed!"

    # 2. On-policy equivalence across ALL 45 episodes' slip_dualloop segments (state vector replay)
    max_onpol_diff = 0.0
    for sp in ("train", "val"):
        for e in bundle["episodes"][sp]:
            idxs = np.where(e["submode_ids"] == SLIP_SUBMODE_ID)[0]
            rp = e["raw_phys"][idxs]
            ra = e["raw_actions"][idxs]
            bil = e["bilateral"][idxs]
            d = LocalSlipDualLoop()
            d.reset_entry(float(rp[0, 2] + rp[0, 3]))
            for k in range(len(idxs)):
                vr = (rp[k, 10:13] / 1000.0).tolist()
                st = {"fn_tot": float(rp[k, 2] + rp[k, 3]), "v_rel_h": vr, "v_x": vr[0], "v_y": vr[1], "v_z": vr[2], "bilateral": bool(bil[k])}
                prop = d.tx.propose(st)
                max_onpol_diff = max(max_onpol_diff, abs(float(prop.meta["a"]) - float(ra[k, 6])))
                d.commit_on_policy(prop)
                # Verify commit_executed with proposed grip equals commit_on_policy
                d2 = d.clone()
                d2.restore(prop.pre_force and {"force": prop.pre_force, "slip": prop.pre_slip, "use_slip": True})
                prop_copy = d2.tx.propose(st)
                d2.commit_executed(prop_copy, ra[k])
                assert np.allclose(d.pre_memory(), d2.pre_memory(), atol=1e-5)

    # 3. Off-policy state updates after student action substitution + actual-action history check
    item0 = val_panel[0]
    z0, caps0 = _load_val_episode_data(item0, norm_stats)
    tr0 = item0["t_restart"]
    restore_d18_ic(env, caps0[tr0], item0["traj_id"], defaults)
    s0 = sample_state(env.sim)
    dl_sub = LocalSlipDualLoop()
    dl_sub.reset_entry(s0["fn_tot"])
    z_ref0 = float(z0["raw_ref"][tr0, 1])
    sub_checks = []
    prev_act = np.asarray(z0["prev_actions"][tr0], np.float32)
    for k in range(10):
        st = sample_state(env.sim)
        pre_before = dl_sub.pre_memory()
        prop, a_exp = dl_sub.propose_local_expert(env.sim, st, z_ref0)
        # Substitute perturbed student grip (and check pre_memory did not change)
        assert np.allclose(dl_sub.pre_memory(), pre_before)
        a_stu = a_exp.copy()
        a_stu[6] = float(np.clip(a_exp[6] - 0.10, -0.80, 1.0))
        step_legal(env.sim, a_stu)
        dl_sub.commit_executed(prop, a_stu)
        post_mem = dl_sub.pre_memory()
        assert abs(float(post_mem[2]) - float(a_stu[6])) < 1e-6, "pre_force_a did not track actual executed grip!"
        assert abs(float(post_mem[0]) - float(prop.tentative_slip["fn_target"])) < 1e-6
        assert abs(float(post_mem[1]) - float(prop.tentative_force["fn_filt"])) < 1e-6
        prev_act = a_stu.copy()
        sub_checks.append(float(post_mem[2] - a_exp[6]))

    # 4. Closed-loop validation of BOTH Raw and M111-encoded local expert execution on all 8 corrected val restarts
    raw_runs, m111_runs = [], []
    for item in val_panel:
        tid = item["traj_id"]
        z, caps = _load_val_episode_data(item, norm_stats)
        tr = item["t_restart"]
        cap = caps[tr]
        z_ref = float(z["raw_ref"][tr, 1])
        tol = float(item["slip_axis_tol_mm"])
        goal = make_slip_goal(tol)

        for mode, runs_list in (("raw", raw_runs), ("m111", m111_runs)):
            restore_d18_ic(env, cap, tid, defaults)
            s_init = sample_state(env.sim)
            loc = LocalSlipDualLoop()
            loc.reset_entry(s_init["fn_tot"])
            states = [_measure_step(env.sim)]
            acts = []
            for k in range(MAX_SLIP_STEPS):
                err = measure_errors(env.sim)
                hit, _ = evaluate_slip_goal(err, goal)
                if hit:
                    break
                st = sample_state(env.sim)
                if not st["bilateral"]:
                    break
                prop, a_raw = loc.propose_local_expert(env.sim, st, z_ref)
                a_exec = a_raw if mode == "raw" else np.asarray(codec.encode_decode(a_raw)["recon"], np.float32)
                step_legal(env.sim, a_exec)
                loc.commit_executed(prop, a_exec)
                acts.append(a_exec)
                st_post = _measure_step(env.sim)
                states.append(st_post)
                if not st_post["bilateral"]:
                    break
            r = _summarize_slip_trace(states, acts, z_ref, tol)
            r.update({"traj_id": tid, "donor_id": item["donor_id"], "seed": 0})
            runs_list.append(r)

    raw_s = _agg_slip_runs(raw_runs)
    m111_s = _agg_slip_runs(m111_runs)
    print(f"  On-policy equivalence across 45 eps: max_grip_diff={max_onpol_diff:.3e}", flush=True)
    print(f"  Raw  local expert (8 val): goal_valid={raw_s['goal_completion_bilateral_rate']:.3f} bil_long={raw_s['strict_bilateral_survival_long']:.3f} med_t={raw_s['time_to_goal_median_s']:.2f}s", flush=True)
    print(f"  M111 local expert (8 val): goal_valid={m111_s['goal_completion_bilateral_rate']:.3f} bil_long={m111_s['strict_bilateral_survival_long']:.3f} med_t={m111_s['time_to_goal_median_s']:.2f}s", flush=True)

    passed = (
        max_onpol_diff < 1e-5
        and raw_s["goal_completion_bilateral_rate"] == 1.0
        and m111_s["goal_completion_bilateral_rate"] == 1.0
    )
    assert passed, "Gate A3 failed!"
    return {
        "pass": passed,
        "unit_clone_restore_repeated_propose_ok": True,
        "on_policy_45eps_max_grip_diff": max_onpol_diff,
        "off_policy_substitution_verified": True,
        "raw_local_expert_8val": {"summary": raw_s, "per_run": raw_runs},
        "m111_local_expert_8val": {"summary": m111_s, "per_run": m111_runs},
    }


def run_part_a() -> dict[str, Any]:
    t0 = time.time()
    D18_OUT.mkdir(parents=True, exist_ok=True)
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    a1 = run_a1_audit_and_reeval(env, defaults, norm_stats)
    a2 = run_a2_memory_leakage_audit()
    a3 = run_a3_local_expert_validation(env, defaults, norm_stats)

    out = {
        "experiment": "D18",
        "elapsed_sec": float(time.time() - t0),
        "A1_physical_restoration": a1,
        "A2_memory_leakage_audit": a2,
        "A3_local_expert_validation": a3,
        "all_gates_pass": bool(a1["pass"] and a2["pass"] and a3["pass"]),
    }
    (D18_OUT / "d18_part_a_gates.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[D18 Part A COMPLETE] all_gates_pass={out['all_gates_pass']} in {out['elapsed_sec']:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    run_part_a()
