"""D19 dataset builder:
1. Recovers exact raw expert grip targets on existing D18 no-memory DAgger windows
   (zero new DAgger collection; matches non-saturated steps to <1e-7).
2. Builds a strictly held-out validation learner-state query bank from existing D17/D18
   checkpoints on the 8 validation ICs (for Part A common-state decomposition & Part D offline eval;
   NEVER used for training or checkpoint selection).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.residuals import evaluate_slip_goal, measure_errors
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import select_restart_panel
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
from experiments.precision.d18_slip_dagger.build_train_bank import BANK_PATH
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    check_local_slip_domain,
    make_slip_goal,
    restore_d18_ic,
)
from experiments.precision.d18_slip_dagger.models_d18 import (
    D18ClosedLoopPolicy,
    load_d18_checkpoint,
)
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D17_DATASET_DIR,
    D17_OUT,
    D18_CKPT_DIR,
    D18_DATASET_DIR,
    D19_DATASET_DIR,
    MAX_SLIP_STEPS,
    RHO,
    SEEDS,
    SLIP_SUBMODE_ID,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
from models.m111_checkpoint import load_m111_book


def _group_dagger_rollouts(windows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    rollouts: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for w in windows:
        if cur and (
            w["traj_id"] != cur[-1]["traj_id"]
            or w["condition"] != cur[-1]["condition"]
            or int(w["round_id"]) != int(cur[-1]["round_id"])
            or int(w["sup_start"]) != int(cur[-1]["sup_end"])
        ):
            rollouts.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        rollouts.append(cur)
    return rollouts


def build_enriched_d18_dagger_datasets() -> dict[str, Any]:
    """Attach exact raw expert grip targets & physical state tags to existing D18 no-memory DAgger windows."""
    D19_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    ep_clean_map = {e["traj_id"]: e for e in clean_b["episodes"]["train"]}
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    pm = np.asarray(norm_stats["phys_mean"], dtype=np.float64)
    ps = np.asarray(norm_stats["phys_std"], dtype=np.float64)
    book, _, _ = load_m111_book()
    book = np.asarray(book, dtype=np.float32)

    bank = pickle.loads(BANK_PATH.read_bytes())
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    summary: dict[str, Any] = {}
    for sd in SEEDS:
        src = D18_DATASET_DIR / f"dagger_windows_armB_seed{sd}.pt"
        dw = torch.load(src, weights_only=False)
        rollouts = _group_dagger_rollouts(dw)

        enriched_windows: list[dict[str, Any]] = []
        non_sat_diffs: list[float] = []
        sat_biases: list[float] = []
        n_total_sup = 0

        for ro in rollouts:
            tid = ro[0]["traj_id"]
            cond = ro[0]["condition"]
            r_it = bank[tid]["restarts"][cond]
            tr = int(r_it["t_restart"])
            ep_c = ep_clean_map[tid]

            restore_d18_ic(env, r_it["cap"], tid, defaults)
            dl = LocalSlipDualLoop()
            dl.restore(r_it["dl_snap"])

            # Collect rollout's supervised sequences in time order
            enh = np.concatenate([np.asarray(w["enh_obs"])[np.asarray(w["loss_mask"], bool)] for w in ro], axis=0)
            prev = np.concatenate([np.asarray(w["prev_actions"])[np.asarray(w["loss_mask"], bool)] for w in ro], axis=0)
            tok = np.concatenate([np.asarray(w["tokens"])[np.asarray(w["loss_mask"], bool)] for w in ro], axis=0)
            res = np.concatenate([np.asarray(w["residuals"])[np.asarray(w["loss_mask"], bool)] for w in ro], axis=0)
            rp = enh * ps + pm

            L = len(tok)
            raw_a6_ro = np.zeros(L, dtype=np.float32)
            stick_ro = np.zeros(L, dtype=np.int32)
            fn_ro = np.zeros(L, dtype=np.float32)
            va_ro = np.zeros(L, dtype=np.float32)
            dz_ro = np.zeros(L, dtype=np.float32)

            for k in range(L):
                if k == 0:
                    st = sample_state(env.sim)
                else:
                    fn_tot = float(rp[k, 2] + rp[k, 3])
                    vr = (rp[k, 10:13] / 1000.0).tolist()
                    st = {
                        "fn_tot": fn_tot,
                        "v_rel_h": vr,
                        "v_x": vr[0],
                        "v_y": vr[1],
                        "v_z": vr[2],
                        "bilateral": True,
                    }
                stick_ro[k] = int(dl.ctl.slip.stick_count)
                fn_ro[k] = float(rp[k, 2] + rp[k, 3])
                va_ro[k] = float(rp[k, 12])
                dz_ro[k] = float(rp[k, 15])

                prop = dl.tx.propose(st)
                a_raw6 = float(prop.meta["a"])
                a_rec6 = float(book[tok[k], 6] + res[k, 6])
                raw_a6_ro[k] = a_raw6
                n_total_sup += 1
                if abs(float(res[k, 6])) < 0.449:
                    non_sat_diffs.append(abs(a_raw6 - a_rec6))
                else:
                    sat_biases.append(a_rec6 - a_raw6)

                a_exe6 = float(prev[k + 1, 6]) if k + 1 < L else a_raw6
                dl.commit_executed(prop, np.array([0, 0, 0, 0, 0, 0, a_exe6], dtype=np.float32))

            # Map rollout raw_a6_ro back onto each window cleanly
            pref_keep = min(tr, CTX - 1)
            p0 = tr - pref_keep
            pref_len = tr - p0
            full_raw6 = np.concatenate([ep_c["raw_actions"][p0:tr, 6], raw_a6_ro], axis=0).astype(np.float32)
            full_stick = np.concatenate([np.zeros(pref_len, dtype=np.int32), stick_ro], axis=0)
            full_fn = np.concatenate([ep_c["raw_phys"][p0:tr, 2] + ep_c["raw_phys"][p0:tr, 3], fn_ro], axis=0).astype(np.float32)
            full_va = np.concatenate([ep_c["raw_phys"][p0:tr, 12], va_ro], axis=0).astype(np.float32)
            full_dz = np.concatenate([ep_c["raw_phys"][p0:tr, 15], dz_ro], axis=0).astype(np.float32)

            for w in ro:
                c0 = int(w["ctx_start"])
                s1 = int(w["sup_end"])
                w_new = dict(w)
                w_new["raw_a6"] = full_raw6[c0:s1].copy()
                w_new["stick_count"] = full_stick[c0:s1].copy()
                w_new["fn_tot"] = full_fn[c0:s1].copy()
                w_new["v_along_mm_s"] = full_va[c0:s1].copy()
                w_new["dz_mm"] = full_dz[c0:s1].copy()
                # Verify alignment on supervised slice
                m = np.asarray(w_new["loss_mask"], dtype=bool)
                assert len(w_new["raw_a6"]) == int(w_new["n_window_steps"])
                recon_g = book[np.asarray(w_new["tokens"])[m], 6] + np.asarray(w_new["residuals"])[m, 6]
                nonsat_m = np.abs(np.asarray(w_new["residuals"])[m, 6]) < 0.449
                if np.any(nonsat_m):
                    assert float(np.max(np.abs(w_new["raw_a6"][m][nonsat_m] - recon_g[nonsat_m]))) < 1e-5
                enriched_windows.append(w_new)

        out_p = D19_DATASET_DIR / f"d19_dagger_armB_seed{sd}.pt"
        torch.save(enriched_windows, out_p)
        summary[str(sd)] = {
            "n_windows": len(enriched_windows),
            "n_rollouts": len(rollouts),
            "n_sup_steps": n_total_sup,
            "non_sat_max_diff": float(max(non_sat_diffs)) if non_sat_diffs else 0.0,
            "non_sat_mean_diff": float(np.mean(non_sat_diffs)) if non_sat_diffs else 0.0,
            "n_sat": len(sat_biases),
            "sat_frac": float(len(sat_biases) / max(1, n_total_sup)),
            "sat_mean_bias_recon_minus_raw": float(np.mean(sat_biases)) if sat_biases else 0.0,
        }
        print(
            f"[D19 DAgger enrich seed={sd}] n_sup={n_total_sup} non_sat_max_diff={summary[str(sd)]['non_sat_max_diff']:.2e} "
            f"n_sat={len(sat_biases)} ({summary[str(sd)]['sat_frac']*100:.2f}%) sat_bias={summary[str(sd)]['sat_mean_bias_recon_minus_raw']:+.4f}",
            flush=True,
        )
    return summary


def build_heldout_val_learner_bank() -> dict[str, Any]:
    """Build strictly held-out validation learner-state query bank from existing D17/D18 policies.

    Used ONLY for Part A common-state decomposition & Part D offline evaluation.
    Never used for training or checkpoint selection.
    """
    D19_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_val_map = {e["traj_id"]: e for e in clean_b["episodes"]["val"]}
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, dtype=np.float32)
    codec = M111Codec.load(rho=RHO)

    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    val_cache = {it["traj_id"]: _load_val_episode_data(it, norm_stats) for it in panel}
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    dev = torch.device("cpu")

    cm17 = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))

    sources: list[tuple[str, int, Any]] = []
    for sd in (20, 21):
        ck17 = Path(next(r["snapshots"]["1600"] for r in cm17["runs"] if r["arm"] == "A" and int(r["seed"]) == sd))
        mdl17, _, _ = load_d17_checkpoint(ck17, device=dev, arm_override="A")
        sources.append(("D17_ArmA", sd, ("d17", mdl17)))
        for d18_arm, lbl in (("A", "ArmA_SFT_NoMem"), ("B", "ArmB_DAgger_NoMem")):
            ck18 = D18_CKPT_DIR / f"seed_{sd}" / f"{lbl}_round2_upd2400.pt"
            mdl18, _, _ = load_d18_checkpoint(ck18, device=dev, arm_override=d18_arm)
            sources.append((f"D18_{lbl}", sd, ("d18", mdl18)))

    records: list[dict[str, Any]] = []
    for src_name, sd, (kind, mdl) in sources:
        for it in panel:
            tid = it["traj_id"]
            z, caps = val_cache[tid]
            ev = clean_val_map[tid]
            tr = int(it["t_restart"])
            cap = caps[tr]
            restore_d18_ic(env, cap, tid, defaults)
            s0 = sample_state(env.sim)
            dl = LocalSlipDualLoop()
            dl.reset_entry(s0["fn_tot"])

            if kind == "d17":
                pol = D17ClosedLoopPolicy(mdl, "A", book, dev, max_pos=CTX)
                pol.prefill(z["observations"][:tr], z["prev_actions"][:tr], z["enh_obs"][:tr], z["ref_obs"][:tr], z["submode_ids"][:tr])
            else:
                pol = D18ClosedLoopPolicy(mdl, book, dev, max_pos=CTX)
                pol.prefill(ev["observations"][:tr], ev["prev_actions"][:tr], ev["enh_obs"][:tr], ev["ref_obs"][:tr], ev["mem_obs"][:tr], ev["submode_ids"][:tr])

            cur_ref = np.asarray(z["raw_ref"][tr], np.float32)
            z_ref = float(cur_ref[1])
            tol = float(it["slip_axis_tol_mm"])
            dx_entry = float(z["raw_phys"][tr, 13])
            goal = make_slip_goal(tol)
            prev = np.asarray(z["prev_actions"][tr], np.float32).copy()

            # Store full rollout prefix+steps so models evaluate with exact CTX=160 histories
            pref_keep = min(tr, CTX - 1)
            p0 = tr - pref_keep
            obs_seq = [ev["observations"][p0:tr]]
            prev_seq = [ev["prev_actions"][p0:tr]]
            enh_seq = [ev["enh_obs"][p0:tr]]
            ref_seq = [ev["ref_obs"][p0:tr]]
            sub_seq = [ev["submode_ids"][p0:tr]]

            obs_r, prev_r, enh_r, ref_r, sub_r = [], [], [], [], []
            raw_exp_r, m111_enc_r, tok_r, res_r = [], [], [], []
            fn_r, va_r, dz_r, stick_r, bil_r = [], [], [], [], []
            exp_prev_r = []

            for k in range(MAX_SLIP_STEPS):
                st = sample_state(env.sim)
                dom = check_local_slip_domain(
                    env.sim, st, goal, dx_entry=dx_entry, step_from_entry=k, max_steps=MAX_SLIP_STEPS, require_bilateral=(k > 0)
                )
                if not dom.valid_for_query:
                    break

                if k == 0:
                    _ = observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist)
                    obs_k = np.asarray(z["observations"][tr], np.float32)
                else:
                    obs_k = np.asarray(
                        observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                        np.float32,
                    )
                rp_k = np.asarray(z["raw_phys"][tr], np.float32) if k == 0 else extract_raw_phys(env.sim)
                enh_k = normalize_phys(rp_k, norm_stats)
                ref_k = normalize_ref(cur_ref, norm_stats)

                prop, a_exp_raw = dl.propose_local_expert(env.sim, st, z_ref)
                ed = codec.encode_decode(a_exp_raw)

                if kind == "d17":
                    _, _, a_stu = pol.step(obs_k, prev, enh_k, ref_k, SLIP_SUBMODE_ID)
                else:
                    _, _, a_stu = pol.step(obs_k, prev, enh_k, ref_k, np.zeros(6, np.float32), SLIP_SUBMODE_ID)

                obs_r.append(obs_k)
                prev_r.append(prev.copy())
                enh_r.append(enh_k)
                ref_r.append(ref_k)
                sub_r.append(SLIP_SUBMODE_ID)
                raw_exp_r.append(a_exp_raw.copy())
                m111_enc_r.append(np.asarray(ed["recon"], np.float32))
                tok_r.append(int(ed["token"]))
                res_r.append(np.asarray(ed["residual"], np.float32))
                fn_r.append(float(st["fn_tot"]))
                va_r.append(float(rp_k[12]))
                dz_r.append(float(rp_k[15]))
                stick_r.append(int(dl.ctl.slip.stick_count))
                bil_r.append(bool(st["bilateral"]))
                # Counterfactual oracle previous action at step k (if expert had acted at k-1)
                exp_prev_r.append(prev.copy() if k == 0 else raw_exp_r[-2].copy())

                step_legal(env.sim, a_stu)
                env._prev = a_stu.copy()
                prev = a_stu.copy()
                dl.commit_executed(prop, a_stu)

            if len(obs_r) > 0:
                obs_full = np.concatenate([obs_seq[0], np.stack(obs_r)], axis=0).astype(np.float32)
                prev_full = np.concatenate([prev_seq[0], np.stack(prev_r)], axis=0).astype(np.float32)
                enh_full = np.concatenate([enh_seq[0], np.stack(enh_r)], axis=0).astype(np.float32)
                ref_full = np.concatenate([ref_seq[0], np.stack(ref_r)], axis=0).astype(np.float32)
                sub_full = np.concatenate([sub_seq[0], np.asarray(sub_r, np.int64)], axis=0)
                exp_prev_full = np.concatenate([prev_seq[0], np.stack(exp_prev_r)], axis=0).astype(np.float32)

                records.append(
                    {
                        "source": f"{src_name}_s{sd}",
                        "traj_id": tid,
                        "donor_id": it["donor_id"],
                        "t_restart": tr,
                        "pref_len": int(tr - p0),
                        "n_queries": int(len(obs_r)),
                        "observations": obs_full,
                        "prev_actions": prev_full,
                        "oracle_prev_actions": exp_prev_full,
                        "enh_obs": enh_full,
                        "ref_obs": ref_full,
                        "submode_ids": sub_full,
                        "raw_actions": np.stack(raw_exp_r).astype(np.float32),
                        "recon_actions": np.stack(m111_enc_r).astype(np.float32),
                        "tokens": np.asarray(tok_r, np.int64),
                        "residuals": np.stack(res_r).astype(np.float32),
                        "fn_tot": np.asarray(fn_r, np.float32),
                        "v_along_mm_s": np.asarray(va_r, np.float32),
                        "dz_mm": np.asarray(dz_r, np.float32),
                        "stick_count": np.asarray(stick_r, np.int32),
                        "bilateral": np.asarray(bil_r, dtype=bool),
                    }
                )

    out_path = D19_DATASET_DIR / "val_learner_query_bank.pt"
    torch.save({"records": records}, out_path)
    tot_q = sum(r["n_queries"] for r in records)
    print(f"[D19 Val Learner Bank] saved {len(records)} rollouts, {tot_q} held-out val queries -> {out_path}", flush=True)
    return {"n_rollouts": len(records), "n_queries": int(tot_q), "path": str(out_path)}


if __name__ == "__main__":
    s1 = build_enriched_d18_dagger_datasets()
    s2 = build_heldout_val_learner_bank()
    print("DATASET BUILD DONE:", json.dumps({"dagger_enrich": s1, "val_bank": s2}, indent=2))
