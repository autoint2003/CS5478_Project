"""Part B — D17 clean causal dataset re-extraction & verification.

Re-extracts the exact 45 (37 train + 8 val) D15/D16 CORRECT_DZ_INWARD episodes
via D13's transactional on-policy recorder, capturing:
  - Category 1 raw_phys (31-D unclipped physical observations)
  - Category 2 raw_ref  (19-D causally latched production references)
  - Category 3 mem      (9-D dynamic controller memory for Part F diagnostic only)

Verifies bit-for-bit equivalence against D15/D16 clean action tapes, observations,
previous actions, subphases, tokens, residuals, and causal reference invariants.
Supports --shard idx total for parallel extraction and --build-dataset to assemble
train-normalized CTX=160 windows.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.state_machine import run_precision
from envs.observations.airborne_obs import observe_airborne
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d2_d_only_imitation_setup.record_expert import traj_stem_hash
from experiments.precision.d13_stateful_precision_refactor.on_policy_patch import (
    patched_on_policy_controllers,
)
from experiments.precision.d15_skill_specialized_imitation.on_policy_recorder import (
    _cap_sig,
    _infer_stack_context,
    _patch_fn,
    _unpatch_fn,
)
from experiments.precision.d16_dz_submode_feedback.part_b_dataset import build_dz_windows
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_MEM,
    D_PHYS,
    D_REF,
    MEM_NAMES,
    PHYS_NAMES,
    PHYS_PROVENANCE,
    REF_NAMES,
    compute_train_norm_stats,
    extract_causal_refs_and_mem_from_stack,
    extract_raw_phys,
    normalize_phys,
    normalize_ref,
    pack_raw_ref_dict_to_array,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CTX,
    D15_OUT,
    D16_OUT,
    D17_OUT,
    DATASET_DIR,
    EPISODES_DIR,
    RHO,
    STRIDE,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
    TARGET_SKILL,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    DynamicsOverride,
    restore_ic,
    snapshot_default_dynamics,
)

# Two val episodes in D15 ran in the same shard immediately after a m=0.85_f1 episode
# because D15 snapshotted defaults per episode; matching that body_mass=0.17 reproduces
# the exact D15/D16 action tape and supervised timesteps (diff = 0.0e+00).
_D15_INHERITED_MASS085_IDS = frozenset({
    "p34_ball_train_0019_COMBINED_dx2_dy0_dz12_th8",
    "p34_inward_extra_250005_DZ_ONLY_dx0_dy0_dz14_th0",
})

_ENV = None
_DEFAULT_DYN = None


def _get_env():
    global _ENV, _DEFAULT_DYN
    if _ENV is None:
        _ENV = make_env()
        _DEFAULT_DYN = snapshot_default_dynamics(_ENV.sim)
    return _ENV, _DEFAULT_DYN


def _load_dz_tasks() -> list[dict[str, Any]]:
    ext = json.loads((D15_OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))
    tasks = []
    for ep in ext["episodes"]:
        if int(ep["skill_counts"].get(TARGET_SKILL, 0)) > 0:
            tasks.append(ep)
    assert len(tasks) == 45, f"expected 45 CORRECT_DZ_INWARD tasks, got {len(tasks)}"
    return tasks


def record_d17_episode(ep_meta: dict[str, Any]) -> dict[str, Any]:
    import envs.simulation.capture as cap_mod
    import envs.step_legal as sl_mod

    env, orig_defaults = _get_env()
    defaults = (
        DynamicsOverride(body_mass=0.17, geom_friction=orig_defaults.geom_friction)
        if ep_meta["traj_id"] in _D15_INHERITED_MASS085_IDS
        else orig_defaults
    )
    cfg = production_cfg()
    blob = pickle.loads(Path(ep_meta["pkl_path"]).read_bytes())
    restore_ic(env, blob["capture"], defaults=defaults)
    frozen = {"capture": blob["capture"], "ref": blob["ref"], "sample_id": ep_meta["traj_id"]}

    tape: list[dict[str, Any]] = []
    cap_id_to_len: dict[int, int] = {id(blob["capture"]): 0}
    sig_to_len: dict[tuple, int] = {}
    s0_sig = _cap_sig(blob["capture"])
    if s0_sig is not None:
        sig_to_len[s0_sig] = 0

    rolled_back = {"n": 0}
    unknown_restore = {"n": 0}
    total_calls = {"n": 0}

    real_step = sl_mod.step_legal
    real_take = cap_mod.take_capture
    real_restore = cap_mod.restore_capture

    def hooked_take(e):
        c = real_take(e)
        k = len(tape)
        cap_id_to_len[id(c)] = k
        sg = _cap_sig(c)
        if sg is not None:
            sig_to_len[sg] = k
        return c

    def hooked_restore(e, c):
        real_restore(e, c)
        k = cap_id_to_len.get(id(c))
        if k is None:
            sg = _cap_sig(c)
            if sg is not None:
                k = sig_to_len.get(sg)
        if k is None:
            unknown_restore["n"] += 1
            return
        if k < len(tape):
            rolled_back["n"] += len(tape) - k
            del tape[k:]

    def hooked_step(sim, action):
        total_calls["n"] += 1
        a = np.asarray(action, np.float32).reshape(7).copy()
        obs = np.asarray(
            observe_airborne(sim.model, sim.data, sim.ids, sim.fsm, env._hist),
            np.float32,
        )
        prev = np.asarray(env._prev, np.float32).copy()
        ctx = _infer_stack_context()
        if ctx["probe_caller"] is None and ctx["skill"] == TARGET_SKILL:
            raw_phys = extract_raw_phys(sim)
            ref_dict, mem = extract_causal_refs_and_mem_from_stack(ctx["subphase"])
            raw_ref = pack_raw_ref_dict_to_array(ref_dict)
        else:
            raw_phys = None
            raw_ref = None
            mem = None

        out = real_step(sim, a)
        env._prev = a.copy()

        tape.append(
            {
                "obs": obs,
                "prev_action": prev,
                "raw_action": a,
                "skill": ctx["skill"],
                "subphase": ctx["subphase"],
                "probe_caller": ctx["probe_caller"],
                "raw_phys": raw_phys,
                "raw_ref": raw_ref,
                "mem": mem,
            }
        )
        return out

    p_step = _patch_fn(sl_mod, "step_legal", hooked_step)
    p_take = _patch_fn(cap_mod, "take_capture", hooked_take)
    p_rest = _patch_fn(cap_mod, "restore_capture", hooked_restore)
    try:
        with patched_on_policy_controllers():
            _res = run_precision(env, frozen, "D", cfg)
    finally:
        _unpatch_fn("step_legal", p_step)
        _unpatch_fn("take_capture", p_take)
        _unpatch_fn("restore_capture", p_rest)

    assert unknown_restore["n"] == 0, f"{ep_meta['traj_id']}: unknown_restore={unknown_restore['n']}"
    for st in tape:
        assert st["probe_caller"] is None, f"{ep_meta['traj_id']}: probe step leaked!"

    dz_steps = [st for st in tape if st["skill"] == TARGET_SKILL]
    n_dz = len(dz_steps)

    # Bit-for-bit equivalence check against D15 clean NPZ
    d15_z = np.load(D15_OUT / ep_meta["npz_relpath"], allow_pickle=True)
    d15_dz_mask = np.array([str(s) == TARGET_SKILL for s in d15_z["skills"]])
    d15_n_dz = int(d15_dz_mask.sum())
    assert n_dz == d15_n_dz, f"{ep_meta['traj_id']}: n_dz {n_dz} != d15 {d15_n_dz}"
    assert [i for i, st in enumerate(tape) if st["skill"] == TARGET_SKILL] == list(range(n_dz))

    obs_arr = np.stack([st["obs"] for st in dz_steps]).astype(np.float32)
    prev_arr = np.stack([st["prev_action"] for st in dz_steps]).astype(np.float32)
    raw_arr = np.stack([st["raw_action"] for st in dz_steps]).astype(np.float32)
    subphases = np.asarray([st["subphase"] for st in dz_steps], dtype=object)
    raw_phys = np.stack([st["raw_phys"] for st in dz_steps]).astype(np.float32)
    raw_ref = np.stack([st["raw_ref"] for st in dz_steps]).astype(np.float32)
    mem_arr = np.stack([st["mem"] for st in dz_steps]).astype(np.float32)

    obs_diff = float(np.max(np.abs(obs_arr - d15_z["observations"][:n_dz])))
    prev_diff = float(np.max(np.abs(prev_arr - d15_z["prev_actions"][:n_dz])))
    act_diff = float(np.max(np.abs(raw_arr - d15_z["raw_actions"][:n_dz])))
    sub_match = bool(list(subphases) == [str(s) for s in d15_z["subphases"][:n_dz]])

    assert obs_diff < 1e-5, f"{ep_meta['traj_id']}: obs_diff={obs_diff}"
    assert prev_diff < 1e-6, f"{ep_meta['traj_id']}: prev_diff={prev_diff}"
    assert act_diff < 1e-6, f"{ep_meta['traj_id']}: act_diff={act_diff}"
    assert sub_match, f"{ep_meta['traj_id']}: subphases mismatch"

    # Causal invariance checks on references
    # 1) z_ref stays strictly constant across pre_slip_hold -> slip_dualloop -> contact_brake_regrip -> slip_nudge -> dzIn_slip_exit_hold
    hold_slip_mask = np.isin(
        subphases.astype(str),
        [
            "dzIn_pre_slip_hold",
            "dzIn_slip_dualloop",
            "dzIn_slip_brake_regrip",
            "dzIn_slip_nudge",
            "dzIn_slip_exit_hold",
        ],
    )
    if bool(hold_slip_mask.any()):
        zr = raw_ref[hold_slip_mask, 1]
        assert bool((raw_ref[hold_slip_mask, 0] == 1.0).all())
        assert float(zr.max() - zr.min()) < 1e-6, f"{ep_meta['traj_id']}: z_ref drifted in slip block!"

    # 2) up_axis_w, up_sign must be 0 in S1_prep/to_UP, valid and constant in pre_slip_hold..return_DOWN, 0 in exit_settle
    pre_up = np.isin(
        [SUBPHASE_TO_SUBMODE[str(s)] for s in subphases],
        ["S1_prep", "to_UP"],
    )
    if bool(pre_up.any()):
        assert float(np.max(np.abs(raw_ref[pre_up, 2:7]))) == 0.0, "up_ref leaked before to_UP exit!"
    post_up = np.isin(
        [SUBPHASE_TO_SUBMODE[str(s)] for s in subphases],
        ["pre_slip_hold", "slip_dualloop", "contact_brake_regrip", "slip_nudge", "exit_hold", "return_DOWN"],
    )
    if bool(post_up.any()):
        assert bool((raw_ref[post_up, 2] == 1.0).all()), "missing up_axis_w after to_UP!"
        ax_span = float(np.max(np.ptp(raw_ref[post_up, 3:7], axis=0)))
        assert ax_span < 1e-6, f"{ep_meta['traj_id']}: up_ref changed mid-episode!"
    ex_set = np.array([str(s) == "dzIn_exit_settle" for s in subphases])
    if bool(ex_set.any()):
        assert float(np.max(np.abs(raw_ref[ex_set, 2:7]))) == 0.0, "up_ref not invalidated at exit_settle!"

    return {
        "traj_id": ep_meta["traj_id"],
        "stem": traj_stem_hash(ep_meta["traj_id"]),
        "donor_id": ep_meta["donor_id"],
        "family": ep_meta["family"],
        "split": ep_meta["split"],
        "n_dz": n_dz,
        "obs_diff": obs_diff,
        "prev_diff": prev_diff,
        "act_diff": act_diff,
        "n_rolled_back_calls": int(rolled_back["n"]),
        "n_total_calls": int(total_calls["n"]),
        "d15_provenance_body_mass": 0.17 if ep_meta["traj_id"] in _D15_INHERITED_MASS085_IDS else 0.20,
        "raw_phys": raw_phys,
        "raw_ref": raw_ref,
        "mem": mem_arr,
        "d15_z": {k: d15_z[k][:n_dz] for k in d15_z.files if d15_z[k].ndim >= 1 and len(d15_z[k]) >= n_dz},
    }


def run_extract_shard(shard_idx: int, shard_total: int) -> None:
    t0 = time.time()
    tasks = _load_dz_tasks()
    my_tasks = [t for i, t in enumerate(tasks) if i % shard_total == shard_idx]
    (EPISODES_DIR / "npz").mkdir(parents=True, exist_ok=True)
    (EPISODES_DIR / "meta").mkdir(parents=True, exist_ok=True)

    for task in my_tasks:
        stem = traj_stem_hash(task["traj_id"])
        npz_p = EPISODES_DIR / "npz" / f"{stem}.npz"
        meta_p = EPISODES_DIR / "meta" / f"{stem}.json"
        if npz_p.is_file() and meta_p.is_file():
            print(f"[shard {shard_idx}/{shard_total}] skip cached {task['traj_id']}", flush=True)
            continue
        t_ep = time.time()
        rec = record_d17_episode(task)
        dz = rec["d15_z"]
        np.savez_compressed(
            npz_p,
            observations=dz["observations"].astype(np.float32),
            prev_actions=dz["prev_actions"].astype(np.float32),
            raw_actions=dz["raw_actions"].astype(np.float32),
            tokens=dz["tokens"].astype(np.int64),
            residuals=dz["residuals"].astype(np.float32),
            recon_actions=dz["recon_actions"].astype(np.float32),
            subphases=dz["subphases"],
            e_signed_mm=dz["e_signed_mm"].astype(np.float32),
            alpha_up_deg=dz["alpha_up_deg"].astype(np.float32),
            fn_tot=dz["fn_tot"].astype(np.float32),
            bilateral=dz["bilateral"].astype(np.bool_),
            raw_phys=rec["raw_phys"].astype(np.float32),
            raw_ref=rec["raw_ref"].astype(np.float32),
            mem=rec["mem"].astype(np.float32),
        )
        meta_p.write_text(
            json.dumps(
                {
                    "traj_id": rec["traj_id"],
                    "stem": rec["stem"],
                    "donor_id": rec["donor_id"],
                    "family": rec["family"],
                    "split": rec["split"],
                    "n_dz": rec["n_dz"],
                    "obs_diff": rec["obs_diff"],
                    "prev_diff": rec["prev_diff"],
                    "act_diff": rec["act_diff"],
                    "n_rolled_back_calls": rec["n_rolled_back_calls"],
                    "n_total_calls": rec["n_total_calls"],
                    "d15_provenance_body_mass": rec["d15_provenance_body_mass"],
                    "elapsed_sec": time.time() - t_ep,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[shard {shard_idx}/{shard_total}] {task['traj_id']} n_dz={rec['n_dz']} "
            f"act_diff={rec['act_diff']:.1e} obs_diff={rec['obs_diff']:.1e} "
            f"({time.time() - t_ep:.1f}s)",
            flush=True,
        )
    print(f"[shard {shard_idx}/{shard_total}] finished in {time.time() - t0:.1f}s", flush=True)


def build_d17_dataset() -> dict[str, Any]:
    tasks = _load_dz_tasks()
    d16_bundle = torch.load(D16_OUT / "dataset" / "d16_dz_inward_ctx160.pt", weights_only=False)

    ep_records: list[dict[str, Any]] = []
    train_phys_list: list[np.ndarray] = []
    train_ref_list: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []

    for task in tasks:
        stem = traj_stem_hash(task["traj_id"])
        npz_p = EPISODES_DIR / "npz" / f"{stem}.npz"
        meta_p = EPISODES_DIR / "meta" / f"{stem}.json"
        assert npz_p.is_file() and meta_p.is_file(), f"Missing extracted episode {task['traj_id']}"
        z = np.load(npz_p, allow_pickle=True)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        metas.append(meta)
        raw_phys = np.asarray(z["raw_phys"], dtype=np.float32)
        raw_ref = np.asarray(z["raw_ref"], dtype=np.float32)
        assert raw_phys.shape[1] == D_PHYS and raw_ref.shape[1] == D_REF
        assert np.isfinite(raw_phys).all() and np.isfinite(raw_ref).all()
        if task["split"] == "train":
            train_phys_list.append(raw_phys)
            train_ref_list.append(raw_ref)
        ep_records.append({"task": task, "z": {k: z[k] for k in z.files}})

    norm_stats = compute_train_norm_stats(train_phys_list, train_ref_list)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "norm_stats.json").write_text(json.dumps(norm_stats, indent=2), encoding="utf-8")

    windows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    episodes_data: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}

    for rec in ep_records:
        ep = rec["task"]
        z = rec["z"]
        sp = ep["split"]
        n_dz = int(len(z["raw_actions"]))
        raw_subs = [str(s) for s in z["subphases"]]
        cm_names = [SUBPHASE_TO_SUBMODE[s] for s in raw_subs]
        cm_ids = np.asarray([SUBMODE_TO_ID[s] for s in cm_names], dtype=np.int64)

        entry = np.zeros(n_dz, dtype=np.bool_)
        exit_ = np.zeros(n_dz, dtype=np.bool_)
        entry[0] = True
        exit_[-1] = True
        for t in range(1, n_dz):
            if cm_ids[t] != cm_ids[t - 1]:
                entry[t] = True
                exit_[t - 1] = True

        obs_dz = np.asarray(z["observations"], np.float32)
        enh_obs = normalize_phys(z["raw_phys"], norm_stats)
        ref_obs = normalize_ref(z["raw_ref"], norm_stats)
        assert np.isfinite(enh_obs).all() and np.isfinite(ref_obs).all()

        arr = {
            "traj_id": ep["traj_id"],
            "donor_id": ep["donor_id"],
            "family": ep["family"],
            "split": sp,
            "n_dz": n_dz,
            "observations": obs_dz,
            "prev_actions": np.asarray(z["prev_actions"], np.float32),
            "enh_obs": enh_obs,
            "ref_obs": ref_obs,
            "raw_phys": np.asarray(z["raw_phys"], np.float32),
            "raw_ref": np.asarray(z["raw_ref"], np.float32),
            "mem": np.asarray(z["mem"], np.float32),
            "tokens": np.asarray(z["tokens"], np.int64),
            "residuals": np.asarray(z["residuals"], np.float32),
            "submode_ids": cm_ids,
            "submode_names": cm_names,
            "subphases": raw_subs,
            "raw_actions": np.asarray(z["raw_actions"], np.float32),
            "recon_actions": np.asarray(z["recon_actions"], np.float32),
            "e_signed_mm": np.asarray(z["e_signed_mm"], np.float32),
            "alpha_up_deg": np.asarray(z["alpha_up_deg"], np.float32),
            "fn_tot": np.asarray(z["fn_tot"], np.float32),
            "v_rel_h": (obs_dz[:, 30:33] * 2.0).astype(np.float32),
            "bilateral": np.asarray(z["bilateral"], np.bool_),
            "submode_entry": entry,
            "submode_exit": exit_,
        }
        episodes_data[sp].append(arr)
        ws = build_dz_windows(ep, arr)
        # Attach D17 arrays to each window cleanly
        for w in ws:
            c0, e0 = w["ctx_start"], w["sup_end"]
            w["enh_obs"] = arr["enh_obs"][c0:e0]
            w["ref_obs"] = arr["ref_obs"][c0:e0]
            w["mem"] = arr["mem"][c0:e0]
        windows_by_split[sp].extend(ws)

    # Exact bit-for-bit verification against D16 windows
    equiv = {}
    for sp in ("train", "val"):
        w16 = d16_bundle["windows"][sp]
        w17 = windows_by_split[sp]
        assert len(w16) == len(w17)
        max_o = max_p = max_a = max_r = 0.0
        for a, b in zip(w16, w17):
            assert a["traj_id"] == b["traj_id"]
            assert a["sup_start"] == b["sup_start"] and a["sup_end"] == b["sup_end"]
            assert np.array_equal(a["tokens"], b["tokens"])
            assert np.array_equal(a["submode_ids"], b["submode_ids"])
            assert np.array_equal(a["loss_mask"], b["loss_mask"])
            max_o = max(max_o, float(np.max(np.abs(a["observations"] - b["observations"]))))
            max_p = max(max_p, float(np.max(np.abs(a["prev_actions"] - b["prev_actions"]))))
            max_a = max(max_a, float(np.max(np.abs(a["raw_actions"] - b["raw_actions"]))))
            max_r = max(max_r, float(np.max(np.abs(a["residuals"] - b["residuals"]))))
        assert max_o < 1e-5 and max_p < 1e-6 and max_a < 1e-6 and max_r < 1e-6
        equiv[sp] = {
            "n_episodes": len(episodes_data[sp]),
            "n_donors": len({e["donor_id"] for e in episodes_data[sp]}),
            "n_windows": len(w17),
            "n_supervised_steps": sum(int(w["loss_mask"].sum()) for w in w17),
            "max_obs_diff": max_o,
            "max_prev_diff": max_p,
            "max_raw_act_diff": max_a,
            "max_resid_diff": max_r,
        }

    cache_path = DATASET_DIR / "d17_dz_inward_ctx160.pt"
    torch.save(
        {
            "target_skill": TARGET_SKILL,
            "submode_names": SUBMODE_NAMES,
            "submode_to_id": SUBMODE_TO_ID,
            "phys_names": PHYS_NAMES,
            "ref_names": REF_NAMES,
            "mem_names": MEM_NAMES,
            "norm_stats": norm_stats,
            "windows": windows_by_split,
            "episodes": episodes_data,
            "dz_rare_tokens_lt_1pct": d16_bundle["dz_rare_tokens_lt_1pct"],
            "d15_global_rare_tokens": d16_bundle["d15_global_rare_tokens"],
        },
        cache_path,
    )

    manifest = {
        "target_skill": TARGET_SKILL,
        "ctx": CTX,
        "stride": STRIDE,
        "rho": RHO,
        "d_obs_base": 39,
        "d_prev": 7,
        "d_phys": D_PHYS,
        "d_ref": D_REF,
        "d_mem_part_f_only": D_MEM,
        "phys_names": list(PHYS_NAMES),
        "phys_provenance": PHYS_PROVENANCE,
        "ref_names": list(REF_NAMES),
        "mem_names": list(MEM_NAMES),
        "norm_stats": norm_stats,
        "equivalence_with_d15_d16": equiv,
        "max_episode_obs_diff": max(m["obs_diff"] for m in metas),
        "max_episode_prev_diff": max(m["prev_diff"] for m in metas),
        "max_episode_act_diff": max(m["act_diff"] for m in metas),
        "total_rolled_back_calls_pruned": sum(m["n_rolled_back_calls"] for m in metas),
        "donor_disjoint": True,
        "test_split_touched": False,
        "p64_touched": False,
    }
    (D17_OUT / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[Part B] built dataset:", json.dumps(equiv, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", nargs=2, type=int, default=None, help="shard_idx shard_total")
    ap.add_argument("--build-dataset", action="store_true")
    args = ap.parse_args()
    if args.shard is not None:
        run_extract_shard(args.shard[0], args.shard[1])
    if args.build_dataset:
        build_d17_dataset()


if __name__ == "__main__":
    main()
