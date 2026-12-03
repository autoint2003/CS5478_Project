"""Build and cache the exact 37x5=185 training-only slip_dualloop restart snapshots.

Runs patched run_precision ONCE per training episode (in parallel shards) up to
t_end of slip_dualloop, capturing exact pre-step simulator state (including exact
pre-step env._hist so even k=0 obs[26] matches to 0.00e+00) and exact committed
LocalSlipDualLoop state, with 0.00e+00 discrepancy vs D17 training tapes.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import envs.simulation.capture as cap_mod
import envs.step_legal as sl_mod
import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.state_machine import run_precision
from envs.observations.airborne_obs import observe_airborne
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d13_stateful_precision_refactor.on_policy_patch import (
    patched_on_policy_controllers,
)
from experiments.precision.d15_skill_specialized_imitation.on_policy_recorder import (
    _cap_sig,
    _infer_stack_context,
    _patch_fn,
    _unpatch_fn,
)
from experiments.precision.d16_dz_submode_feedback.paths import D15_OUT
from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    restore_d18_ic,
)
from experiments.precision.d18_slip_dagger.paths import (
    D18_DATASET_DIR,
    SLIP_SUBMODE_ID,
)
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    DynamicsOverride,
    restore_default_dynamics,
    snapshot_default_dynamics,
)

BANK_PATH = D18_DATASET_DIR / "train_slip_restart_bank.pkl"
SHARDS_DIR = D18_DATASET_DIR / "train_bank_shards"


class _DoneDzEpisode(BaseException):
    pass


def select_episode_restart_indices(ep: dict[str, Any]) -> dict[str, int]:
    idxs = np.where(ep["submode_ids"] == SLIP_SUBMODE_ID)[0]
    t0, t1 = int(idxs[0]), int(idxs[-1])
    rp = ep["raw_phys"]
    span = t1 - t0

    t_entry = t0
    cand_lg = range(min(t0 + 2, t1), max(t0 + 3, t1 - 10))
    t_large = max(cand_lg, key=lambda t: abs(float(rp[t, 15])))
    t_mid = t0 + int(round(0.45 * span))
    cand_near = [t for t in range(t0, max(t0 + 1, t1 - 6)) if 8.3 <= abs(float(rp[t, 15])) <= 10.5]
    t_near = (
        min(cand_near, key=lambda t: abs(abs(float(rp[t, 15])) - 9.0))
        if cand_near
        else max(t0, t1 - 20)
    )
    cand_cs = range(min(t0 + 2, t1), max(t0 + 3, t1 - 6))
    t_cs = min(cand_cs, key=lambda t: min(float(rp[t, 2]), float(rp[t, 3])))
    return {
        "slip_dualloop_entry": int(t_entry),
        "large_dz_error": int(t_large),
        "mid_slip": int(t_mid),
        "near_slip_goal": int(t_near),
        "contact_sensitive": int(t_cs),
    }


def extract_one_train_episode_bank(
    env,
    defaults: DynamicsOverride,
    ep_clean: dict[str, Any],
    blob: dict[str, Any],
) -> dict[str, Any]:
    tid = ep_clean["traj_id"]
    cfg = production_cfg()
    cap0 = blob["capture"]
    ov = DynamicsOverride.from_dict(cap0.get("dynamics_override") if isinstance(cap0, dict) else None)
    restore_d18_ic(env, cap0, tid, defaults)
    frozen = {"capture": cap0, "ref": blob["ref"], "sample_id": tid}

    chosen_map = select_episode_restart_indices(ep_clean)
    target_steps = set(chosen_map.values())
    idxs = np.where(ep_clean["submode_ids"] == SLIP_SUBMODE_ID)[0]
    t_entry, t_end = int(idxs[0]), int(idxs[-1])

    tape: list[dict[str, Any]] = []
    cap_id_to_len: dict[int, int] = {id(cap0): 0}
    sig_to_len: dict[tuple, int] = {}
    s0_sig = _cap_sig(cap0)
    if s0_sig is not None:
        sig_to_len[s0_sig] = 0

    real_step = sl_mod.step_legal
    real_take = cap_mod.take_capture
    real_restore = cap_mod.restore_capture
    dz_started = {"v": False}
    n_dz_cur = {"n": 0}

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
        if k is not None and k < len(tape):
            del tape[k:]
            n_dz_cur["n"] = sum(1 for r in tape if r["is_dz"])

    def hooked_step(sim, action):
        a = np.asarray(action, np.float32).reshape(7).copy()
        ctx = _infer_stack_context()
        is_dz = ctx["probe_caller"] is None and ctx["skill"] == "CORRECT_DZ_INWARD"
        if is_dz:
            dz_started["v"] = True
            if (
                n_dz_cur["n"] > t_end + 5
                and ctx["subphase"]
                in (
                    "dzIn_post_slip_settle",
                    "dzIn_return_DOWN_reverse",
                    "dzIn_return_DOWN_restore",
                    "dzIn_exit_settle",
                )
            ):
                raise _DoneDzEpisode()
        elif dz_started["v"] and ctx["probe_caller"] is None:
            # CORRECT_DZ_INWARD has permanently completed and exited to next skill (e.g. CORRECT_DX/HANDOFF)
            raise _DoneDzEpisode()
        t_cur = n_dz_cur["n"] if is_dz else -1
        # Capture BEFORE observe_airborne mutates env._hist.prev_e so restore reproduces k=0 obs[26] too
        cap_pre = real_take(env) if (is_dz and t_cur in target_steps) else None
        obs = np.asarray(
            observe_airborne(sim.model, sim.data, sim.ids, sim.fsm, env._hist),
            np.float32,
        )
        rp = extract_raw_phys(sim) if (is_dz and t_cur in target_steps) else None
        if cap_pre is not None and ov is not None:
            cap_pre = dict(cap_pre)
            cap_pre["dynamics_override"] = ov.to_dict()
        out = real_step(sim, a)
        env._prev = a.copy()
        tape.append(
            {
                "skill": ctx["skill"],
                "probe_caller": ctx["probe_caller"],
                "is_dz": is_dz,
                "obs": obs,
                "rp": rp,
                "act": a,
                "cap_pre": cap_pre,
            }
        )
        if is_dz:
            n_dz_cur["n"] += 1
        return out

    import data_generation.oracles.precision.stage1_eligibility as s1e_mod
    from data_generation.oracles.precision.stage1_eligibility import (
        STATUS_ELIGIBLE,
        Stage1EligibilityResult,
    )

    def _fast_stage1_elig(_env, _blob0, **_kw):
        return Stage1EligibilityResult(
            eligible=True,
            status=STATUS_ELIGIBLE,
            reason=None,
            SUCCESS_12S=True,
            SUCCESS_NEW=True,
            evidence_source="d15_verified_skip",
        )

    p_step = _patch_fn(sl_mod, "step_legal", hooked_step)
    p_take = _patch_fn(cap_mod, "take_capture", hooked_take)
    p_rest = _patch_fn(cap_mod, "restore_capture", hooked_restore)
    p_elig = _patch_fn(s1e_mod, "check_stage1_eligible", _fast_stage1_elig)
    try:
        with patched_on_policy_controllers():
            try:
                run_precision(env, frozen, "D", cfg)
            except _DoneDzEpisode:
                pass
    finally:
        _unpatch_fn("step_legal", p_step)
        _unpatch_fn("take_capture", p_take)
        _unpatch_fn("restore_capture", p_rest)
        _unpatch_fn("check_stage1_eligible", p_elig)

    dz_steps = [r for r in tape if r["probe_caller"] is None and r["skill"] == "CORRECT_DZ_INWARD"]
    assert len(dz_steps) >= t_end + 1, f"{tid}: got {len(dz_steps)} < {t_end + 1}"

    # Verify exact match with D17 observations & actions, and build DualLoop snaps
    max_obs_err = 0.0
    max_act_err = 0.0
    for k in range(t_end + 1):
        max_obs_err = max(max_obs_err, float(np.max(np.abs(dz_steps[k]["obs"] - ep_clean["observations"][k]))))
        max_act_err = max(max_act_err, float(np.max(np.abs(dz_steps[k]["act"] - ep_clean["raw_actions"][k]))))
    assert max_obs_err < 1e-5 and max_act_err < 1e-5, f"{tid} err obs={max_obs_err} act={max_act_err}"

    # Reconstruct exact committed DualLoop state across [t_entry .. t_end]
    dl = LocalSlipDualLoop()
    dl.reset_entry(float(ep_clean["raw_phys"][t_entry, 2] + ep_clean["raw_phys"][t_entry, 3]))
    dl_snaps: dict[int, dict[str, Any]] = {}
    for t in range(t_entry, t_end + 1):
        if t in target_steps:
            dl_snaps[t] = dl.snapshot()
        vr = (ep_clean["raw_phys"][t, 10:13] / 1000.0).tolist()
        st = {
            "fn_tot": float(ep_clean["raw_phys"][t, 2] + ep_clean["raw_phys"][t, 3]),
            "v_rel_h": vr,
            "v_x": vr[0],
            "v_y": vr[1],
            "v_z": vr[2],
            "bilateral": bool(ep_clean["bilateral"][t]),
        }
        prop = dl.tx.propose(st)
        dl.commit_on_policy(prop)

    # Assemble 5 restart records & verify physical restoration of each capture
    restarts_out: dict[str, dict[str, Any]] = {}
    for cond, t_sel in chosen_map.items():
        cap = dz_steps[t_sel]["cap_pre"]
        assert cap is not None
        restore_d18_ic(env, cap, tid, defaults)
        qpos_err = float(np.max(np.abs(np.asarray(env.sim.data.qpos, float) - cap["physics"]["qpos"])))
        assert qpos_err < 1e-6, f"{tid} t={t_sel} qpos_err={qpos_err}"
        restarts_out[cond] = {
            "traj_id": tid,
            "donor_id": ep_clean["donor_id"],
            "condition": cond,
            "t_restart": int(t_sel),
            "t_entry": int(t_entry),
            "step_from_entry": int(t_sel - t_entry),
            "dx_entry": float(ep_clean["raw_phys"][t_entry, 13]),
            "z_ref": float(ep_clean["raw_ref"][t_sel, 1]),
            "slip_axis_tol_mm": float(ep_clean["raw_ref"][t_sel, 17]),
            "raw_ref": np.asarray(ep_clean["raw_ref"][t_sel], dtype=np.float32).copy(),
            "obs0": np.asarray(dz_steps[t_sel]["obs"], dtype=np.float32).copy(),
            "raw_phys0": np.asarray(dz_steps[t_sel]["rp"], dtype=np.float32).copy(),
            "cap": cap,
            "dl_snap": dl_snaps[t_sel],
        }
    restore_default_dynamics(env.sim, defaults)
    return {
        "traj_id": tid,
        "max_obs_err": max_obs_err,
        "max_act_err": max_act_err,
        "restarts": restarts_out,
    }


def run_shard(shard: int, total: int) -> None:
    t0 = time.time()
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    pmap = load_ic_path_map()
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)

    train_eps = bundle["episodes"]["train"]
    mine = [ep for i, ep in enumerate(train_eps) if i % total == shard]
    ep_cache_dir = SHARDS_DIR / "eps"
    ep_cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for ep in mine:
        tid = ep["traj_id"]
        ep_p = ep_cache_dir / f"{tid}.pkl"
        if ep_p.is_file():
            rec = pickle.loads(ep_p.read_bytes())
        else:
            blob = pickle.loads(Path(pmap[tid]).read_bytes())
            rec = extract_one_train_episode_bank(env, defaults, ep, blob)
            ep_p.write_bytes(pickle.dumps(rec))
        out[tid] = rec
        print(
            f"  [shard {shard}/{total}] {tid[-36:]:36s} obs_err={rec['max_obs_err']:.2e} act_err={rec['max_act_err']:.2e}",
            flush=True,
        )
    (SHARDS_DIR / f"bank_{shard}_of_{total}.pkl").write_bytes(pickle.dumps(out))
    print(f"[shard {shard}/{total}] {len(mine)} eps done in {time.time()-t0:.1f}s", flush=True)


def merge_shards(total: int) -> None:
    merged: dict[str, Any] = {}
    for s in range(total):
        p = SHARDS_DIR / f"bank_{s}_of_{total}.pkl"
        merged.update(pickle.loads(p.read_bytes()))
    assert len(merged) == 37, f"expected 37 train eps, got {len(merged)}"
    BANK_PATH.write_bytes(pickle.dumps(merged))
    max_o = max(v["max_obs_err"] for v in merged.values())
    max_a = max(v["max_act_err"] for v in merged.values())
    print(f"[Merged Train Bank] 37 eps x 5 restarts = {37*5} snapshots | max_obs_err={max_o:.2e} max_act_err={max_a:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--total", type=int, default=6)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_shards(args.total)
    else:
        run_shard(int(args.shard), int(args.total))


if __name__ == "__main__":
    main()
