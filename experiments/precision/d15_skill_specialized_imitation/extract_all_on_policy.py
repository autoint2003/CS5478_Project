"""Extract rollback-free on-policy expert episodes for D15 (train + val only).

Preserves exact D2 donor-disjoint train (52) and val (9) splits.
Does NOT touch test (14) or sealed P64.
Supports clean OS-level sharding (--shard idx total) to avoid multiprocessing spawn deadlocks.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d2_d_only_imitation_setup.record_expert import traj_stem_hash
from experiments.precision.d15_skill_specialized_imitation.io_util import write_json
from experiments.precision.d15_skill_specialized_imitation.on_policy_recorder import (
    record_on_policy_episode,
)
from experiments.precision.d15_skill_specialized_imitation.paths import (
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    ROOT,
)
from models.m111_checkpoint import HANDOFF

_WORKER_ENV = None
_WORKER_CODEC = None


def _get_worker_ctx():
    global _WORKER_ENV, _WORKER_CODEC
    if _WORKER_ENV is None:
        from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env

        _WORKER_ENV = make_env()
    if _WORKER_CODEC is None:
        _WORKER_CODEC = M111Codec.load(rho=RHO)
        assert abs(float(np.max(_WORKER_CODEC.rho)) - RHO) < 1e-6
    return _WORKER_ENV, _WORKER_CODEC


def _process_one(task: dict[str, Any]) -> dict[str, Any]:
    env, codec = _get_worker_ctx()
    traj_id = task["traj_id"]
    stem = traj_stem_hash(traj_id)
    ep_dir = OUT / "episodes"
    npz_path = ep_dir / "npz" / f"{stem}.npz"
    meta_path = ep_dir / "meta" / f"{stem}.json"
    cap_path = ep_dir / "val_captures" / f"{stem}.pkl"

    if npz_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if task["split"] != "val" or cap_path.is_file():
            return meta

    blob = pickle.loads(Path(task["pkl_path"]).read_bytes())
    ep = record_on_policy_episode(
        env=env,
        traj_id=traj_id,
        blob=blob,
        family=task["family"],
        donor_id=task["donor_id"],
        split=task["split"],
        verify_replay=(task["split"] == "val"),
        save_captures=(task["split"] == "val"),
        capture_stride=10,
    )

    n = len(ep.steps)
    obs = np.stack([s.obs for s in ep.steps]).astype(np.float32)
    prev = np.stack([s.prev_action for s in ep.steps]).astype(np.float32)
    raw = np.stack([s.raw_action for s in ep.steps]).astype(np.float32)

    tokens_m = np.empty(n, dtype=np.int64)
    resids_m = np.empty((n, 7), dtype=np.float32)
    recon_m = np.empty((n, 7), dtype=np.float32)
    wlinf_m = np.empty(n, dtype=np.float32)
    linf_m = np.empty(n, dtype=np.float32)
    outside_m = np.empty(n, dtype=np.bool_)
    for i in range(n):
        enc = codec.encode_decode(raw[i])
        tokens_m[i] = enc["token"]
        resids_m[i] = enc["residual"]
        recon_m[i] = enc["recon"]
        wlinf_m[i] = enc["wlinf"]
        linf_m[i] = enc["linf"]
        outside_m[i] = enc["outside_all_balls"]

    skills = np.asarray([s.skill for s in ep.steps], dtype=object)
    subphases = np.asarray([s.subphase for s in ep.steps], dtype=object)
    fb_ctrls = np.asarray([s.feedback_ctrl for s in ep.steps], dtype=object)

    e_signed = np.asarray([s.pre_phys["e_signed_mm"] for s in ep.steps], dtype=np.float32)
    e_pos = np.asarray([s.pre_phys["e_pos_mm"] for s in ep.steps], dtype=np.float32)
    dtheta = np.asarray([s.pre_phys["dtheta_deg"] for s in ep.steps], dtype=np.float32)
    alpha_up = np.asarray([s.pre_phys["alpha_up_deg"] for s in ep.steps], dtype=np.float32)
    bilateral = np.asarray([s.pre_phys["bilateral"] for s in ep.steps], dtype=np.bool_)
    fn_L = np.asarray([s.pre_phys["fn_L"] for s in ep.steps], dtype=np.float32)
    fn_R = np.asarray([s.pre_phys["fn_R"] for s in ep.steps], dtype=np.float32)
    fn_tot = np.asarray([s.pre_phys["fn_tot"] for s in ep.steps], dtype=np.float32)
    v_rel = np.asarray([s.pre_phys["v_rel_norm"] for s in ep.steps], dtype=np.float32)
    w_rel = np.asarray([s.pre_phys["w_rel_norm"] for s in ep.steps], dtype=np.float32)
    obj_z = np.asarray([s.pre_phys["obj_z"] for s in ep.steps], dtype=np.float32)
    contact_mode = np.asarray([s.pre_phys["contact_mode"] for s in ep.steps], dtype=object)
    support_side = np.asarray([str(s.pre_phys["support_side"] or "") for s in ep.steps], dtype=object)
    fn_z_L = np.asarray([s.pre_phys["Fn_z_L"] for s in ep.steps], dtype=np.float32)
    fn_z_R = np.asarray([s.pre_phys["Fn_z_R"] for s in ep.steps], dtype=np.float32)

    fsm_cases = np.asarray([str(s.fsm_diag.get("fsm_case") or "") for s in ep.steps], dtype=object)
    has_s1 = np.asarray([bool(s.fsm_diag.get("has_s1_state", False)) for s in ep.steps], dtype=np.bool_)
    done_dtheta = np.asarray([bool(s.fsm_diag.get("done_dtheta", False)) for s in ep.steps], dtype=np.bool_)
    done_dx = np.asarray([bool(s.fsm_diag.get("done_dx", False)) for s in ep.steps], dtype=np.bool_)
    done_dz = np.asarray([bool(s.fsm_diag.get("done_dz", False)) for s in ep.steps], dtype=np.bool_)

    skill_entry = np.zeros(n, dtype=np.bool_)
    skill_exit = np.zeros(n, dtype=np.bool_)
    segments: list[dict[str, Any]] = []
    if n > 0:
        seg_start = 0
        for i in range(1, n):
            if skills[i] != skills[i - 1]:
                skill_entry[seg_start] = True
                skill_exit[i - 1] = True
                segments.append(
                    {
                        "seg_idx": len(segments),
                        "skill": str(skills[seg_start]),
                        "start": int(seg_start),
                        "end": int(i),
                        "length": int(i - seg_start),
                        "next_skill": str(skills[i]),
                        "subphases": sorted(set(str(x) for x in subphases[seg_start:i])),
                    }
                )
                seg_start = i
        skill_entry[seg_start] = True
        skill_exit[n - 1] = True
        segments.append(
            {
                "seg_idx": len(segments),
                "skill": str(skills[seg_start]),
                "start": int(seg_start),
                "end": int(n),
                "length": int(n - seg_start),
                "next_skill": "TERMINAL_HANDOFF" if ep.success_new else f"TERMINAL_{ep.status}",
                "subphases": sorted(set(str(x) for x in subphases[seg_start:n])),
            }
        )

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        observations=obs,
        prev_actions=prev,
        raw_actions=raw,
        tokens=tokens_m,
        residuals=resids_m,
        recon_actions=recon_m,
        wlinf=wlinf_m,
        linf=linf_m,
        outside_all_balls=outside_m,
        skills=skills,
        subphases=subphases,
        feedback_ctrls=fb_ctrls,
        skill_entry=skill_entry,
        skill_exit=skill_exit,
        e_signed_mm=e_signed,
        e_pos_mm=e_pos,
        dtheta_deg=dtheta,
        alpha_up_deg=alpha_up,
        bilateral=bilateral,
        fn_L=fn_L,
        fn_R=fn_R,
        fn_tot=fn_tot,
        v_rel_norm=v_rel,
        w_rel_norm=w_rel,
        obj_z=obj_z,
        contact_mode=contact_mode,
        support_side=support_side,
        Fn_z_L=fn_z_L,
        Fn_z_R=fn_z_R,
        fsm_cases=fsm_cases,
        has_s1_state=has_s1,
        done_dtheta=done_dtheta,
        done_dx=done_dx,
        done_dz=done_dz,
        terminal_obs=ep.terminal_obs.astype(np.float32),
        terminal_prev_action=ep.terminal_prev_action.astype(np.float32),
        terminal_handoff_id=np.int64(HANDOFF),
    )

    if task["split"] == "val" and ep.saved_captures:
        cap_path.parent.mkdir(parents=True, exist_ok=True)
        cap_payload = {
            "traj_id": traj_id,
            "pkl_path": task["pkl_path"],
            "captures": ep.saved_captures,
        }
        cap_path.write_bytes(pickle.dumps(cap_payload))

    meta = {
        "traj_id": traj_id,
        "stem": stem,
        "family": ep.family,
        "donor_id": ep.donor_id,
        "split": ep.split,
        "pkl_path": task["pkl_path"],
        "npz_relpath": str(npz_path.relative_to(OUT)).replace("\\", "/"),
        "val_captures_relpath": (
            str(cap_path.relative_to(OUT)).replace("\\", "/")
            if (task["split"] == "val" and ep.saved_captures)
            else None
        ),
        "status": ep.status,
        "success_new": bool(ep.success_new),
        "success_12s": bool(ep.success_12s),
        "failures": ep.failures,
        "n_steps": n,
        "n_result_actions": ep.n_result_actions,
        "n_total_step_legal_calls": ep.n_total_step_legal_calls,
        "n_rolled_back_calls": ep.n_rolled_back_calls,
        "rollback_by_caller": ep.rollback_by_caller,
        "unknown_restore_count": ep.unknown_restore_count,
        "replay_verified": ep.replay_verified,
        "replay_max_qpos_diff": ep.replay_max_qpos_diff,
        "replay_max_obs_diff": ep.replay_max_obs_diff,
        "elapsed_sec": ep.elapsed_sec,
        "skill_counts": dict(Counter(str(x) for x in skills)),
        "subphase_counts": dict(Counter(str(x) for x in subphases)),
        "feedback_ctrl_counts": dict(Counter(str(x) for x in fb_ctrls)),
        "segments": segments,
        "outside_ball_frac": float(np.mean(outside_m)) if n else 0.0,
        "mean_wlinf": float(np.mean(wlinf_m)) if n else 0.0,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if meta["n_steps"] != task["d2_n_result_actions"]:
        print(
            f"  [WARN] {traj_id}: clean n_steps={meta['n_steps']} != d2 n_result_actions={task['d2_n_result_actions']}",
            flush=True,
        )
    return meta


def _load_tasks() -> list[dict[str, Any]]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    cands = json.loads((D2_OUT / "CORPUS_CANDIDATES.json").read_text(encoding="utf-8"))["ics"]
    pkl_map = {c["traj_id"]: c["path"] for c in cands}
    tasks = []
    for r in man["trajectories"]:
        if r["split"] not in ("train", "val"):
            continue
        tasks.append(
            {
                "traj_id": r["traj_id"],
                "family": r["family"],
                "donor_id": r["donor_id"],
                "split": r["split"],
                "pkl_path": pkl_map[r["traj_id"]],
                "d2_n_result_actions": int(r["n_result_actions"]),
            }
        )
    return tasks


def aggregate(tasks: list[dict[str, Any]], wall_sec: float) -> None:
    ep_dir = OUT / "episodes"
    results = []
    for t in tasks:
        stem = traj_stem_hash(t["traj_id"])
        meta_path = ep_dir / "meta" / f"{stem}.json"
        if not meta_path.is_file():
            raise RuntimeError(f"Missing meta for {t['traj_id']}")
        results.append(json.loads(meta_path.read_text(encoding="utf-8")))

    by_split: dict[str, Any] = {}
    for sp in ("train", "val"):
        rows = [m for m in results if m["split"] == sp]
        sk_steps: Counter = Counter()
        sk_eps: Counter = Counter()
        sk_segs: Counter = Counter()
        sk_donors: defaultdict[str, set[str]] = defaultdict(set)
        sub_steps: Counter = Counter()
        fb_steps: Counter = Counter()
        trans: Counter = Counter()
        for m in rows:
            for sk, c in m["skill_counts"].items():
                sk_steps[sk] += c
                sk_eps[sk] += 1
                sk_donors[sk].add(m["donor_id"])
            for seg in m["segments"]:
                sk_segs[seg["skill"]] += 1
                trans[(seg["skill"], seg["next_skill"])] += 1
            for sub, c in m["subphase_counts"].items():
                sub_steps[sub] += c
            for fb, c in m["feedback_ctrl_counts"].items():
                fb_steps[fb] += c
        by_split[sp] = {
            "n_episodes": len(rows),
            "n_donors": len({m["donor_id"] for m in rows}),
            "total_motion_steps": sum(m["n_steps"] for m in rows),
            "total_d2_step_legal_calls": sum(m["n_total_step_legal_calls"] for m in rows),
            "total_rolled_back_calls": sum(m["n_rolled_back_calls"] for m in rows),
            "all_success_new": all(m["success_new"] for m in rows),
            "skill_steps": dict(sk_steps),
            "skill_episodes": dict(sk_eps),
            "skill_segments": dict(sk_segs),
            "skill_donors": {k: sorted(v) for k, v in sk_donors.items()},
            "skill_donor_counts": {k: len(v) for k, v in sk_donors.items()},
            "subphase_steps": dict(sub_steps),
            "feedback_ctrl_steps": dict(fb_steps),
            "transitions": {f"{a}->{b}": c for (a, b), c in trans.items()},
        }

    summary = {
        "total_wall_sec": wall_sec,
        "n_episodes": len(results),
        "by_split": by_split,
        "episodes": results,
    }
    write_json(OUT / "episodes" / "EXTRACTION_SUMMARY.json", summary)
    print(f"\n[D15 Extract] Done in {wall_sec:.1f}s.", flush=True)
    for sp in ("train", "val"):
        s = by_split[sp]
        print(
            f"=== {sp}: eps={s['n_episodes']} donors={s['n_donors']} "
            f"clean_steps={s['total_motion_steps']} d2_calls={s['total_d2_step_legal_calls']} "
            f"rolled_back={s['total_rolled_back_calls']} ===",
            flush=True,
        )
        print("  skill_steps:", s["skill_steps"], flush=True)
        print("  skill_donors:", s["skill_donor_counts"], flush=True)
        print("  subphases:", s["subphase_steps"], flush=True)
        print("  transitions:", s["transitions"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-idx", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=4)
    args = parser.parse_args()

    tasks = _load_tasks()
    t0 = time.time()

    if args.shard_idx is not None:
        my_tasks = [t for i, t in enumerate(tasks) if i % args.num_shards == args.shard_idx]
        print(f"[Shard {args.shard_idx}/{args.num_shards}] Running {len(my_tasks)} tasks", flush=True)
        for j, t in enumerate(my_tasks, 1):
            meta = _process_one(t)
            print(
                f"  [S{args.shard_idx} {j}/{len(my_tasks)}] {meta['split']:5s} {meta['family']:9s} "
                f"{meta['traj_id']} steps={meta['n_steps']} rb={meta['n_rolled_back_calls']} "
                f"skills={list(meta['skill_counts'].keys())} ({meta['elapsed_sec']:.1f}s)",
                flush=True,
            )
        return

    n_shards = max(1, int(args.num_shards))
    print(f"[D15 Extract] Launching {n_shards} independent OS worker processes for {len(tasks)} episodes...", flush=True)
    env_vars = os.environ.copy()
    env_vars["PYTHONPATH"] = str(ROOT)
    env_vars.pop("OMP_NUM_THREADS", None)
    env_vars.pop("MKL_NUM_THREADS", None)
    procs = []
    for k in range(n_shards):
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "experiments.precision.d15_skill_specialized_imitation.extract_all_on_policy",
            "--shard-idx",
            str(k),
            "--num-shards",
            str(n_shards),
        ]
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT), env=env_vars))

    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"Shard failure exit codes={codes}")

    aggregate(tasks, time.time() - t0)


if __name__ == "__main__":
    main()
