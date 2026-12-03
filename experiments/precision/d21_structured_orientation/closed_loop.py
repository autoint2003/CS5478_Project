"""D21 Part F: fp32 closed loop from exact physical snapshots + committed controller state + latched refs.

Each restart is continued until the production completion guard / budget of the *submode* (never cut at H=160);
H=40/80/160 diagnostics are prefixes of the same rollout. Global FSM is never advanced.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Callable

import numpy as np
import torch

from controllers.recovery.action_map import W_MAX
from envs.step_legal import step_legal
from experiments.precision.d18_slip_dagger.dualloop_local import restore_d18_snapshot
from experiments.precision.d21_structured_orientation.common import (
    ARMS,
    D21_CKPT,
    D21_TMP,
    SEEDS,
    load_ckpt,
    load_episode_list,
)
from experiments.precision.d21_structured_orientation.replay import replay_episode

ARMS_FOR = {"to_UP": ("ref",), "return_DOWN": ("ref", "noref")}
MAX_STEPS = 1100  # > production budget (900 rotation + pre-lift + settle)
IDX_W, IDX_ANG = slice(15, 18), 21


def make_rot_fn(model, arm: str) -> Callable[[dict], np.ndarray]:
    def fn(feats: dict) -> np.ndarray:
        x = np.concatenate([feats[k] for k in ARMS[arm]]).astype(np.float32)[None]
        # network predicts the normalised action a[3:6]; make_action() expects w_body in rad/s (divides by W_MAX)
        return np.clip(model.predict(x)[0], -1.0, 1.0) * float(W_MAX)

    return fn


def valid_goal(sim, submode: str, out: dict) -> bool:
    """Orientation-goal guard actually applied by correct_dz_inward after the primitive returns ok."""
    from data_generation.oracles.precision.mechanics.open_axis import gates

    g = gates(sim)
    if not out["ok"]:
        return False
    if submode == "to_UP":
        return bool(g["fingertips_up"] or g["alpha_up_deg"] <= 12.0)
    return bool(g["fingertips_down"] or g["alpha_up_deg"] >= 160.0)


def run_continuation(env, defaults, snap: dict, rot_fn, submode: str) -> dict[str, Any]:
    restore_d18_snapshot(env, snap["sim_snap"], snap["ov"], defaults)
    ctrl = snap["ctrl"].clone()
    ctrl.abort_on_fail = True
    tr = {k: [] for k in ("ang", "alpha", "w", "a_rot", "a_exp", "nb", "stage")}
    n = 0
    while n < MAX_STEPS:
        a = ctrl.next_action(env.sim, rot_fn=rot_fn, want_expert=True)
        if a is None:
            break
        f = ctrl.last["feats"]["phys"]
        tr["ang"].append(float(f[IDX_ANG]))
        tr["alpha"].append(float(np.degrees(np.arccos(np.clip(f[2], -1, 1)))))
        tr["w"].append(f[IDX_W].copy())
        tr["a_rot"].append(np.asarray(a[3:6], np.float32))
        tr["a_exp"].append(np.asarray(ctrl.last["a_expert_rot"], np.float32) / np.float32(W_MAX))
        tr["nb"].append(not ctrl.last_bil)
        tr["stage"].append(ctrl.last["stage"])
        step_legal(env.sim, a)
        ctrl.commit(a)
        n += 1
    if not ctrl.done:  # budget exhausted
        ctrl.fail = ctrl.fail or "timeout"
    out = ctrl.outcome(env.sim)
    vg = valid_goal(env.sim, submode, out)
    st_final_alpha = out["alpha_deg"]
    rec = {
        "out": out, "valid_goal": bool(vg), "n_steps": n, "nonbil_total": int(ctrl.nonbil_total),
        "max_consec": int(ctrl.max_consec), "first_nonbil": ctrl.first_nonbil, "alpha_end": st_final_alpha,
        "ang_end": out["ang1_deg"], "fail": ctrl.fail, "stop_reason": ctrl.stop_reason,
    }
    for k in ("ang", "alpha", "nb"):
        rec[k] = np.asarray(tr[k], np.float32)
    for k in ("w", "a_rot", "a_exp"):
        rec[k] = np.asarray(tr[k], np.float32).reshape(-1, 3)
    rec["stage"] = np.asarray([{"prelift": 0, "rot": 1, "settle": 2}[s] for s in tr["stage"]], np.int8)
    return rec


def load_models() -> dict[tuple[str, str, int], Any]:
    models = {}
    for sub, arms in ARMS_FOR.items():
        for arm in arms:
            for sd in SEEDS:
                models[(sub, arm, sd)], _ = load_ckpt(D21_CKPT / f"{sub}_{arm}_seed{sd}.pt")
    return models


def worker(i: int, n: int, only_oracle: bool = False) -> None:
    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics

    torch.set_num_threads(1)
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    pm = load_ic_path_map()
    eps = [e for e in load_episode_list() if e["split"] == "val"]
    models = {} if only_oracle else load_models()
    results: list[dict[str, Any]] = []
    t0 = time.time()
    for j, e in enumerate(eps):
        if j % n != i:
            continue
        r = replay_episode(env, defaults, e["traj_id"], pm, collect=False, snap=True)
        for snap in r["snaps"]:
            sub = snap["seg"]["submode"]
            arms: list[tuple[str, int, Any]] = [("Oracle", 0, None)]
            if not only_oracle:
                for arm in ARMS_FOR[sub]:
                    for sd in SEEDS:
                        arms.append((f"{sub}_{arm}", sd, make_rot_fn(models[(sub, arm, sd)], arm)))
            for name, sd, fn in arms:
                rec = run_continuation(env, defaults, snap, fn, sub)
                rec.update({"arm": name, "seed": sd, "traj_id": e["traj_id"], "donor_id": e["donor_id"],
                            "submode": sub, "cond": snap["cond"], "t_restart": snap["t"],
                            "variant": snap["seg"]["variant"], "seg_len": snap["seg"]["len"],
                            "seg_start": snap["seg"]["start"]})
                results.append(rec)
            print(f"[w{i}] {e['traj_id'][-26:]} {sub}/{snap['cond']} done t={time.time()-t0:.0f}s", flush=True)
        torch.save(results, D21_TMP / f"cl_w{i}.pt")
    torch.save(results, D21_TMP / f"cl_w{i}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, type=int)
    ap.add_argument("--oracle-only", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(a.worker[0], a.worker[1], a.oracle_only)
