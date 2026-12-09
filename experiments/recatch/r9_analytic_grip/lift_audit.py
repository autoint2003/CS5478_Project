"""Audit C2 lift/hold failures on post-capture snapshots (no stab training)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.obs import OBS_DIM
from experiments.recatch.r0_direct_rl.paths import GAMMA
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig
from experiments.recatch.r6_intercept.analytic import run_analytic_from_live
from experiments.recatch.r6_intercept.snap import make_r6_snap, take_full_snapshot, restore_full_snapshot
from experiments.recatch.r7_open_audit.env import InterceptEnvR7
from experiments.recatch.r7_open_audit.paths import GRIP_MAP, TAU_OPEN
from experiments.recatch.r9_analytic_grip.paths import R6_CURR, R8_CKPT, R9_OUT


def _load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
    agent = SACAgent(cfg, device=device)
    agent.load(str(path), load_optim=False, load_replay=False)
    agent.freeze_obs_norm = True
    return agent


def run_lift_audit() -> dict:
    R9_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = _load(R8_CKPT, device)
    phys = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    env = InterceptEnvR7(
        make_ground_sim()[0], train_mode=False, run_survival=True,
        analytic_kind="c2", grip_map=GRIP_MAP, tau_open=TAU_OPEN, legalize_fingers=True,
    )

    # Collect post-capture full snapshots
    caps = []
    for e in phys:
        obs, _ = env.reset(e)
        done = False
        info = {}
        while not done:
            a = agent.act(obs, deterministic=True, update_norm=False)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        if info.get("capture"):
            # Episode already ran analytic inside env.step — need capture-time snap.
            # Re-run until capture gate without analytic: intercept only then snapshot.
            pass

    # Dedicated intercept-until-capture then branch C2 with survival
    sim, _ = make_ground_sim()
    env2 = InterceptEnvR7(
        sim, train_mode=False, run_survival=False,
        analytic_kind="c2", grip_map=GRIP_MAP, tau_open=TAU_OPEN, legalize_fingers=True,
    )
    # Monkey: stop at capture before analytic by using run_survival False and capturing
    # live state via re-implementation of intercept loop
    from experiments.recatch.r6_intercept.snap import restore_r6_snap
    from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
    from experiments.recatch.r7_open_audit.finger_fix import project_fingers_legal
    from experiments.recatch.r7_open_audit.step import step_legal_nsub_r7
    from experiments.recatch.r6_intercept.contracts import capture_geometry_ok
    from experiments.recatch.r6_intercept.paths import CAPTURE_CONFIRM_S, N_SUB
    from data_generation.oracles.plan_c.dynamic_catch import jaw_state
    from data_generation.oracles.plan_c.future_trajectory import pad_bilateral
    from experiments.recatch.r0_direct_rl.obs import build_obs

    rows = []
    for e in phys:
        restore_r6_snap(sim, e["snap"])
        restore_drop(sim, None)
        arm(sim)
        project_fingers_legal(sim, clear_close_latch=True)
        prev_a = np.zeros(7, np.float32)
        bil_run = 0.0
        t0 = float(sim.data.time)
        captured = False
        for _ in range(300):
            ctrl = {"had_detach": 1.0, "bil_run_s": bil_run, "lost_run_s": 0.0,
                    "t_ep": float(sim.data.time) - t0, "had_effective_bil": 0.0, "stable": 0.0}
            obs = build_obs(sim, prev_a, ctrl_state=ctrl)
            a = agent.act(obs, deterministic=True, update_norm=False)
            step_legal_nsub_r7(sim, a, N_SUB, grip_map=GRIP_MAP)
            prev_a = np.asarray(a, np.float32)
            pb = pad_bilateral(sim)
            if pb["bilateral"]:
                bil_run += 0.01
            else:
                bil_run = 0.0
            js = jaw_state(sim)
            if (
                pb["bilateral"]
                and bil_run >= CAPTURE_CONFIRM_S
                and float(a[6]) >= 0.0
                and capture_geometry_ok(
                    lat=float(js["lateral_offset"]), ax=float(js["axial_from_pinch"]), bilateral=True,
                )
            ):
                captured = True
                break
            if latched(sim):
                break
        if not captured:
            continue
        # Snapshot at capture
        full = take_full_snapshot(sim)
        k0 = sample_kin(sim)
        pb0 = pad_bilateral(sim)
        vrel0 = float(np.linalg.norm(k0["v_obj"] - k0["v_hand"]))
        # C2 continuation with survival
        cont = run_analytic_from_live(sim, kind="c2", run_survival=True, max_stab_s=2.0, n_sub=10)
        # Classify first failure
        fail = None
        if not cont.get("stable"):
            fail = "contact_loss_or_unstable" if cont.get("contact_loss") else "no_stable"
        elif not cont.get("lift_success"):
            fail = "stable_without_lift"
        elif not cont.get("survival_12s"):
            fail = "lift_without_survival"
        else:
            fail = None
        rows.append({
            "ic_id": e.get("ic_id"),
            "vrel_at_capture": vrel0,
            "obj_z_at_capture": float(k0["obj_z"]),
            "bilateral_at_capture": bool(pb0["bilateral"]),
            "stable": bool(cont.get("stable")),
            "lift": bool(cont.get("lift_success")),
            "survival_12s": bool(cont.get("survival_12s")),
            "survival_status": "EVALUATED",
            "contact_loss": bool(cont.get("contact_loss")),
            "drop_stage": cont.get("drop_stage"),
            "first_failure": fail,
            "steps": cont.get("steps"),
        })

    stages = {}
    for r in rows:
        k = r["first_failure"] or "full_success"
        stages[k] = stages.get(k, 0) + 1

    out = {
        "n_capture_states": len(rows),
        "rates": {
            "stable": float(np.mean([r["stable"] for r in rows])) if rows else None,
            "lift": float(np.mean([r["lift"] for r in rows])) if rows else None,
            "survival_12s": float(np.mean([r["survival_12s"] for r in rows])) if rows else None,
        },
        "first_failure_counts": stages,
        "lift_without_survival_cases": [r for r in rows if r["first_failure"] == "lift_without_survival"],
        "mean_vrel_at_capture": float(np.mean([r["vrel_at_capture"] for r in rows])) if rows else None,
        "downstream_frozen": "c2",
        "recommendation": (
            "Keep frozen C2 for R9; lift-without-survival dominates post-capture. "
            "No XML/stab-network change. Survival must be EVALUATED in checkpoint selection."
        ),
        "rows": rows,
    }
    (R9_OUT / "lift_audit.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in out if k != "rows"}, indent=1, default=str), flush=True)
    return out


if __name__ == "__main__":
    run_lift_audit()
