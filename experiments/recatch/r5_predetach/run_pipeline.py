"""R5 pipeline: donors → arms A/B/C/D → timing → analyze → stochastic → finalize.

No training. Frozen R0 seed20 only.
"""

from __future__ import annotations

import json
import pickle
import time

import torch

from envs.simulation.ground_sim import make_ground_sim
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv
from experiments.recatch.r5_predetach.analyze import summarize_arms
from experiments.recatch.r5_predetach.arms import arm_a_early_r0, arm_b_restore_continue, arm_c_nominal_then_r0, arm_d_delayed
from experiments.recatch.r5_predetach.donors import build_matched, load_donors
from experiments.recatch.r5_predetach.finalize import finalize
from experiments.recatch.r5_predetach.paths import R5_OUT
from experiments.recatch.r5_predetach.policy import load_agent
from experiments.recatch.r5_predetach.stochastic import probe
from experiments.recatch.r5_predetach.timing import measure_controller_timing


def _strip_row(row: dict) -> dict:
    """Drop heavy bundles before JSON dump; keep feats."""
    out = {}
    for k, v in row.items():
        if k.endswith("_bundle") or k in ("first_loss_bundle", "confirmed_bundle"):
            out[k] = v is not None
        else:
            out[k] = v
    return out


def run_arms(donors: list[dict]) -> dict:
    R5_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = load_agent(device=device)
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    twin_sim, _ = make_ground_sim()
    twin = DirectRecatchEnv(twin_sim, run_survival=True, short_hold_proxy=False)

    arm_a, arm_b, arm_c, arm_d = [], [], [], []
    t0 = time.perf_counter()
    for i, d in enumerate(donors):
        print(f"[R5 arms] {i+1}/{len(donors)} {d['ic_id']}", flush=True)
        a = arm_a_early_r0(env, agent, d)
        b = arm_b_restore_continue(env, agent, d, a, twin_env=twin)
        c = arm_c_nominal_then_r0(env, agent, d)
        dd = arm_d_delayed(env, agent, d)
        # Persist full A row (with bundles) for optional offline B re-run
        arm_a.append(a)
        arm_b.append(b)
        arm_c.append(c)
        arm_d.append(dd)

    # Compact JSON (no sim bundles)
    compact = {
        "arm_A": [_strip_row(r) for r in arm_a],
        "arm_B": [_strip_row(r) for r in arm_b],
        "arm_C": [_strip_row(r) for r in arm_c],
        "arm_D": arm_d,
        "wall_s": time.perf_counter() - t0,
        "device": device,
        "n": len(donors),
    }
    (R5_OUT / "arms.json").write_text(json.dumps(compact, indent=1, default=str))
    # Keep bundles only in pickle for debugging
    (R5_OUT / "arms_full.pkl").write_bytes(pickle.dumps({
        "arm_A": arm_a, "arm_B": arm_b, "arm_C": arm_c, "arm_D": arm_d,
    }))
    print(json.dumps({"arms_done": True, "n": len(donors), "wall_s": compact["wall_s"]}, indent=1), flush=True)
    return {"arm_A": arm_a, "arm_B": arm_b, "arm_C": arm_c, "arm_D": arm_d, "meta": compact}


def main():
    R5_OUT.mkdir(parents=True, exist_ok=True)
    donors_path = R5_OUT / "donors.pkl"
    if donors_path.is_file():
        donors = load_donors()
        print(json.dumps({"donors_loaded": len(donors)}, indent=1), flush=True)
    else:
        built = build_matched()
        donors = built["donors"]
    if len(donors) < 8:
        raise SystemExit(f"insufficient matched donors: {len(donors)}")

    arms = run_arms(donors)
    timing = measure_controller_timing(donors)
    analysis = summarize_arms(arms["arm_A"], arms["arm_B"], arms["arm_C"], arms["arm_D"])
    stoch = probe(donors)
    meta = arms.get("meta") or {}
    arms_meta = {k: meta.get(k) for k in ("n", "wall_s", "device")}
    results = finalize(analysis=analysis, timing=timing, stochastic=stoch, arms_meta=arms_meta)
    print(json.dumps({"r5_done": True, "out": str(R5_OUT / "r5_results.json")}, indent=1), flush=True)
    return results


if __name__ == "__main__":
    main()
