"""D21 Part G: small D20 robustness check (no retraining, no tuning).

G1: Neural Motion + Absolute Grip on the existing corrected D20 panel (8 ICs x seeds 20/21/22, same harness).
G2: learner-drifted states. Complete restorable learner-state captures are NOT stored by D18/D19 (windows only), so
    captures are regenerated here from the *existing* D19 Arm-D learner after K steps of closed loop, then the same
    physical state is handed to (a) Raw Oracle takeover and (b) D20 controllers under an identical remaining budget.
"""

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
from envs.simulation.capture import take_snapshot
from envs.step_legal import step_legal
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import _measure_step
from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys, normalize_phys, normalize_ref
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    check_local_slip_domain,
    make_slip_goal,
    restore_d18_ic,
    restore_d18_snapshot,
)
from experiments.precision.d19_continuous_grip.models_d19 import D19ClosedLoopPolicy, load_d19_checkpoint
from experiments.precision.d19_continuous_grip.paths import CTX, D18_DATASET_DIR, D19_ARM_LABELS, D19_CKPT_DIR
from experiments.precision.d20_structured_feedback.common import MAX_SLIP_STEPS, SLIP_SUBMODE_ID, load_ckpt
from experiments.precision.d20_structured_feedback.common import D20_CKPT, world_up_in_hand, world_vz_from_action
from experiments.precision.d20_structured_feedback.part_e_closed_loop import _goal_contact, _neural_ctl, _setup, agg
from experiments.precision.d20_structured_feedback.rollout import run_rollout, summarize
from experiments.precision.d21_structured_orientation.common import D20_OUT, D21_TMP, SEEDS, write_json
from models.m111_checkpoint import load_m111_book

K_CAPTURE = 100  # learner steps before takeover
G2_ARMS = {
    "D20_A_NeuralMotion_OracleGrip": ("mot", None),
    "D20_E_NeuralMotion_AbsGrip": ("mot", "abs"),
    "D20_B_OracleMotion_AbsGrip": (None, "abs"),
}


def learner_phase(*, env, defaults, item, z, cap, controller, norm_stats, K: int) -> dict[str, Any]:
    tid, tr = item["traj_id"], int(item["t_restart"])
    ov = restore_d18_ic(env, cap, tid, defaults)
    s0 = sample_state(env.sim)
    shadow = LocalSlipDualLoop()
    shadow.reset_entry(s0["fn_tot"])
    cur_ref = np.asarray(z["raw_ref"][tr], np.float32).copy()
    z_ref = float(cur_ref[1])
    tol = float(item["slip_axis_tol_mm"])
    dx_entry = float(z["raw_phys"][tr, 13])
    goal = make_slip_goal(tol)
    prev = np.asarray(z["prev_actions"][tr], np.float32).copy()
    states = [_measure_step(env.sim)]
    for k in range(K):
        hit, _ = evaluate_slip_goal(measure_errors(env.sim), goal)
        if hit and states[-1]["bilateral"]:
            return {"alive": False, "reason": "goal_before_capture"}
        if k == 0:
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist)
            obs_k = np.asarray(z["observations"][tr], np.float32)
            rp_k = np.asarray(z["raw_phys"][tr], np.float32)
        else:
            obs_k = np.asarray(observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                               np.float32)
            rp_k = extract_raw_phys(env.sim)
        enh_k, ref_k = normalize_phys(rp_k, norm_stats), normalize_ref(cur_ref, norm_stats)
        st_sim = sample_state(env.sim)
        pre_mem = shadow.pre_memory()
        s_prop, a_exp = shadow.propose_local_expert(env.sim, st_sim, z_ref)
        ctx = {"k": k, "obs": obs_k, "prev": prev, "enh": enh_k, "ref": ref_k, "a_exp": a_exp, "rp": rp_k,
               "z_ref": z_ref, "pre_mem": pre_mem, "st": st_sim}
        act = np.asarray(controller(ctx), np.float32)
        step_legal(env.sim, act)
        env._prev = act.copy()
        prev = act.copy()
        shadow.commit_executed(s_prop, act)
        states.append(_measure_step(env.sim))
        if states[-1]["support_drop"] or not states[-1]["bilateral"]:
            return {"alive": False, "reason": "learner_lost_contact_before_capture"}
    st = sample_state(env.sim)
    dom = check_local_slip_domain(env.sim, st, goal, dx_entry=dx_entry, step_from_entry=K,
                                  max_steps=MAX_SLIP_STEPS, require_bilateral=True)
    hit, _ = evaluate_slip_goal(measure_errors(env.sim), goal)
    return {"alive": bool(dom.valid_for_query and not hit), "reason": dom.reason if not dom.valid_for_query else None,
            "snap": {"sim": take_snapshot(env), "ov": ov, "dl": shadow.snapshot(), "prev": prev.copy(),
                     "z_ref": z_ref, "tol": tol, "K": K, "goal_state": _measure_step(env.sim)},
            "dz_at_capture_mm": float(states[-1]["dz_mm"]), "tol": tol}


def takeover(*, env, defaults, snap, item, controller, oracle: bool) -> dict[str, Any]:
    restore_d18_snapshot(env, snap["sim"], snap["ov"], defaults)
    shadow = LocalSlipDualLoop()
    shadow.restore(snap["dl"])
    z_ref, tol, prev = snap["z_ref"], snap["tol"], snap["prev"].copy()
    goal = make_slip_goal(tol)
    budget = MAX_SLIP_STEPS - snap["K"]
    states = [_measure_step(env.sim)]
    acts, prevs, exps, valid, hand_z, cmd_vzw, pre_fa = [], [], [], [], [], [], []
    for k in range(budget):
        hit, _ = evaluate_slip_goal(measure_errors(env.sim), goal)
        if hit and states[-1]["bilateral"]:
            break
        rp_k = extract_raw_phys(env.sim)
        st_sim = sample_state(env.sim)
        pre_mem = shadow.pre_memory()
        s_prop, a_exp = shadow.propose_local_expert(env.sim, st_sim, z_ref)
        valid.append(True)
        exps.append(a_exp)
        ctx = {"k": k, "prev": prev, "a_exp": a_exp, "rp": rp_k, "z_ref": z_ref, "pre_mem": pre_mem, "st": st_sim}
        act = np.asarray(a_exp if oracle else controller(ctx), np.float32)
        prevs.append(prev.copy())
        hand_z.append(float(rp_k[1]))
        pre_fa.append(float(pre_mem[2]))
        cmd_vzw.append(float(world_vz_from_action(act[:3], world_up_in_hand(rp_k))))
        step_legal(env.sim, act)
        env._prev = act.copy()
        prev = act.copy()
        acts.append(act)
        shadow.commit_executed(s_prop, act)
        states.append(_measure_step(env.sim))
        if states[-1]["support_drop"]:
            break
    res = summarize(states, acts, prevs, exps, valid, z_ref, tol, hand_z, cmd_vzw, pre_fa)
    res["remaining_budget"] = budget
    res["timeout_budget"] = bool((not res["goal_valid"]) and (not res["support_drop"]) and res["T"] >= budget)
    return res


def worker_g1(seed: int) -> None:
    t0 = time.time()
    norm_stats, panel, val_cache, env, defaults = _setup()
    nets = {k: load_ckpt(D20_CKPT / f"{k}_seed{seed}.pt") for k in ("motion", "abs", "inc")}
    rows = []
    for it in panel:
        z, caps = val_cache[it["traj_id"]]
        cap = caps[int(it["t_restart"])]
        ctl = _neural_ctl(nets["motion"], nets["abs"], "abs")
        r = run_rollout(env=env, defaults=defaults, item=it, z=z, cap=cap, controller=ctl, norm_stats=norm_stats)
        rows.append({**r, "arm": "D20_E_NeuralMotion_AbsGrip", "seed": seed})
    (D21_TMP / f"g1_{seed}.json").write_text(json.dumps({"rollouts": rows}), encoding="utf-8")
    print(f"[G1 {seed}] {time.time()-t0:.0f}s", flush=True)


def worker_g2(seed: int) -> None:
    t0 = time.time()
    norm_stats, panel, val_cache, env, defaults = _setup()
    device = torch.device("cpu")
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_val = {e["traj_id"]: e for e in clean_b["episodes"]["val"]}
    book = np.asarray(load_m111_book()[0], np.float32)
    m19, _, _ = load_d19_checkpoint(D19_CKPT_DIR / f"seed_{seed}" / f"{D19_ARM_LABELS['D']}_round2_upd2400.pt",
                                    device=device, arm_override="D")
    nets = {k: load_ckpt(D20_CKPT / f"{k}_seed{seed}.pt") for k in ("motion", "abs", "inc")}
    rows = []
    for it in panel:
        z, caps = val_cache[it["traj_id"]]
        ev = clean_val[it["traj_id"]]
        tr = int(it["t_restart"])
        cap = caps[tr]
        pol = D19ClosedLoopPolicy(m19, book, device, max_pos=CTX)
        pol.prefill(ev["observations"][:tr], ev["prev_actions"][:tr], ev["enh_obs"][:tr], ev["ref_obs"][:tr],
                    ev["submode_ids"][:tr])
        lp = learner_phase(env=env, defaults=defaults, item=it, z=z, cap=cap, norm_stats=norm_stats, K=K_CAPTURE,
                           controller=lambda c, p=pol: np.asarray(p.step(c["obs"], c["prev"], c["enh"], c["ref"],
                                                                         SLIP_SUBMODE_ID)["act"], np.float32))
        rec = {"traj_id": it["traj_id"], "donor_id": it["donor_id"], "seed": seed, "alive": lp["alive"],
               "reason": lp.get("reason"), "dz_at_capture_mm": lp.get("dz_at_capture_mm"), "tol": lp.get("tol"),
               "arms": {}}
        if lp["alive"]:
            rec["arms"]["RawOracle"] = takeover(env=env, defaults=defaults, snap=lp["snap"], item=it,
                                                controller=None, oracle=True)
            for arm, (mk, gk) in G2_ARMS.items():
                ctl = _neural_ctl(nets["motion"] if mk else None, nets[gk] if gk else None, gk)
                rec["arms"][arm] = takeover(env=env, defaults=defaults, snap=lp["snap"], item=it, controller=ctl,
                                            oracle=False)
        rows.append(rec)
        print(f"[G2 {seed}] {it['traj_id'][-26:]} alive={lp['alive']} {time.time()-t0:.0f}s", flush=True)
    (D21_TMP / f"g2_{seed}.json").write_text(json.dumps({"rows": rows}, default=float), encoding="utf-8")


def aggregate() -> dict[str, Any]:
    out: dict[str, Any] = {}
    g1 = []
    for s in SEEDS:
        g1 += json.loads((D21_TMP / f"g1_{s}.json").read_text())["rollouts"]
    d20 = json.loads((D20_OUT / "d20_results.json").read_text())["part_e_closed_loop"]
    keys = ("n", "valid_completion", "goal_reached_with_contact", "valid_completion_tol5steps",
            "strict_bilateral_survival", "irreversible_loss", "timeout_preserving_contact", "support_drop",
            "time_to_goal_median_s")
    out["G1_existing_corrected_panel"] = {
        "panel": "D20 corrected slip_dualloop_entry panel (8 ICs, 5 donors) x seeds 20/21/22",
        "new_arm_E_NeuralMotion_AbsGrip": {k: agg(g1).get(k) for k in keys},
        "new_arm_E_per_seed": {str(s): {k: agg([r for r in g1 if r["seed"] == s]).get(k) for k in keys}
                               for s in SEEDS},
        "stored_D20_reference": {a: {k: d20["arms"][a].get(k) for k in keys} for a in d20["arms"]
                                 if a in ("RawOracle", "D20_A_NeuralMotion_OracleGrip", "D20_B_OracleMotion_AbsGrip",
                                          "D20_C_OracleMotion_IncGrip", "D20_D_NeuralMotion_IncGrip")},
    }
    g2 = []
    for s in SEEDS:
        p = D21_TMP / f"g2_{s}.json"
        if p.exists():
            g2 += json.loads(p.read_text())["rows"]
    alive = [r for r in g2 if r["alive"]]
    orc_ok = [r for r in alive if r["arms"]["RawOracle"]["goal_valid"]]
    orc_bad = [r for r in alive if not r["arms"]["RawOracle"]["goal_valid"]]

    def rate(rs, arm, f):
        return float(np.mean([f(r["arms"][arm]) for r in rs])) if rs else None

    arms = ["RawOracle", *G2_ARMS]
    out["G2_learner_state_takeover"] = {
        "capture_source": f"D19 Arm-D learner closed loop, K={K_CAPTURE} steps from slip entry, seeds 20/21/22 x 8 ICs "
                          "(regenerated: stored D18/D19 learner states contain no restorable simulator state)",
        "n_attempted": len(g2), "n_alive_at_capture": len(alive),
        "capture_failures": {w: sum(1 for r in g2 if not r["alive"] and r["reason"] == w)
                             for w in sorted({r["reason"] for r in g2 if not r["alive"]} - {None})},
        "n_oracle_recoverable": len(orc_ok), "n_oracle_fails": len(orc_bad),
        "remaining_budget_steps": MAX_SLIP_STEPS - K_CAPTURE,
        "by_arm_all_alive": {a: {"valid_completion": rate(alive, a, lambda x: x["goal_valid"]),
                                 "goal_with_contact": rate(alive, a, lambda x: _goal_contact(x) if "T" in x else None),
                                 "strict_bilateral": rate(alive, a, lambda x: x["strict_bilateral"]),
                                 "irreversible_loss": rate(alive, a, lambda x: x["irreversible_loss"]),
                                 "timeout_budget": rate(alive, a, lambda x: x["timeout_budget"])} for a in arms},
        "by_arm_oracle_recoverable": {a: {"valid_completion": rate(orc_ok, a, lambda x: x["goal_valid"]),
                                          "strict_bilateral": rate(orc_ok, a, lambda x: x["strict_bilateral"]),
                                          "irreversible_loss": rate(orc_ok, a, lambda x: x["irreversible_loss"])}
                                      for a in arms},
        "by_arm_oracle_fails": {a: {"valid_completion": rate(orc_bad, a, lambda x: x["goal_valid"]),
                                    "irreversible_loss": rate(orc_bad, a, lambda x: x["irreversible_loss"])}
                                for a in arms},
        "per_donor_valid": {d: {a: rate([r for r in alive if r["donor_id"] == d], a, lambda x: x["goal_valid"])
                                for a in arms} for d in sorted({r["donor_id"] for r in alive})},
        "per_seed_valid": {str(s): {a: rate([r for r in alive if r["seed"] == s], a, lambda x: x["goal_valid"])
                                    for a in arms} for s in SEEDS},
    }
    out["G3_fresh_donor_panel"] = {
        "available": False,
        "reason": "All donors with stored slip_dualloop entry captures are either D15/D18 train/val donors or the D3 test split / "
                  "sealed P64; creating fresh donors would require new production-Oracle data generation (outside D21 scope). "
                  "No coverage is claimed."}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", type=int)
    ap.add_argument("--g2", type=int)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.g1 is not None:
        worker_g1(a.g1)
    if a.g2 is not None:
        worker_g2(a.g2)
    if a.aggregate:
        write_json(D21_TMP / "d20_check.json", aggregate())
        print("ok")
