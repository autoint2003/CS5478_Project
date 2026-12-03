"""D20 Part E: fp32 closed-loop evaluation (8 ICs x 3 seeds x arms) + aggregation.

Usage:  python -m ...part_e_closed_loop --worker ref | seed_20 | seed_21 | seed_22 | --aggregate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import select_restart_panel
from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
from experiments.precision.d17_goal_conditioned_feedback.part_e_closed_loop import (
    D17ClosedLoopPolicy, _load_val_episode_data,
)
from experiments.precision.d19_continuous_grip.models_d19 import D19ClosedLoopPolicy, load_d19_checkpoint
from experiments.precision.d19_continuous_grip.paths import (
    CTX, D17_DATASET_DIR, D17_OUT, D18_DATASET_DIR, D19_ARM_LABELS, D19_CKPT_DIR,
)
from experiments.precision.d20_structured_feedback.common import (
    MAX_SLIP_STEPS,
    D20_CKPT, D20_OUT, D20_TMP, SEEDS, SLIP_SUBMODE_ID, grip_execute, grip_features, load_ckpt, motion_features,
    write_json,
)
from experiments.precision.d20_structured_feedback.rollout import run_rollout
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
from models.m111_checkpoint import load_m111_book

D20_ARMS = {
    "D20_A_NeuralMotion_OracleGrip": ("mot", None),
    "D20_B_OracleMotion_AbsGrip": (None, "abs"),
    "D20_C_OracleMotion_IncGrip": (None, "inc"),
    "D20_D_NeuralMotion_IncGrip": ("mot", "inc"),
}
REF_ARMS = ("RawOracle", "D17_ArmA", "D19_ArmD", "D19_OracleMotion_ArmDGrip")
ARM_ORDER = REF_ARMS + tuple(D20_ARMS)


def _neural_ctl(mot, grip, kind):
    def f(ctx):
        a = np.asarray(ctx["a_exp"], np.float32).copy()
        if mot is not None:
            a[:3] = np.clip(mot.predict(motion_features(ctx["rp"], ctx["z_ref"])[None])[0], -1, 1)
            a[3:6] = 0.0
        if grip is not None:
            pre = ctx["pre_mem"]
            y = float(grip.predict(grip_features(ctx["rp"], pre, ctx["prev"][6])[None])[0, 0])
            a[6] = grip_execute(kind, y, float(pre[2]))
        return a
    return f


def _setup():
    torch.set_num_threads(1)
    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    val_cache = {it["traj_id"]: _load_val_episode_data(it, norm_stats) for it in panel}
    env = make_env()
    return norm_stats, panel, val_cache, env, snapshot_default_dynamics(env.sim)


def worker_ref() -> None:
    t0 = time.time()
    norm_stats, panel, val_cache, env, defaults = _setup()
    rows = []
    for it in panel:
        z, caps = val_cache[it["traj_id"]]
        cap = caps[int(it["t_restart"])]
        r = run_rollout(env=env, defaults=defaults, item=it, z=z, cap=cap, controller=None, norm_stats=norm_stats,
                        oracle=True)
        r.update({"arm": "RawOracle", "seed": 0})
        rows.append(r)
    D20_TMP.mkdir(parents=True, exist_ok=True)
    (D20_TMP / "ref.json").write_text(json.dumps({"rollouts": rows}), encoding="utf-8")
    print(f"[D20 ref] {time.time() - t0:.1f}s", flush=True)


def worker_seed(seed: int) -> None:
    t0 = time.time()
    norm_stats, panel, val_cache, env, defaults = _setup()
    device = torch.device("cpu")
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_val = {e["traj_id"]: e for e in clean_b["episodes"]["val"]}
    book = np.asarray(load_m111_book()[0], np.float32)
    cm17 = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    ck17 = Path(next(r["snapshots"]["1600"] for r in cm17["runs"] if r["arm"] == "A" and int(r["seed"]) == seed))
    m17, _, _ = load_d17_checkpoint(ck17, device=device, arm_override="A")
    m19, _, _ = load_d19_checkpoint(D19_CKPT_DIR / f"seed_{seed}" / f"{D19_ARM_LABELS['D']}_round2_upd2400.pt",
                                    device=device, arm_override="D")
    nets = {k: load_ckpt(D20_CKPT / f"{k}_seed{seed}.pt") for k in ("motion", "abs", "inc")}
    rows = []
    for it in panel:
        z, caps = val_cache[it["traj_id"]]
        ev = clean_val[it["traj_id"]]
        tr = int(it["t_restart"])
        cap = caps[tr]
        kw = dict(env=env, defaults=defaults, item=it, z=z, cap=cap, norm_stats=norm_stats)

        pol17 = D17ClosedLoopPolicy(m17, "A", book, device, max_pos=CTX)
        pol17.prefill(z["observations"][:tr], z["prev_actions"][:tr], z["enh_obs"][:tr], z["ref_obs"][:tr],
                      z["submode_ids"][:tr])
        r = run_rollout(controller=lambda c, p=pol17: p.step(c["obs"], c["prev"], c["enh"], c["ref"],
                                                           SLIP_SUBMODE_ID)[2], **kw)
        rows.append({**r, "arm": "D17_ArmA", "seed": seed})

        for arm in ("D19_ArmD", "D19_OracleMotion_ArmDGrip"):
            pol = D19ClosedLoopPolicy(m19, book, device, max_pos=CTX)
            pol.prefill(ev["observations"][:tr], ev["prev_actions"][:tr], ev["enh_obs"][:tr], ev["ref_obs"][:tr],
                        ev["submode_ids"][:tr])

            def ctl(c, p=pol, orm=(arm == "D19_OracleMotion_ArmDGrip")):
                a = np.asarray(p.step(c["obs"], c["prev"], c["enh"], c["ref"], SLIP_SUBMODE_ID)["act"], np.float32)
                if orm:
                    a = a.copy(); a[:6] = c["a_exp"][:6]
                return a
            rows.append({**run_rollout(controller=ctl, **kw), "arm": arm, "seed": seed})

        for arm, (mk, gk) in D20_ARMS.items():
            ctl = _neural_ctl(nets["motion"] if mk else None, nets[gk] if gk else None, gk)
            rows.append({**run_rollout(controller=ctl, **kw), "arm": arm, "seed": seed})
        print(f"[D20 seed {seed}] {it['traj_id'][-30:]} done {time.time() - t0:.0f}s", flush=True)
    D20_TMP.mkdir(parents=True, exist_ok=True)
    (D20_TMP / f"seed_{seed}.json").write_text(json.dumps({"rollouts": rows}), encoding="utf-8")
    print(f"[D20 seed {seed}] done {time.time() - t0:.1f}s", flush=True)


CTRL_SIGMAS = (1e-6, 1e-3, 3e-3)


def worker_ctrl(seed: int) -> None:
    """Sensitivity control: Oracle action + N(0, sigma) noise on a[6] only (no learned component)."""
    t0 = time.time()
    norm_stats, panel, val_cache, env, defaults = _setup()
    rows = []
    for i_ic, it in enumerate(panel):
        z, caps = val_cache[it["traj_id"]]
        cap = caps[int(it["t_restart"])]
        for sg in CTRL_SIGMAS:
            rng = np.random.default_rng(1000 * seed + i_ic)

            def ctl(c, rng=rng, sg=sg):
                a = np.asarray(c["a_exp"], np.float32).copy()
                a[6] = float(np.clip(a[6] + rng.normal(0.0, sg), -1.0, 1.0))
                return a
            r = run_rollout(env=env, defaults=defaults, item=it, z=z, cap=cap, controller=ctl, norm_stats=norm_stats)
            rows.append({**r, "arm": f"CTRL_OracleGripNoise_{sg:g}", "seed": seed})
    D20_TMP.mkdir(parents=True, exist_ok=True)
    (D20_TMP / f"ctrl_{seed}.json").write_text(json.dumps({"rollouts": rows}), encoding="utf-8")
    print(f"[D20 ctrl {seed}] {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- aggregation
def _goal_contact(r) -> bool:
    return bool(r["T"] < MAX_SLIP_STEPS and not r["support_drop"] and not r["irreversible_loss"])


def _nloss(r) -> int:
    return int(round(r["bil_loss_frac"] * (r["T"] + 1)))


def _rate(rs, f):
    return float(np.mean([bool(f(r)) for r in rs])) if rs else None


def _mean(rs, f):
    v = [f(r) for r in rs if f(r) is not None]
    return float(np.mean(v)) if v else None


def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
    t = [r["hit_time_s"] for r in rs if r["hit_time_s"] is not None]
    modes = {m: sum(r["failure_mode"] == m for r in rs) for m in
             ("valid_goal_completion", "fall_cross_raw_only", "drop_before_raw", "timeout_stuck_bilateral")}
    out = {
        "n": len(rs),
        "valid_completion": _rate(rs, lambda r: r["goal_valid"]),
        "strict_bilateral_survival": _rate(rs, lambda r: r["strict_bilateral"]),
        "any_bilateral_loss": _rate(rs, lambda r: r["any_bilateral_loss"]),
        "irreversible_loss": _rate(rs, lambda r: r["irreversible_loss"]),
        "transient_loss_only": _rate(rs, lambda r: r["transient_loss_only"]),
        "timeout_preserving_contact": _rate(rs, lambda r: r["timeout_preserving_contact"]),
        "support_drop": _rate(rs, lambda r: r["support_drop"]),
        # goal reached while bilateral at the stopping step, no support drop, final contact kept
        "goal_reached_with_contact": _rate(rs, _goal_contact),
        # transient-tolerant completion: goal_reached_with_contact and <=5 non-bilateral steps (0.1 s) in total
        "valid_completion_tol5steps": _rate(rs, lambda r: _goal_contact(r) and _nloss(r) <= 5),
        "loss_steps_mean_given_loss": _mean([r for r in rs if r["any_bilateral_loss"]], _nloss),
        "loss_k_median_given_loss": float(np.median([r["loss_k"] for r in rs if r["loss_k"] is not None]))
        if any(r["any_bilateral_loss"] for r in rs) else None,
        "time_to_goal_median_s": float(np.median(t)) if t else None,
        "bil_loss_frac_mean": _mean(rs, lambda r: r["bil_loss_frac"]),
        "failure_modes": modes,
        "mean_abs_cmd_vzw_mm_s": _mean(rs, lambda r: r["mean_abs_cmd_vzw_mm_s"]),
        "hand_dz_total_mm": _mean(rs, lambda r: r["hand_dz_total_mm"]),
        "obj_dz_total_mm": _mean(rs, lambda r: r["obj_dz_total_mm"]),
        "entry_ez_mm_mean_abs": _mean(rs, lambda r: abs(r["entry_ez_mm"])),
    }
    for win in ("full", "H160", "H300"):
        for key in ("hh_err_obj_mm", "hh_err_obj_end_mm", "fn_mean", "fn_var", "fn_hf_rms", "va_mean", "va_rms_err",
                    "dz_progress_mm", "grip_bias", "grip_mae", "grip_inc_err_mae"):
            out[f"{win}_{key}"] = _mean(rs, lambda r, w=win, k=key: r[w][k])
        out[f"{win}_bil_all"] = _rate(rs, lambda r, w=win: r[w]["bil_all"])
    out["H160_ended_before_H_frac"] = _rate(rs, lambda r: r["H160"]["ended_before_H"])
    out["H300_ended_before_H_frac"] = _rate(rs, lambda r: r["H300"]["ended_before_H"])
    return out


def aggregate() -> dict[str, Any]:
    rows = list(json.loads((D20_TMP / "ref.json").read_text())["rollouts"])
    for s in SEEDS:
        rows += json.loads((D20_TMP / f"seed_{s}.json").read_text())["rollouts"]
    res: dict[str, Any] = {"arms": {}, "per_seed": {}, "per_donor": {}, "per_ic": {}}
    donors = sorted({r["donor_id"] for r in rows})
    for arm in ARM_ORDER:
        rs = [r for r in rows if r["arm"] == arm]
        res["arms"][arm] = agg(rs)
        if arm == "RawOracle":
            res["per_seed"][arm] = {}
        else:
            res["per_seed"][arm] = {str(s): agg([r for r in rs if r["seed"] == s]) for s in SEEDS}
        res["per_donor"][arm] = {d: agg([r for r in rs if r["donor_id"] == d]) for d in donors}
        # donor-macro of the primary rates
        res["arms"][arm]["donor_macro"] = {
            k: float(np.mean([res["per_donor"][arm][d][k] for d in donors]))
            for k in ("valid_completion", "strict_bilateral_survival", "irreversible_loss", "transient_loss_only",
                      "timeout_preserving_contact")
        }
        res["per_ic"][arm] = {
            f"{r['traj_id'][-24:]}|{r['restart_id']}|s{r['seed']}": [r["failure_mode"], r["T"]] for r in rs}
    res["n_donors"] = len(donors)
    crows = []
    for s in SEEDS:
        p = D20_TMP / f"ctrl_{s}.json"
        if p.exists():
            crows += json.loads(p.read_text())["rollouts"]
    res["controls_oracle_grip_noise"] = {a: agg([r for r in crows if r["arm"] == a])
                                         for a in sorted({r["arm"] for r in crows})}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.worker == "ref":
        worker_ref()
    elif a.worker and a.worker.startswith("seed_"):
        worker_seed(int(a.worker.split("_")[1]))
    elif a.worker and a.worker.startswith("ctrl_"):
        worker_ctrl(int(a.worker.split("_")[1]))
    elif a.aggregate:
        write_json(D20_TMP / "part_e_agg.json", aggregate())
        print("aggregated")


if __name__ == "__main__":
    main()
