"""D20: merge all tmp outputs into ONE compact results file + ONE repro config, then delete tmp files."""

from __future__ import annotations

import json
import shutil
from typing import Any

import numpy as np

from experiments.precision.d20_structured_feedback.common import (
    A_MAX, A_MIN, D20_CKPT, D20_CODE, D20_OUT, D20_TMP, DA_MAX, GRIP_FEATS, KP, KP_Z, MOTION_FEATS, SEEDS, VZ_MAX_W,
    write_json,
)
from experiments.precision.d20_structured_feedback.part_e_closed_loop import aggregate
from experiments.precision.d20_structured_feedback.train import BATCH, LR, UPDATES


def reduce_seeds(ds: list[Any]) -> Any:
    d0 = ds[0]
    if isinstance(d0, dict):
        return {k: reduce_seeds([d[k] for d in ds]) for k in d0}
    if isinstance(d0, (list, tuple)):
        return np.mean(np.array(ds, float), axis=0).tolist()
    if d0 is None or isinstance(d0, (str, bool)):
        return d0
    a = np.array(ds, float)
    return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}


PRIMARY = ("n", "valid_completion", "valid_completion_tol5steps", "strict_bilateral_survival", "any_bilateral_loss",
           "irreversible_loss", "transient_loss_only", "goal_reached_with_contact", "timeout_preserving_contact",
           "full_hh_err_obj_mm", "full_fn_var", "full_va_rms_err", "full_grip_bias", "time_to_goal_median_s")


def trim_part_e(pe: dict[str, Any]) -> dict[str, Any]:
    """Keep per-seed / per-donor tables compact (primary keys only); drop per-IC dump."""
    for tbl in ("per_seed", "per_donor"):
        pe[tbl] = {arm: {k: {m: v[m] for m in PRIMARY if m in v} for k, v in d.items()} for arm, d in pe[tbl].items()}
    pe.pop("per_ic", None)
    return pe


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "--trim":
    p = D20_OUT / "d20_results.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    r["part_e_closed_loop"] = trim_part_e(r["part_e_closed_loop"])
    write_json(p, r)
    raise SystemExit(0)


def main() -> None:
    ld = lambda n: json.loads((D20_TMP / n).read_text(encoding="utf-8"))  # noqa: E731
    a_static = ld("part_a_static.json")
    a_static.pop("A4_clean_rows", None); a_static.pop("A4_clean_rows_cols", None)
    auth = ld("part_a_authority.json")
    a_static["A6_hand_authority_probe"] = {
        str(o): {"extra_cmd_world_mm_s_mean": float(np.mean([r["commanded_extra_vz_world_mm_s"] for r in auth if r["a2_offset"] == o])),
                 "delta_hand_vz_mm_s_mean": float(np.mean([r["hand_vz_during_mm_s"] - r["hand_vz_before_mm_s"] for r in auth if r["a2_offset"] == o]))}
        for o in sorted({r["a2_offset"] for r in auth})}
    pe = trim_part_e(aggregate())
    ref_rows = json.loads((D20_TMP / "ref.json").read_text())["rollouts"]
    a_static["A4_oracle_panel_height_audit"] = [
        {"traj": r["traj_id"][-26:], "donor": r["donor_id"], "hh_err_obj_mm_full": r["full"]["hh_err_obj_mm"],
         "entry_ez_mm": r["entry_ez_mm"], "hand_dz_total_mm": r["hand_dz_total_mm"], "obj_dz_total_mm": r["obj_dz_total_mm"],
         "late_cmd_vzw_mm_s": r.get("late_cmd_vzw_mm_s_mean"), "late_hand_vz_mm_s": r.get("late_hand_vz_mm_s_mean"), "T": r["T"]}
        for r in ref_rows]
    a_static["A4_oracle_panel_hh_err_mean_mm"] = float(np.mean([r["full"]["hh_err_obj_mm"] for r in ref_rows]))
    tl = ld("train_log.json")
    pd = ld("part_d.json")
    part_d = {"n_states": pd["n_states"], "bank_memory_replay_max_stick_err": pd["bank_memory_replay_max_stick_err"]}
    part_d["motion"] = {ds: reduce_seeds([pd["motion"][ds][str(s)] for s in SEEDS]) for ds in pd["motion"]}
    part_d["grip"] = {ds: {**{k: reduce_seeds([pd["grip"][ds][str(s)][k] for s in SEEDS]) for k in ("abs", "inc")},
                           "baselines": pd["grip"][ds]["baselines"]} for ds in pd["grip"]}
    part_d["perturbation"] = {ds: reduce_seeds([pd["perturbation"][ds][str(s)] for s in SEEDS]) for ds in pd["perturbation"]}
    res = {"part_a_audit": a_static,
           "part_c_training": {str(s): {"params": tl[str(s)]["params"], "final_batch_mse_norm": {k: v[-1]["train_batch_mse_norm"] for k, v in tl[str(s)]["train_log"].items()}} for s in SEEDS},
           "part_d_offline": part_d, "part_e_closed_loop": pe}
    write_json(D20_OUT / "d20_results.json", res)
    cfg = {
        "task": "D20 structured neural feedback distillation, slip_dualloop only",
        "seeds": list(SEEDS), "data": "D18 d18_clean_ctx160.pt clean slip steps, original donor-disjoint train/val split; no DAgger, no M111, no Transformer",
        "architecture": "Linear(in,64)-SiLU-Linear(64,64)-SiLU-Linear(64,out)",
        "training": {"optimizer": "Adam", "lr": LR, "batch": BATCH, "updates": UPDATES, "loss": "MSE on z-scored targets (train mean/std)",
                     "input_norm": "train mean/std, clipped to +-10", "abs_inc_matched": "same init (torch.manual_seed(seed)), same batch indices, same params"},
        "motion": {"inputs": list(MOTION_FEATS), "target": "raw_expert_action[0:3]", "rotation": "a[3:6]=0 exactly"},
        "grip": {"inputs": list(GRIP_FEATS), "targets": {"abs": "raw_expert_action[6]", "inc": "raw_expert_action[6] - committed_pre_force_a"},
                 "execution": "grip=clip(force_a_pre + clip(delta, +-DA_MAX), A_MIN, A_MAX); abs head delta = pred - force_a_pre"},
        "production_constants": {"kp_force": KP, "da_max": DA_MAX, "a_min": A_MIN, "a_max": A_MAX, "kp_height": KP_Z, "vmax_height": VZ_MAX_W},
        "memory": "analytic LocalSlipDualLoop.commit_executed (actual executed a[6]); not neural",
        "closed_loop": {"precision": "fp32", "budget_steps": 600, "panel": "8 ICs / 5 donors (slip_dualloop_entry)", "arms": list(pe["arms"].keys())},
        "code": str(D20_CODE), "checkpoints": str(D20_CKPT),
    }
    write_json(D20_OUT / "d20_repro_config.json", cfg)
    shutil.rmtree(D20_TMP)
    for p in D20_CODE.glob("__pycache__"):
        shutil.rmtree(p)


if __name__ == "__main__":
    main()
