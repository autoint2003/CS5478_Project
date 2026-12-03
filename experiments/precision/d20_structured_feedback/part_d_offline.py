"""D20 Part D: offline diagnostics on clean donor-disjoint validation states and the common learner bank."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

from experiments.precision.d18_slip_dagger.dualloop_local import LocalSlipDualLoop
from experiments.precision.d20_structured_feedback.common import (
    A_MAX, A_MIN, D19_BANK, D17_DATASET_DIR, D20_CKPT, D20_TMP, DA_MAX, SEEDS, grip_execute, grip_features,
    load_ckpt, load_clean, motion_features, oracle_motion_from_feats, stack_split, world_up_in_hand,
    world_vz_from_action, write_json,
)
from experiments.precision.d20_structured_feedback.part_a_audit import replay_memory

BINS = ((0, 5), (5, 15), (15, 30), (30, 1e9))


def bank_dataset() -> dict[str, np.ndarray]:
    ns = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mu, sd = np.asarray(ns["phys_mean"], np.float64), np.asarray(ns["phys_std"], np.float64)
    recs = torch.load(D19_BANK, weights_only=False)["records"]
    cols: dict[str, list] = {k: [] for k in ("rp", "z_ref", "pre_mem", "raw_a", "prev", "donor_id", "src")}
    max_stick_err = 0.0
    for r in recs:
        p, n = int(r["pref_len"]), int(r["n_queries"])
        rp = np.asarray(r["enh_obs"], np.float64)[p:p + n] * sd + mu
        zr = np.asarray(r["ref_obs"], np.float64)[p:p + n, 1] * float(ns["z_ref_std"]) + float(ns["z_ref_mean"])
        prev = np.asarray(r["prev_actions"], np.float32)[p:p + n]
        ex = np.asarray(r["prev_actions"], np.float64)[p + 1:p + n + 1, 6] if len(r["prev_actions"]) > p + n else None
        exec_grip = np.concatenate([prev[1:, 6], [prev[-1, 6]]])  # executed grip of query q = prev of query q+1
        pre, _, _ = replay_memory(np.asarray(r["fn_tot"], np.float64), np.asarray(r["v_along_mm_s"], np.float64),
                                  np.asarray(r["bilateral"], bool), exec_grip)
        max_stick_err = max(max_stick_err, float(np.abs(pre[:, 3] - np.asarray(r["stick_count"], np.float64)).max()))
        cols["rp"].append(rp); cols["z_ref"].append(zr); cols["pre_mem"].append(pre)
        cols["raw_a"].append(np.asarray(r["raw_actions"], np.float32)); cols["prev"].append(prev)
        cols["donor_id"] += [r["donor_id"]] * n; cols["src"] += [r["source"]] * n
    out = {k: np.concatenate(v, 0) if k not in ("donor_id", "src") else np.array(v) for k, v in cols.items()}
    out["_max_stick_err"] = max_stick_err
    return out


def _bin_stats(ez_abs, err, bias):
    o = {}
    for lo, hi in BINS:
        m = (ez_abs >= lo) & (ez_abs < hi)
        o[f"{lo}-{int(hi) if hi < 1e8 else 'inf'}"] = {"n": int(m.sum()),
                                                      "mae": float(err[m].mean()) if m.any() else None,
                                                      "bias": float(bias[m].mean()) if m.any() else None}
    return o


def motion_metrics(net, d) -> dict[str, Any]:
    pred = np.clip(net.predict(motion_features(d["rp"], d["z_ref"])), -1, 1)
    ra = d["raw_a"][:, :3].astype(np.float64)
    e = pred - ra
    row = world_up_in_hand(d["rp"])
    vz_p, vz_e = world_vz_from_action(pred, row) * 1e3, world_vz_from_action(ra, row) * 1e3
    ez_abs = np.abs(d["z_ref"] - d["rp"][:, 0]) * 1e3
    ev = vz_p - vz_e
    return {
        "mae_a_xyz": np.abs(e).mean(0).tolist(), "bias_a_xyz": e.mean(0).tolist(),
        "rot_channels_mae": 0.0,  # a[3:6] are set to exactly 0 == expert (verified in Part A)
        "vz_world_mae_mm_s": float(np.abs(ev).mean()), "vz_world_bias_mm_s": float(ev.mean()),
        "vz_world_expert_abs_mean_mm_s": float(np.abs(vz_e).mean()),
        "vz_world_sign_error_rate": float(np.mean(np.sign(vz_p) != np.sign(vz_e))),
        "by_height_dev_mm": {"vz_world": _bin_stats(ez_abs, np.abs(ev), ev),
                             "a_z": _bin_stats(ez_abs, np.abs(e[:, 2]), e[:, 2])},
    }


def grip_pred(net, kind, d):
    x = grip_features(d["rp"], d["pre_mem"], d["prev"][:, 6])
    y = net.predict(x)[:, 0]
    fa = d["pre_mem"][:, 2]
    unc_inc = y if kind == "inc" else y - fa                       # unconstrained increment
    unc_abs = fa + y if kind == "inc" else y                       # unconstrained absolute grip
    exe = np.array([grip_execute(kind, v, f) for v, f in zip(y, fa)])
    return unc_abs, unc_inc, exe


def grip_metrics(net, kind, d) -> dict[str, Any]:
    fa = d["pre_mem"][:, 2]
    tgt_abs = d["raw_a"][:, 6].astype(np.float64)
    tgt_inc = tgt_abs - fa
    unc_abs, unc_inc, exe = grip_pred(net, kind, d)
    exe_inc = exe - fa
    big_neg = tgt_inc <= -0.06
    lim = DA_MAX - 1e-9
    return {
        "abs_mae_unconstrained": float(np.abs(unc_abs - tgt_abs).mean()),
        "abs_bias_unconstrained": float((unc_abs - tgt_abs).mean()),
        "abs_mae_executed": float(np.abs(exe - tgt_abs).mean()),
        "abs_bias_executed": float((exe - tgt_abs).mean()),
        "inc_mae_unconstrained": float(np.abs(unc_inc - tgt_inc).mean()),
        "inc_bias_unconstrained": float((unc_inc - tgt_inc).mean()),
        "inc_mae_executed": float(np.abs(exe_inc - tgt_inc).mean()),
        "inc_bias_executed": float((exe_inc - tgt_inc).mean()),
        "expert_inc_abs_mean": float(np.abs(tgt_inc).mean()),
        "zero_increment_baseline_inc_mae": float(np.abs(tgt_inc).mean()),
        "big_neg_n": int(big_neg.sum()),
        "big_neg_inc_mae_executed": float(np.abs(exe_inc - tgt_inc)[big_neg].mean()) if big_neg.any() else None,
        "big_neg_inc_bias_executed": float((exe_inc - tgt_inc)[big_neg].mean()) if big_neg.any() else None,
        "frac_pred_inc_beyond_limit": float(np.mean(np.abs(unc_inc) >= lim)),
        "frac_expert_inc_at_limit": float(np.mean(np.abs(tgt_inc) >= lim)),
        "frac_pred_abs_outside_bounds": float(np.mean((unc_abs < A_MIN) | (unc_abs > A_MAX))),
    }


# ------------------------------------------------------------ local perturbation response audit
def _oracle_grip(dl: LocalSlipDualLoop, pm, fn_tot, v_mm_s):
    dl.reset_state(fn_target=pm[0], fn_filt=pm[1], force_a=pm[2], stick_count=int(round(pm[3])),
                   slip_count=int(round(pm[4])))
    st = {"fn_tot": float(fn_tot), "v_rel_h": [0.0, 0.0, v_mm_s * 1e-3], "v_x": 0.0, "v_y": 0.0,
          "v_z": v_mm_s * 1e-3, "bilateral": True}
    return float(dl.tx.propose(st).meta["a"])


def perturbation_audit(mot, absn, incn, d, stride: int) -> dict[str, Any]:
    idx = np.arange(0, len(d["rp"]), stride)
    s = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(d["rp"]) else v) for k, v in d.items()}
    n = len(idx)
    out: dict[str, Any] = {"n_states": int(n)}
    # --- motion: shift object z (physically: object higher/lower at same hand pose), e_z changes consistently
    row = world_up_in_hand(s["rp"])
    base_n = world_vz_from_action(np.clip(mot.predict(motion_features(s["rp"], s["z_ref"])), -1, 1), row)
    base_o = world_vz_from_action(oracle_motion_from_feats(s["rp"][:, 0], s["z_ref"], row), row)
    res = {}
    for dmm in (-10.0, -5.0, 5.0, 10.0):
        rp2 = s["rp"].copy(); rp2[:, 0] += dmm * 1e-3
        vn = world_vz_from_action(np.clip(mot.predict(motion_features(rp2, s["z_ref"])), -1, 1), row)
        vo = world_vz_from_action(oracle_motion_from_feats(rp2[:, 0], s["z_ref"], row), row)
        d_e = -dmm * 1e-3  # change of e_z = z_ref - obj_z  (m)
        gn, go = (vn - base_n) / d_e, (vo - base_o) / d_e  # 1/s ; oracle = 2.5 (kp)
        res[f"{dmm:+.0f}mm"] = {"gain_neural_median": float(np.median(gn)), "gain_oracle_median": float(np.median(go)),
                                "sign_agree": float(np.mean((np.sign(vn - base_n) == np.sign(vo - base_o))[np.abs(go) > 1e-6])),
                                "oracle_unsaturated_frac": float(np.mean(np.abs(go) > 1e-6)),
                                "gain_ratio_median": float(np.median((gn / go)[np.abs(go) > 1e-6]))}
    out["motion_obj_z_shift"] = res
    # --- grip
    dl = LocalSlipDualLoop()
    fa = s["pre_mem"][:, 2]

    def neural_grip(net, kind, rp, pm, prev6):
        y = net.predict(grip_features(rp, pm, prev6))[:, 0]
        exe = np.array([grip_execute(kind, v, f) for v, f in zip(y, pm[:, 2])])
        unc = (pm[:, 2] + y) if kind == "inc" else y
        return exe, unc

    def run_kind(label, make):
        base = {}
        o0 = np.array([_oracle_grip(dl, s["pre_mem"][i], s["rp"][i, 2] + s["rp"][i, 3], s["rp"][i, 12])
                       for i in range(n)])
        e_a, u_a = neural_grip(absn, "abs", s["rp"], s["pre_mem"], s["prev"][:, 6])
        e_i, u_i = neural_grip(incn, "inc", s["rp"], s["pre_mem"], s["prev"][:, 6])
        resl = {}
        for dv, in make["deltas"]:
            rp2, pm2, pv2, ft2, v2 = make["apply"](s, dv)
            o1 = np.array([_oracle_grip(dl, pm2[i], ft2[i], v2[i]) for i in range(n)])
            ea1, ua1 = neural_grip(absn, "abs", rp2, pm2, pv2)
            ei1, ui1 = neural_grip(incn, "inc", rp2, pm2, pv2)
            do = o1 - o0
            ok = np.abs(do) > 1e-6
            r = {"oracle_gain_mean": float(do.mean() / dv), "n_oracle_responsive": int(ok.sum())}
            for nm, d1, d0 in (("abs_exec", ea1, e_a), ("inc_exec", ei1, e_i), ("abs_unc", ua1, u_a),
                               ("inc_unc", ui1, u_i)):
                dn = d1 - d0
                r[nm] = {"gain_mean": float(dn.mean() / dv),
                         "gain_ratio_to_oracle": float(dn.mean() / do.mean()) if abs(do.mean()) > 1e-9 else None,
                         "sign_agree_on_responsive": float(np.mean(np.sign(dn[ok]) == np.sign(do[ok]))) if ok.any() else None}
            resl[f"{dv:+g}"] = r
        return resl

    def ap_fn(s_, dv):
        ft = s_["rp"][:, 2] + s_["rp"][:, 3]
        sc = (ft + dv) / ft
        rp2 = s_["rp"].copy(); rp2[:, 2] *= sc; rp2[:, 3] *= sc
        return rp2, s_["pre_mem"], s_["prev"][:, 6], ft + dv, s_["rp"][:, 12]

    def ap_v(s_, dv):
        rp2 = s_["rp"].copy(); rp2[:, 12] += dv
        return rp2, s_["pre_mem"], s_["prev"][:, 6], s_["rp"][:, 2] + s_["rp"][:, 3], rp2[:, 12]

    def ap_a(s_, dv):  # committed force_a and previous executed grip shifted consistently
        pm = s_["pre_mem"].copy(); pm[:, 2] = np.clip(pm[:, 2] + dv, A_MIN, A_MAX)
        pv = s_["prev"][:, 6] + dv
        return s_["rp"], pm, pv, s_["rp"][:, 2] + s_["rp"][:, 3], s_["rp"][:, 12]

    out["grip_fn_tot_shift_N"] = run_kind("fn", {"deltas": [(-1.0,), (1.0,)], "apply": ap_fn})
    out["grip_v_along_shift_mm_s"] = run_kind("v", {"deltas": [(-2.0,), (2.0,)], "apply": ap_v})
    out["grip_force_a_shift"] = run_kind("a", {"deltas": [(-0.05,), (0.05,)], "apply": ap_a})
    return out


def main() -> None:
    clean = load_clean()
    sets = {"clean_val": stack_split(clean, "val"), "learner_bank": bank_dataset()}
    bank_chk = sets["learner_bank"].pop("_max_stick_err")
    res: dict[str, Any] = {"bank_memory_replay_max_stick_err": float(bank_chk), "n_states": {}, "motion": {}, "grip": {},
                           "perturbation": {}}
    for name, d in sets.items():
        res["n_states"][name] = int(len(d["rp"]))
        res["motion"][name], res["grip"][name], res["perturbation"][name] = {}, {}, {}
        for seed in SEEDS:
            nets = {k: load_ckpt(D20_CKPT / f"{k}_seed{seed}.pt") for k in ("motion", "abs", "inc")}
            res["motion"][name][str(seed)] = motion_metrics(nets["motion"], d)
            res["grip"][name][str(seed)] = {"abs": grip_metrics(nets["abs"], "abs", d),
                                            "inc": grip_metrics(nets["inc"], "inc", d)}
            stride = 1 if name == "clean_val" else 4
            res["perturbation"][name][str(seed)] = perturbation_audit(nets["motion"], nets["abs"], nets["inc"], d,
                                                                      stride)
            print(name, seed, "done", flush=True)
        # reference baselines on the same states (no network): zero-increment grip, constant-mean grip
        fa = d["pre_mem"][:, 2]
        tgt = d["raw_a"][:, 6].astype(np.float64)
        res["grip"][name]["baselines"] = {
            "hold_force_a_abs_mae": float(np.abs(fa - tgt).mean()), "hold_force_a_bias": float((fa - tgt).mean()),
            "zero_motion_vz_world_mae_mm_s": float(np.abs(
                world_vz_from_action(d["raw_a"][:, :3].astype(np.float64), world_up_in_hand(d["rp"])) * 1e3).mean()),
        }
    write_json(D20_TMP / "part_d.json", res)


if __name__ == "__main__":
    main()
