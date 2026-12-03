"""D22 finalize: compute every reported number from raw run records and write the single compact results file."""

from __future__ import annotations

import json
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d22_live_composition import analyze as an  # noqa: E402
from experiments.precision.d22_live_composition import identity as idn  # noqa: E402
from experiments.precision.d22_live_composition.evaluate import episodes  # noqa: E402

OUT = ROOT / "results" / "experiments" / "d22_live_composition"
TMP = OUT / "_tmp"
ARMS = ("O", "A", "B", "C", "D")
SECONDARY = ("Am", "Cm", "Dm")
EXTRA = {"asm1": "perfect-network assembly (exact gate)", "asm": "perfect-network, float32 re-rounding (noise floor)"}


def rate(x: list[bool]) -> dict:
    return {"k": int(sum(bool(v) for v in x)), "n": int(len(x))}


def ms(v: list) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std()), "min": float(v.min()), "max": float(v.max())} if len(v) else {"n": 0}


def load_all(arms: tuple = ARMS) -> dict:
    eps = episodes()
    R: dict[str, dict] = {}
    for arm in arms:
        for seed in ((0,) if arm == "O" else an.SEEDS):
            for ep in range(len(eps)):
                d = an.load(arm, seed, ep)
                assert d is not None and not d.get("error"), (arm, seed, ep, (d or {}).get("error"))
                R[f"{arm}|{seed}|{ep}"] = d
    return R


def closed_loop(R: dict, S: dict, eps: list[dict], arms: tuple = ARMS) -> dict:
    out: dict[str, Any] = {}
    donors = sorted({e["donor_id"] for e in eps})
    for arm in arms:
        keys = [k for k in S if k.startswith(arm + "|")]
        runs = [S[k] for k in keys]
        a: dict[str, Any] = {
            "n_runs": len(runs),
            "success": rate([r["success"] for r in runs]),
            "strict_bilateral_survival": rate([r["strict_survival"] for r in runs]),
            "tol5_survival": rate([r["tol5_survival"] for r in runs]),
            "irreversible_contact_loss": rate([r["irreversible_loss"] for r in runs]),
            "final_dz_mm_all": ms([r["final_dz_mm"] for r in runs]),
            "final_dz_mm_success": ms([r["final_dz_mm"] for r in runs if r["success"]]),
            "final_dtheta_deg_all": ms([r["final_dtheta_deg"] for r in runs]),
            "final_dtheta_deg_success": ms([r["final_dtheta_deg"] for r in runs if r["success"]]),
            "committed_steps": ms([r["steps"] for r in runs]),
            "committed_steps_success": ms([r["steps"] for r in runs if r["success"]]),
            "retries_legacy_dz": ms([r["retries"] for r in runs]),
            "rollbacks_probe": ms([r["rollbacks_probe"] for r in runs]),
            "rollbacks_production_attempt": ms([r["rollbacks_production_attempt"] for r in runs]),
            "rolled_back_attempt_steps": ms([r["rolled_back_steps_attempt"] for r in runs]),
            "failures": {},
            "submode_sequences": {},
            "success_by_path": {"neural_slip_completed": int(sum(r["neural_slip_completed"] for r in runs)),
                                "legacy_analytic_slip_rescue": int(sum(r["legacy_rescue"] for r in runs)),
                                "failed": int(sum(not r["success"] for r in runs))},
            "contact_loss_breakdown": {"support_drop_latched": int(sum(r["support_drop_latched"] for r in runs)),
                                       "final_nonbilateral_committed_state": int(sum(r["final_nonbilateral"] for r in runs)),
                                       "final_nonbilateral_measure_errors": int(sum(r["final_nonbilateral_measure_errors"] for r in runs)),
                                       "max_nonbilateral_run_over_failures": int(max([r["max_nonbilateral_run"] for r in runs if not r["success"]] or [0]))},
            "last_failed_primitive_of_failed_runs": {},
        }
        for r in runs:
            if r["last_failed_primitive"]:
                a["last_failed_primitive_of_failed_runs"][r["last_failed_primitive"]] = a["last_failed_primitive_of_failed_runs"].get(r["last_failed_primitive"], 0) + 1
        for r in runs:
            if not r["success"]:
                k = f"{r['fail_phase']}/{r['fail_reason']}"
                a["failures"][k] = a["failures"].get(k, 0) + 1
            sq = ">".join(r["submode_seq"])
            a["submode_sequences"][sq] = a["submode_sequences"].get(sq, 0) + 1
        a["per_seed_success"] = {str(sd): rate([S[k]["success"] for k in keys if k.split("|")[1] == str(sd)])
                                 for sd in sorted({int(k.split("|")[1]) for k in keys})}
        a["per_donor_success"] = {dn: rate([S[k]["success"] for k in keys if eps[int(k.split("|")[2])]["donor_id"] == dn]) for dn in donors}
        a["per_episode_success"] = {str(ep): rate([S[k]["success"] for k in keys if int(k.split("|")[2]) == ep]) for ep in range(len(eps))}
        a["per_donor_strict_survival"] = {dn: rate([S[k]["strict_survival"] for k in keys if eps[int(k.split("|")[2])]["donor_id"] == dn]) for dn in donors}
        a["per_seed_strict_survival"] = {str(sd): rate([S[k]["strict_survival"] for k in keys if k.split("|")[1] == str(sd)])
                                         for sd in sorted({int(k.split("|")[1]) for k in keys})}
        out[arm] = a
    return out


def coverage(R: dict, S: dict, arms: tuple = ARMS) -> dict:
    out: dict[str, Any] = {}
    for arm in arms:
        keys = [k for k in R if k.startswith(arm + "|")]
        tot = sum(R[k]["n"] for k in keys)
        nstep = sum(int((R[k]["nmask"] > 0).sum()) for k in keys)
        nch = sum(int(an.popcount(R[k]["nmask"]).sum()) for k in keys)
        per_sub: dict[str, Any] = {}
        fall: dict[str, int] = {}
        label_counts: dict[str, int] = {}
        dom_fb: dict[str, int] = {}
        dom_fb_all: dict[str, int] = {}
        for k in keys:
            d = R[k]
            for tg in d["tag"]:
                if tg.startswith("fallback:"):
                    dom_fb[tg] = dom_fb.get(tg, 0) + 1
            for kk, vv in d["fallbacks"].items():
                dom_fb_all[kk] = dom_fb_all.get(kk, 0) + vv
            sm = [an.submode_of(s) for s in d["sub"]]
            for i, (s, m) in enumerate(zip(d["sub"], sm)):
                label_counts[m] = label_counts.get(m, 0) + 1
                if m in an.NEURAL and d["nmask"][i] == 0 and arm != "O":
                    expected = (arm[0] in ("A", "C", "D") and m in ("to_UP", "return_DOWN")) or (arm[0] in ("B", "C", "D") and m == "slip_dualloop")
                    if expected:
                        fall[f"{m}:{s}"] = fall.get(f"{m}:{s}", 0) + 1
            for m in an.NEURAL:
                idx = [i for i, x in enumerate(sm) if x == m]
                p = per_sub.setdefault(m, {"committed_steps": 0, "neural_steps": 0, "neural_channels": 0})
                p["committed_steps"] += len(idx)
                p["neural_steps"] += int((d["nmask"][idx] > 0).sum()) if idx else 0
                p["neural_channels"] += int(an.popcount(d["nmask"][idx]).sum()) if idx else 0
        for m, p in per_sub.items():
            p["neural_step_frac"] = p["neural_steps"] / max(1, p["committed_steps"])
            p["neural_channels_frac_of_7"] = p["neural_channels"] / max(1, 7 * p["committed_steps"])
        for m in an.NEURAL:
            sa = sum(S[k][f"{m}_all_attempt_steps"] for k in keys)
            na = sum(S[k][f"{m}_all_attempt_neural_steps"] for k in keys)
            per_sub[m]["all_attempt_steps"], per_sub[m]["all_attempt_neural_steps"] = int(sa), int(na)
            per_sub[m]["all_attempt_neural_step_frac"] = na / max(1, sa)
        tot_all = sum(S[k]["all_attempt_steps"] for k in keys)
        out[arm] = {"all_attempt_neural_step_frac": sum(S[k]["all_attempt_neural_steps"] for k in keys) / max(1, tot_all),
                    "committed_steps": tot, "neural_step_frac": nstep / max(1, tot), "neural_channel_frac_of_7": nch / max(1, 7 * tot),
                    "per_submode": per_sub, "analytic_steps_inside_neural_submodes": fall,
                    "domain_gate_fallback_committed_steps": dom_fb, "domain_gate_fallback_all_steps_incl_rolled_back": dom_fb_all,
                    "committed_steps_by_submode": label_counts}
    return out


def submode_stats(R: dict, eps: list[dict], arms: tuple = ARMS) -> dict:
    out: dict[str, Any] = {}
    for arm in arms:
        keys = [k for k in R if k.startswith(arm + "|")]
        per: dict[str, Any] = {}
        for sm in an.NEURAL:
            inv = {"entries": 0, "ok": 0, "committed_entries": 0, "committed_ok": 0}
            runs_entered = runs_committed = 0
            segs = []
            for k in keys:
                st = an.invocation_stats(R[k]).get(sm)
                if st:
                    for kk in inv:
                        inv[kk] += st[kk]
                    runs_entered += 1
                ss = an.seg_stats(R[k], sm)
                if ss:
                    runs_committed += 1
                    segs.append(ss)
            def col(f):
                return ms([f(s) for s in segs])
            att = []
            for k in keys:
                for iv in R[k]["invs"]:
                    ph = iv["phase"]
                    m = "slip_dualloop" if iv["kind"] == "slip" else ("to_UP" if ph.startswith("dzIn_to_UP") else ("return_DOWN" if ph.startswith("dzIn_return_DOWN") else None))
                    if m != sm or (iv["kind"] != "slip" and iv["n_steps"] == 0) or iv["entry_pre"] is None or iv["exit_pre"] is None:
                        continue
                    att.append({"entry": an.state_row(iv["entry_pre"]), "exit": an.state_row(iv["exit_pre"]), "ok": bool((iv["result"] or {}).get("ok")),
                                "steps": iv["n_steps"], "kind": iv["kind"], "phase": ph})
            attempts = {
                "n": len(att), "n_ok": sum(a["ok"] for a in att),
                "steps": ms([a["steps"] for a in att]), "time_s": ms([a["steps"] * 0.02 for a in att]),
                "entry": {kk: ms([a["entry"][kk] for a in att]) for kk in ("dz_mm", "dy_mm", "dx_mm", "fn_tot", "hand_open_z", "w_rel", "hand_w", "v_along_mm_s")},
                "exit_ok": {kk: ms([a["exit"][kk] for a in att if a["ok"]]) for kk in ("dz_mm", "dy_mm", "dx_mm", "fn_tot", "hand_open_z", "w_rel", "hand_w", "v_along_mm_s")},
                "exit_fail": {kk: ms([a["exit"][kk] for a in att if not a["ok"]]) for kk in ("dz_mm", "dy_mm", "dx_mm", "fn_tot", "hand_open_z", "w_rel", "hand_w", "v_along_mm_s")},
                "by_phase": {},
            }
            for a in att:
                bp = attempts["by_phase"].setdefault(a["phase"], [0, 0])
                bp[0] += 1
                bp[1] += int(a["ok"])
            per[sm] = {"attempt_level": attempts,
                "primitive_entries_all_attempts": inv["entries"], "primitive_ok_all_attempts": inv["ok"],
                "runs_with_any_entry": runs_entered, "runs_with_committed_segment": runs_committed, "n_runs": len(keys),
                "committed_time_s": col(lambda s: s["time_s"]), "committed_steps": col(lambda s: s["steps"]),
                "fn_L_mean": col(lambda s: s["fn_L_mean"]), "fn_R_mean": col(lambda s: s["fn_R_mean"]),
                "fn_min": col(lambda s: s["fn_min"]), "abs_v_along_mean_mm_s": col(lambda s: s["abs_v_along_mean_mm_s"]),
                "bilateral_frac": col(lambda s: s["bilateral_frac"]),
                "entry": {kk: ms([s["entry"][kk] for s in segs]) for kk in ("dz_mm", "dy_mm", "dx_mm", "fn_tot", "hand_open_z", "w_rel", "hand_w", "v_along_mm_s")},
                "exit": {kk: ms([s["exit"][kk] for s in segs if s["exit"]]) for kk in ("dz_mm", "dy_mm", "dx_mm", "fn_tot", "hand_open_z", "w_rel", "hand_w", "v_along_mm_s")},
            }
        out[arm] = per
    return out


def boundaries(R: dict, eps: list[dict]) -> dict:
    out: dict[str, Any] = {}
    # noise floor: perfect-network assembly with float32 re-rounding (<=1.2e-7 perturbation), seed 20, arm C
    floor_runs = {}
    for ep in range(len(eps)):
        with open(an.TMP / f"E_C_s20_e{ep}_asm.pkl", "rb") as f:
            floor_runs[ep] = pickle.load(f)
    groups = {"noise_floor(E1_raw_perturb)": [("C_asm", 20, ep, floor_runs[ep]) for ep in range(len(eps))]}
    for arm in ("A", "B", "C", "D"):
        groups[arm] = [(arm, sd, ep, R[f"{arm}|{sd}|{ep}"]) for sd in an.SEEDS for ep in range(len(eps))]
    for gname, items in groups.items():
        g: dict[str, Any] = {}
        for bname, how, sm in an.BOUNDS:
            diffs, reached = [], 0
            for (_, sd, ep, d) in items:
                b = an.boundary(d, how, sm)
                bo = an.boundary(R[f"O|0|{ep}"], how, sm)
                if b is None or bo is None:
                    continue
                reached += 1
                diffs.append(an.boundary_diff(b, bo))
            keys = sorted({k for df in diffs for k in df})
            g[bname] = {"n_reached_with_oracle_reference": reached, "n_runs": len(items),
                        "diff_vs_oracle": {k: an.agg([df.get(k) for df in diffs]) for k in keys}}
        out[gname] = g
    return out


def zscores(R: dict, eps: list[dict]) -> dict:
    """Network-input z-scores (vs each checkpoint's own training normalisation) at the first rows of each neural submode."""
    out: dict[str, Any] = {}
    names = {"to_UP": 5, "slip_dualloop": 5, "return_DOWN": 5}
    items_by = {}
    for zarm in ("Z", "Zm"):   # Oracle-driven logging runs; Zm = same with training-constant dims masked (return_DOWN inputs)
        items_by[zarm] = [(zarm, 20, ep, an.load(zarm, 20, ep)) for ep in range(len(eps))]
    for arm in ("A", "B", "C", "D"):
        items_by[arm] = [(arm, sd, ep, R[f"{arm}|{sd}|{ep}"]) for sd in an.SEEDS for ep in range(len(eps))]
    for arm, items in items_by.items():
        g = {}
        for sm, K in names.items():
            first, whole = [], []
            for (_, sd, ep, d) in items:
                sg = [(a, b) for k, a, b in an.segments(d) if k == sm]
                if not sg:
                    continue
                a0, b0 = sg[0]
                z = d["zmax"][a0:b0]
                z = z[np.isfinite(z)]
                if len(z):
                    first.append(float(np.mean(z[:K])))
                    whole.append(float(np.max(z)))
            g[sm] = {"entry_first5_zmax_mean": an.agg(first), "segment_zmax_max": an.agg(whole)}
        out[arm] = g
    return out


def per_run_table(S: dict, eps: list[dict]) -> list[dict]:
    rows = []
    for k, r in S.items():
        arm, sd, ep = k.split("|")
        rows.append({"arm": arm, "seed": int(sd), "ep": int(ep), "donor": eps[int(ep)]["donor_id"], "traj_id": eps[int(ep)]["traj_id"],
                     **{kk: r[kk] for kk in ("success", "strict_survival", "tol5_survival", "max_nonbilateral_run", "irreversible_loss",
                                             "final_dz_mm", "final_dtheta_deg", "steps", "retries", "rollbacks_probe",
                                             "rollbacks_production_attempt", "fail_phase", "fail_reason", "fail_committed_submode",
                                             "first_attempt_ok", "first_attempt_phase", "first_attempt_reason", "neural_step_frac",
                                             "neural_channel_frac")},
                     "submode_seq": ">".join(r["submode_seq"])})
    return rows


def a2_audit(R: dict) -> dict:
    out: dict[str, Any] = {}
    mx = {"rot": 0.0, "trans": 0.0, "grip": 0.0}
    nrows = 0
    desync = unk = 0
    asm = {"rot_range": 0, "grip_step": 0, "grip_range": 0, "frame_w_max": 0.0}
    n_phantom = 0
    tot_rz = eq_rz = tot_rz_neural = eq_rz_neural = 0

    def arm_of(k):
        return k.split("|")[0]

    for k, d in R.items():
        au = d["audit"]
        au = au[np.isfinite(au).all(1)]
        nrows += len(au)
        if len(au):
            mx["rot"] = max(mx["rot"], float(au[:, 0].max()))
            mx["trans"] = max(mx["trans"], float(au[:, 1].max()))
            mx["grip"] = max(mx["grip"], float(au[:, 2].max()))
        desync += d["desync"]
        unk += d["unknown_restore"]
        for kk in ("rot_range", "grip_step", "grip_range"):
            asm[kk] += d["asm_viol"][kk]
        asm["frame_w_max"] = max(asm["frame_w_max"], d["asm_viol"]["frame_w"])
        # rows with a non-probe committed action but no valid pre-state would indicate a hook problem
        n_phantom += int(np.isnan(d["pre"][:, 0]).sum())
        sk = d["skill"]
        if sk is not None:
            tot_rz += 1
            eq_rz += int(sk["rz_actions"].shape == d["a_exec"].shape and np.array_equal(sk["rz_actions"], d["a_exec"]))
            if arm_of(k) != "O" and d["nmask"].any():
                tot_rz_neural += 1
                eq_rz_neural += int(sk["rz_actions"].shape == d["a_exec"].shape and np.array_equal(sk["rz_actions"], d["a_exec"]))
    out["lockstep_shadow_vs_production_expert_max_abs_err_on_all_rot_rows"] = mx
    out["lockstep_audited_rows"] = nrows
    out["shadow_desync_count"] = desync
    out["unmatched_restore_count"] = unk
    out["assembly_violations"] = asm
    out["committed_rows_without_prestate"] = n_phantom
    out["production_returned_action_list_equals_committed_executed_tape"] = {"all_runs": [eq_rz, tot_rz], "neural_runs": [eq_rz_neural, tot_rz_neural]}
    return out


def sigma_summary() -> dict:
    out = {}
    for f in sorted((an.TMP).glob("E_N_s*_e*_sig*.pkl")):
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        s = an.summarize(d)
        sig = f.stem.split("_sig")[1]
        r = out.setdefault(sig, {"success": [], "fail": {}})
        r["success"].append(s["success"])
        if not s["success"]:
            k = f"{s['fail_phase']}/{s['fail_reason']}"
            r["fail"][k] = r["fail"].get(k, 0) + 1
    return {k: {"success": rate(v["success"]), "failures": v["fail"]} for k, v in out.items()}


def main() -> None:
    eps = episodes()
    R = load_all()
    S = {k: an.summarize(d) for k, d in R.items()}
    res: dict[str, Any] = {
        "episodes": [{"ep": i, "traj_id": e["traj_id"], "donor": e["donor_id"]} for i, e in enumerate(eps)],
        "closed_loop": closed_loop(R, S, eps),
        "per_run": per_run_table(S, eps),
        "coverage": coverage(R, S),
        "submode_stats": submode_stats(R, eps),
        "boundaries": boundaries(R, eps),
        "zscores": zscores(R, eps),
        "a2_audit": a2_audit(R),
        "noise_control_to_UP": sigma_summary(),
    }
    R2 = load_all(SECONDARY)
    S2 = {k: an.summarize(d) for k, d in R2.items()}
    res["secondary_feature_masked"] = {"closed_loop": closed_loop(R2, S2, eps, SECONDARY), "coverage": coverage(R2, S2, SECONDARY),
                                       "submode_stats": submode_stats(R2, eps, SECONDARY), "per_run": per_run_table(S2, eps)}
    idj = idn.a3_identity(len(eps))
    res["identity"] = {"A1_units": idn.a1_units(), "A3": idj, "D21_replay_mismatch_resolution": idn.d21_replay_vs_live((0, 3))}
    d = TMP / "diag"
    if d.exists():
        res["part_f"] = pickle_dir_summary(d)
    du = TMP / "diag_ungated"
    if du.exists():
        res["part_f_ungated_domain_probe"] = {"matched_takeover": pickle_dir_summary(du), "closed_loop": ungated_closed_loop(eps)}
    (OUT / "d22_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf8")
    cfg = {
        "experiment": "D22 live composition of structured neural controllers inside production CORRECT_DZ_INWARD",
        "entry_point": "data_generation.oracles.precision.state_machine.run_precision (unmodified; hooks swap module bindings only)",
        "skill_boundary": "after production correct_dz_inward returns ok, or its legacy (use_goal_driven_slip=False) retry returns",
        "budget": "production only: production_cfg().global_action_budget=4000, which run_precision checks only at the top of each correction cycle (it does not bound the skill); the skill is bounded by the primitives' own max_time_s and production retries (no 160/800 limit)",
        "episodes": res["episodes"], "seeds": list(an.SEEDS), "precision": "fp32", "torch_threads": 1,
        "arms": {
            "O": "raw production Oracle (all providers analytic)",
            "A": "D21 rotation MLP (a[3:6]) on to_UP and return_DOWN; domain-gated",
            "B": "D20 Motion MLP a[0:3] + Absolute Grip MLP a[6] on slip_dualloop; a[3:6]=0",
            "C": "A + B", "D": "C with D20 Incremental Grip MLP",
            "secondary Am/Cm/Dm": "same as A/C/D but training-constant input dims are held at training constants (feature masking) instead of analytic fallback",
        },
        "checkpoints": {"D21": "results/experiments/d21_structured_orientation/checkpoints/{to_UP,return_DOWN}_ref_seed{20,21,22}.pt",
                        "D20": "results/experiments/d20_structured_feedback/checkpoints/{motion,abs,inc}_seed{20,21,22}.pt"},
        "domain_gate": "D21 nets act only while every input dim that is constant in their training data (x_sd<=1.01e-3: support-side one-hots, brake latch for return_DOWN, variant/stage slots) equals its training constant (|x-mu|<0.5); otherwise the production analytic action is kept and counted as fallback",
        "unit_conventions": {"W_MAX_rad_s": 4.0, "normalised_once": "network output (normalised) -> action[3:6] directly; shadow API takes rad/s = out*W_MAX and make_action divides by W_MAX once",
                             "hand_z_asymmetry": [3.8, 1.0], "grip": {"A_MIN": -0.8, "A_MAX": 1.0, "DA_MAX": 0.12, "production_a_min": -0.85}},
        "committed_semantics": "step records are truncated on production restore_capture to the capture's tape length; probe steps never counted; production-native rolled-back attempts are kept separately as ghost records",
        "slip_memory_commit": "ctl.force.a <- executed a[6] (validated commit_executed); all other DualLoop memory analytic",
        "metric_notes": {
            "tol5_survival": "uninformative here: production aborts at the first non-bilateral step, so the longest non-bilateral run is 1 in every failure (see contact_loss_breakdown)",
            "conditional_success_given_entry": "use submode_stats[arm][submode].attempt_level (n_ok / n); committed-segment counts are survivor-biased and are no longer reported as entries",
            "success_by_path": "success includes runs rescued by production's own legacy analytic staged-slip retry; closed_loop[arm].success_by_path separates neural-slip completion from that rescue",
            "neural_fraction": "neural_step_frac counts committed steps; all_attempt_neural_step_frac also includes production-native rolled-back attempts (to_UP attempts with a support-side hint fall back to analytic under the domain gate)",
            "irreversible_contact_loss": "support-drop latch seen or the last committed post-step state non-bilateral (production aborts there, so recovery cannot be observed); no support-drop latch occurred in any run (contact_loss_breakdown)",
            "global_budget": "remaining_global_budget in boundaries is 4000 minus the committed index (reference offset only; production checks it once per correction cycle)",
            "z_scores": "computed vs each checkpoint's x_mu/x_sd; dims constant in training have x_sd clamped to 1e-3, so unmasked return_DOWN z-scores (hundreds) are an artefact of the clamp and not a distance in sigma",
        },
        "noise_control": {"description": "Oracle with iid Gaussian noise on to_UP rotation channels (normalised units)", "sigmas": [0.0005, 0.0016, 0.005]},
        "run_order": ["evaluate.py identity", "evaluate.py snap", "evaluate.py arms", "evaluate.py z", "evaluate.py noise", "evaluate.py mask", "evaluate.py zm", "diagnose.py", "evaluate.py ungated", "diagnose.py --ungated", "finalize.py"],
    }
    (OUT / "d22_repro_config.json").write_text(json.dumps(cfg, indent=1, default=float), encoding="utf8")
    print("written", (OUT / "d22_results.json").stat().st_size)


def ungated_closed_loop(eps: list[dict]) -> dict:
    """Domain gate OFF (D21 rotation networks also applied to variants outside their training support): diagnostic probe."""
    out: dict[str, Any] = {}
    for arm in ("A", "C", "D"):
        runs, fails = [], {}
        per_ep: dict[int, list] = {}
        for sd in an.SEEDS:
            for ep in range(len(eps)):
                with open(TMP / "runs_ungated" / f"E_{arm}_s{sd}_e{ep}.pkl", "rb") as f:
                    d = pickle.load(f)
                s_ = an.summarize(d)
                runs.append(s_["success"])
                per_ep.setdefault(ep, []).append(s_["success"])
                if not s_["success"]:
                    k = f"{s_['fail_phase']}/{s_['fail_reason']}"
                    fails[k] = fails.get(k, 0) + 1
        out[arm] = {"success": rate(runs), "failures": fails, "per_episode_success": {str(e): rate(v) for e, v in per_ep.items()}}
    return out


def pickle_dir_summary(d: Path) -> dict:
    from experiments.precision.d22_live_composition import partf
    return partf.summarize_dir(d)


if __name__ == "__main__":
    main()
