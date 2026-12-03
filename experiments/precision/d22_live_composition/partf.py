"""Summaries of the Part F matched-takeover pickles (all numbers computed from the stored per-step tapes)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d22_live_composition.analyze import state_row

Z_ABORT = None


def _stage_stats(t: dict, mask: np.ndarray) -> dict[str, Any]:
    stages = np.asarray(t["stage"])
    out: dict[str, Any] = {}
    for st in ("prelift", "rot", "settle"):
        idx = np.nonzero(mask & (stages == st))[0]
        if not len(idx):
            continue
        net = t["a_exec"][idx, 3:6].astype(float)
        exp = t["a_prod"][idx, 3:6].astype(float)
        nn, ne = np.linalg.norm(net, axis=1), np.linalg.norm(exp, axis=1)
        sel = ne > 1e-3
        w = np.linalg.norm(t["pre"][idx][:, 31:34], axis=1)
        r = {"rows": int(len(idx)), "rows_expert_active": int(sel.sum()),
             "mean_abs_net": float(nn.mean()), "mean_abs_expert": float(ne.mean()),
             "rms_diff": float(np.sqrt(((net - exp) ** 2).mean()))}
        if sel.sum() > 3:
            cos = (net[sel] * exp[sel]).sum(1) / (nn[sel] * ne[sel] + 1e-12)
            r["mean_cos_net_expert"] = float(cos.mean())
            r["frac_cos_negative"] = float((cos < 0).mean())
            r["gain_ratio_net_over_expert"] = float(nn[sel].sum() / ne[sel].sum())
            if np.std(nn) > 1e-9 and np.std(w) > 1e-9:
                r["corr_abs_net_vs_measured_omega"] = float(np.corrcoef(nn, w)[0, 1])
            if np.std(ne) > 1e-9 and np.std(w) > 1e-9:
                r["corr_abs_expert_vs_measured_omega"] = float(np.corrcoef(ne, w)[0, 1])
        r["measured_omega_mean"] = float(w.mean())
        r["measured_omega_first"] = float(w[0])
        r["measured_omega_last"] = float(w[-1])
        out[st] = r
    return out


def _traj_stats(t: dict) -> dict[str, Any]:
    n = t["n"]
    if not n:
        return {"n": 0}
    ang = np.asarray(t["ang"], float)
    ok = np.isfinite(ang)
    out: dict[str, Any] = {"n": n}
    if ok.any():
        k = int(np.nanargmin(ang))
        out["ang_start_deg"] = float(ang[ok][0])
        out["ang_min_deg"] = float(np.nanmin(ang))
        out["ang_min_step"] = k
        out["ang_end_deg"] = float(ang[ok][-1])
        out["ang_rise_after_min_deg"] = float(np.nanmax(ang[k:]) - np.nanmin(ang)) if k < n else 0.0
    brk = np.asarray(t["brk"], bool)
    out["brake_latched_steps"] = int(brk.sum())
    out["first_brake_step"] = int(np.argmax(brk)) if brk.any() else None
    z = t["pre"][:, 0] * 1e3
    out["obj_z_mm_start"], out["obj_z_mm_min"], out["obj_z_mm_end"] = float(z[0]), float(z.min()), float(z.max() if False else z[-1])
    out["fn_min"] = float(np.min(np.minimum(t["pre"][:, 2], t["pre"][:, 3])))
    nb = np.nonzero(~np.asarray(t["bil"], bool))[0]
    out["first_nonbilateral_step"] = int(nb[0]) if len(nb) else None
    out["time_s"] = float(n * 0.02)
    return out


def _slip_stats(t: dict) -> dict[str, Any]:
    nm = np.asarray(t["nmask"]) > 0
    out: dict[str, Any] = {}
    if nm.any():
        d = t["a_exec"][nm].astype(float) - t["a_prod"][nm].astype(float)
        out["rms_motion_err_neural_vs_expert"] = float(np.sqrt((d[:, 0:3] ** 2).mean()))
        out["rms_grip_err_neural_vs_expert"] = float(np.sqrt((d[:, 6] ** 2).mean()))
    n = t["n"]
    if n:
        fl = np.minimum(t["pre"][:, 2], t["pre"][:, 3])
        out["fn_min_over_rows"] = float(fl.min())
        out["fn_at_last_row_L_R"] = [float(t["pre"][-1, 2]), float(t["pre"][-1, 3])]
        out["grip_a_last"] = float(t["a_exec"][-1, 6])
        out["abs_v_along_mean_mm_s"] = float(np.mean(np.abs(t["pre"][:, 12])))
        out["dz_mm_start_end"] = [float(t["pre"][0, 15]), float(t["pre"][-1, 15])]
    return out


def summarize_case(c: dict) -> dict[str, Any]:
    arm, seed, ep, kind = c["case"]
    if c.get("error"):
        return {"case": list(c["case"]), "error": c["error"][-400:]}
    res: dict[str, Any] = {"case": {"arm": arm, "seed": seed, "ep": ep, "failure_kind": kind}, "primitive": c["phase"],
                           "orig_result": c["orig_result"], "entry_state": state_row(c["entry_pre"]) if c["entry_pre"] is not None else None,
                           "variants": {}}
    refs = {}
    for name, v in c["variants"].items():
        t = v["tape"]
        info = {"result": v["result"], "final_dz_mm": (v["final_err"] or {}).get("dz_mm"),
                "final_dtheta_deg": (v["final_err"] or {}).get("dtheta_deg"),
                "final_bilateral": (v["final_err"] or {}).get("bilateral"),
                "strict_survival": v["strict_survival"], "latched_any": v["latched_any"], "n_steps": v["n_steps"],
                "traj": _traj_stats(t), "neural_rows": int((np.asarray(t["nmask"]) > 0).sum())}
        if kind == "return" and t["n"]:
            nm = np.asarray(t["nmask"]) > 0
            info["rotation_vs_expert_by_stage_neural_rows"] = _stage_stats(t, nm)
            info["rotation_vs_expert_by_stage_all_rows"] = _stage_stats(t, np.ones(t["n"], bool))
        if kind == "slip" and t["n"]:
            info["slip"] = _slip_stats(t)
        ir = [iv for iv in t.get("invs", []) if iv["refs"]]
        refs[name] = ir[0]["refs"] if ir else None
        res["variants"][name] = info
    # latched-reference equality across providers (same entry capture => must match for a valid takeover)
    ks = [k for k, v in refs.items() if v]
    if len(ks) >= 2:
        a, b = refs[ks[0]], refs[ks[1]]
        res["latched_refs_equal_across_providers"] = bool(
            np.allclose(a["axis0"], b["axis0"]) and a["sign"] == b["sign"] and abs(a["ang0"] - b["ang0"]) < 1e-9)
        res["latched_refs"] = {"axis0": a["axis0"], "sign": a["sign"], "ang0_deg": a["ang0"], "variant": a["variant"]}
    return res


def summarize_dir(d: Path) -> dict[str, Any]:
    out = {}
    for f in sorted(d.glob("*.pkl")):
        with open(f, "rb") as fh:
            c = pickle.load(fh)
        out[f.stem] = summarize_case(c)
    return out
