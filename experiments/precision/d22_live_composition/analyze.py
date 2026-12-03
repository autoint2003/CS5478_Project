"""D22 aggregation: Parts D (closed loop), E (boundary shift), coverage. Every reported number is computed here."""

from __future__ import annotations

import itertools
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
TMP = ROOT / "results" / "experiments" / "d22_live_composition" / "_tmp" / "runs"
SEEDS = (20, 21, 22)
NEURAL = ("to_UP", "slip_dualloop", "return_DOWN")
GLOBAL_BUDGET = 4000  # production_cfg().global_action_budget; only a reference offset (diffs vs Oracle are unaffected)
I = dict(obj_z=0, hand_z=1, fnL=2, fnR=3, v_along=12, e=slice(13, 16), w_rel=slice(16, 19), hand_x=slice(19, 22),
         u_open=slice(22, 25), u_obj=slice(25, 28), hand_w=slice(31, 34), fn_tot=42, bil=43)

_SUBCACHE: dict[str, str] = {}


def submode_of(label: str) -> str:
    if label not in _SUBCACHE:
        from experiments.precision.d22_live_composition.engine import submode_of as f
        _SUBCACHE[label] = f(label)
    return _SUBCACHE[label]


def load(arm: str, seed: int, ep: int) -> dict | None:
    f = TMP / f"E_{arm}_s{seed}_e{ep}.pkl"
    if not f.exists():
        return None
    with open(f, "rb") as fh:
        return pickle.load(fh)


def ang(u, v) -> float:
    u, v = np.asarray(u, float), np.asarray(v, float)
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def segments(d: dict) -> list[tuple[str, int, int]]:
    out, i = [], 0
    sm = [submode_of(s) for s in d["sub"]]
    for k, g in itertools.groupby(sm):
        n = len(list(g))
        out.append((k, i, i + n))
        i += n
    return out


def longest_false_run(b: np.ndarray) -> int:
    best = cur = 0
    for x in b:
        cur = cur + 1 if not x else 0
        best = max(best, cur)
    return best


def popcount(a: np.ndarray) -> np.ndarray:
    return np.array([bin(int(x)).count("1") for x in a], np.int64)


def summarize(d: dict) -> dict[str, Any]:
    sk = d["skill"]
    n = d["n"]
    segs = segments(d)
    ok = bool(sk and sk["ok"])
    fe = d["final_err"] or {}
    nonprobe_rb = [r for r in d["rb"] if r["n_nonprobe"] > 0]
    probe_rb = [r for r in d["rb"] if r["n_nonprobe"] == 0]
    last_sub = segs[-1][0] if segs else None
    pc = popcount(d["nmask"])
    out = {
        "success": ok,
        "strict_survival": bool(d["bil"].all()),
        "tol5_survival": bool(longest_false_run(d["bil"]) <= 5),
        "max_nonbilateral_run": int(longest_false_run(d["bil"])),
        # production aborts at the first non-bilateral step, so contact loss is "unrecovered" iff the last committed post-step state is
        # non-bilateral (same sample_state criterion as strict survival; measure_errors()['bilateral'] disagrees in 3 runs)
        "irreversible_loss": bool(d["lat"].any() or (n > 0 and not d["bil"][-1])),
        "final_dz_mm": fe.get("dz_mm"), "final_dtheta_deg": fe.get("dtheta_deg"), "final_epos_mm": fe.get("e_pos_mm"),
        "steps": int(n), "submode_seq": [k for k, _, _ in segs],
        "retries": max(0, len(d["dz_calls"]) - 1),
        "rollbacks_total": len(d["rb"]), "rollbacks_probe": len(probe_rb), "rollbacks_production_attempt": len(nonprobe_rb),
        "rolled_back_steps_attempt": int(sum(r["n_nonprobe"] for r in nonprobe_rb)),
        "fail_phase": None if ok else (sk or {}).get("phase"), "fail_reason": None if ok else (sk or {}).get("reason"),
        "fail_committed_submode": None if ok else last_sub,
        "neural_step_frac": float(np.mean(d["nmask"] > 0)) if n else 0.0,
        "neural_channel_frac": float(pc.sum() / (7.0 * n)) if n else 0.0,
        "desync": d["desync"], "unknown_restore": d["unknown_restore"], "wall_s": d["wall_s"],
        "first_attempt_ok": bool(d["dz_calls"][0]["ok"]) if d["dz_calls"] else None,
        "first_attempt_reason": d["dz_calls"][0].get("reason") if d["dz_calls"] else None,
        "first_attempt_phase": d["dz_calls"][0].get("phase") if d["dz_calls"] else None,
    }
    seq = out["submode_seq"]
    out["neural_slip_completed"] = bool(ok and "slip_dualloop" in seq)
    out["legacy_rescue"] = bool(ok and "slip_dualloop" not in seq)      # success via production's own analytic staged-slip retry
    out["support_drop_latched"] = bool(d["lat"].any())
    out["final_nonbilateral"] = bool(n > 0 and not d["bil"][-1])
    out["final_nonbilateral_measure_errors"] = bool(not fe.get("bilateral", True))
    ffp = None
    for iv in d["invs"]:
        ph = iv["phase"]
        isp = iv["kind"] == "slip" or ((ph.startswith("dzIn_to_UP") or ph.startswith("dzIn_return_DOWN")) and iv["n_steps"] > 0)
        if isp and iv["result"] is not None and not bool(iv["result"].get("ok")):
            ffp = "slip_dualloop" if iv["kind"] == "slip" else ph       # keep the LAST failing neural-domain primitive
    out["last_failed_primitive"] = ffp if not ok else None
    out["failed_primitive_count"] = int(sum(1 for iv in d["invs"] if iv["result"] is not None and not bool(iv["result"].get("ok"))
                                            and (iv["kind"] == "slip" or iv["phase"].startswith(("dzIn_to_UP", "dzIn_return_DOWN")))))
    # all attempts (committed + production-native rolled-back attempts): neural coverage is not only a committed-step property
    gh_sub = [s for g in d.get("ghost", []) for s in g["sub"]]
    gh_nm = np.concatenate([g["nmask"] for g in d.get("ghost", [])]) if d.get("ghost") else np.zeros(0, np.int32)
    out["all_attempt_steps"] = int(n + len(gh_sub))
    out["all_attempt_neural_steps"] = int((d["nmask"] > 0).sum() + (gh_nm > 0).sum())
    # per submode: committed steps, neural steps, fallback labels
    for sm in NEURAL:
        idx = np.concatenate([np.arange(a, b) for k, a, b in segs if k == sm]) if any(k == sm for k, _, _ in segs) else np.zeros(0, int)
        out[f"{sm}_steps"] = int(len(idx))
        out[f"{sm}_neural_steps"] = int((d["nmask"][idx] > 0).sum()) if len(idx) else 0
        gi = [i for i, s_ in enumerate(gh_sub) if submode_of(s_) == sm]
        out[f"{sm}_all_attempt_steps"] = int(len(idx) + len(gi))
        out[f"{sm}_all_attempt_neural_steps"] = int(out[f"{sm}_neural_steps"] + ((gh_nm[gi] > 0).sum() if gi else 0))
    return out


def invocation_stats(d: dict) -> dict[str, dict]:
    """Conditional primitive success given entry (all invocations, incl. those inside production-native rollbacks)."""
    res: dict[str, dict] = {}
    for iv in d["invs"]:
        ph = iv["phase"]
        if iv["kind"] == "slip":
            key = "slip_dualloop"
        elif ph.startswith("dzIn_to_UP"):
            key = "to_UP"
        elif ph.startswith("dzIn_return_DOWN"):
            key = "return_DOWN"
        else:
            continue
        if iv["kind"] != "slip" and iv["n_steps"] == 0:
            continue  # probe-only invocation
        r = res.setdefault(key, {"entries": 0, "ok": 0, "committed_entries": 0, "committed_ok": 0})
        okv = bool((iv["result"] or {}).get("ok"))
        r["entries"] += 1
        r["ok"] += int(okv)
        if iv["in_tape"] or (iv["kind"] == "slip" and iv["result"] is not None and okv):
            r["committed_entries"] += 1
            r["committed_ok"] += int(okv)
    return res


def state_row(pre: np.ndarray) -> dict[str, float]:
    return {
        "obj_z_mm": float(pre[I["obj_z"]] * 1e3), "hand_z_mm": float(pre[I["hand_z"]] * 1e3),
        "dx_mm": float(pre[13]), "dy_mm": float(pre[14]), "dz_mm": float(pre[15]),
        "fn_L": float(pre[I["fnL"]]), "fn_R": float(pre[I["fnR"]]), "fn_tot": float(pre[I["fn_tot"]]),
        "v_along_mm_s": float(pre[I["v_along"]]), "w_rel": float(np.linalg.norm(pre[I["w_rel"]])),
        "hand_w": float(np.linalg.norm(pre[I["hand_w"]])), "hand_open_z": float(pre[24]),
        "bilateral": float(pre[I["bil"]]),
    }


def seg_stats(d: dict, sm: str) -> dict | None:
    sg = [(a, b) for k, a, b in segments(d) if k == sm]
    if not sg:
        return None
    a0, b0 = sg[0][0], sg[0][1]
    ia = np.concatenate([np.arange(a, b) for a, b in sg])
    pre = d["pre"][ia]
    exit_pre = d["pre"][sg[-1][1]] if sg[-1][1] < d["n"] else None
    dt = float(np.median(np.diff(d["t"]))) if d["n"] > 1 else 0.02
    bil = d["bil"][ia]
    return {
        "entry": state_row(d["pre"][a0]), "exit": state_row(exit_pre) if exit_pre is not None else None,
        "steps": int(len(ia)), "time_s": float(len(ia) * dt),
        "fn_L_mean": float(np.mean(pre[:, I["fnL"]])), "fn_R_mean": float(np.mean(pre[:, I["fnR"]])),
        "fn_min": float(np.min(np.minimum(pre[:, I["fnL"]], pre[:, I["fnR"]]))),
        "fn_tot_mean": float(np.mean(pre[:, I["fn_tot"]])),
        "abs_v_along_mean_mm_s": float(np.mean(np.abs(pre[:, I["v_along"]]))),
        "abs_v_along_p95_mm_s": float(np.percentile(np.abs(pre[:, I["v_along"]]), 95)),
        "bilateral_frac": float(np.mean(bil)), "zmax_mean": float(np.nanmean(d["zmax"][ia])) if np.isfinite(d["zmax"][ia]).any() else None,
    }


BOUNDS = (
    ("to_UP->pre_slip_hold", "first", "pre_slip_hold"),
    ("pre_slip_hold->slip_dualloop", "first", "slip_dualloop"),
    ("slip_dualloop->brake/regrip", "after_last", "slip_dualloop"),
    ("exit_hold->return_DOWN", "first", "return_DOWN"),
    ("return_DOWN->exit_settle", "first", "exit_settle"),
)


def boundary(d: dict, how: str, sm: str) -> dict | None:
    segs = segments(d)
    cand = [(a, b) for k, a, b in segs if k == sm]
    if not cand:
        return None
    if how == "first":
        i = cand[0][0]
    else:
        i = cand[-1][1]
        if i >= d["n"]:
            return None
    pre = d["pre"][i]
    nxt_sub = submode_of(d["sub"][i])
    st = state_row(pre)
    st.update({"idx": int(i), "remaining_global_budget": int(GLOBAL_BUDGET - i), "sim_t": float(d["t"][i] - d["t"][0]),
               "next_submode": nxt_sub, "mem": d["mem"][i].tolist() if np.isfinite(d["mem"][i]).all() else None,
               "hand_x": pre[I["hand_x"]].tolist(), "u_open": pre[I["u_open"]].tolist(), "u_obj": pre[I["u_obj"]].tolist(),
               "zmax": float(d["zmax"][i]) if np.isfinite(d["zmax"][i]) else None})
    # latched rotation reference of the committed primitive that owns the next block (to_UP / return_DOWN)
    key = "dzIn_return_DOWN" if sm in ("return_DOWN", "exit_settle") else "dzIn_to_UP"
    if sm in ("return_DOWN", "exit_settle"):
        owners = [iv for iv in d["invs"] if iv["in_tape"] and iv["phase"].startswith("dzIn_return_DOWN")]
    else:
        owners = [iv for iv in d["invs"] if iv["in_tape"] and iv["phase"].startswith("dzIn_to_UP")]
    st["ref"] = owners[-1]["refs"] if owners else None
    del key
    return st


def boundary_diff(a: dict, o: dict) -> dict[str, float]:
    """arm boundary state minus Raw Oracle boundary state (same episode)."""
    r = {k: a[k] - o[k] for k in ("obj_z_mm", "hand_z_mm", "dx_mm", "dy_mm", "dz_mm", "fn_L", "fn_R", "fn_tot",
                                  "v_along_mm_s", "w_rel", "hand_w", "hand_open_z", "remaining_global_budget", "sim_t")}
    r["hand_x_ang_deg"] = ang(a["hand_x"], o["hand_x"])
    r["u_open_ang_deg"] = ang(a["u_open"], o["u_open"])
    r["u_obj_ang_deg"] = ang(a["u_obj"], o["u_obj"])
    r["bilateral_diff"] = a["bilateral"] - o["bilateral"]
    if a["mem"] and o["mem"]:
        for j, nm in enumerate(("fn_target", "fn_filt", "grip_a", "stick", "slip")):
            r["mem_" + nm] = a["mem"][j] - o["mem"][j]
    if a["ref"] and o["ref"] and np.linalg.norm(a["ref"]["axis0"]) > 1e-6 and np.linalg.norm(o["ref"]["axis0"]) > 1e-6:
        r["ref_axis_ang_deg"] = ang(a["ref"]["axis0"], o["ref"]["axis0"])
        r["ref_sign_equal"] = float(a["ref"]["sign"] == o["ref"]["sign"])
        r["ref_ang0_diff_deg"] = float(a["ref"]["ang0"] - o["ref"]["ang0"])
    return r


def agg(vals: list[float]) -> dict[str, float]:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "p95_abs": float(np.percentile(np.abs(v), 95)),
            "max_abs": float(np.max(np.abs(v))), "min": float(v.min()), "max": float(v.max())}
