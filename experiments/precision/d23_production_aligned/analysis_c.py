"""D23 Part C: contact-loss event diagnosis from the D20-local detailed logs (same runs as the Part B panel)."""

from __future__ import annotations

from typing import Any

import numpy as np

DT = 0.02
SIDE = ("L", "R")


def _side_info(snap: dict) -> dict[str, Any]:
    out = {}
    for sd in SIDE:
        cs = [c for c in snap["con"] if c[0] == sd]
        out[sd] = {"n": len(cs), "fn": float(sum(c[3] for c in cs)),
                   "pairs": sorted((int(c[1]), int(c[2])) for c in cs),
                   "dist_min": float(min((c[4] for c in cs), default=np.nan)),
                   "margin": float(np.mean([c[5] for c in cs])) if cs else np.nan,
                   "gap": float(snap["gap" + sd])}
    return out


def first_event(r: dict) -> dict[str, Any] | None:
    """Physical state immediately before / after the first non-bilateral state of a D20-local run."""
    bil = r["bil"]
    if bil.all():
        return None
    j = int(np.argmin(bil))            # first non-bilateral state index (state j = after action j-1)
    if j == 0:
        return {"j": 0, "entry_nonbilateral": True}
    log = r["log"]
    pc = log["pre_con"]
    before, after = _side_info(pc[j - 1]), _side_info(pc[j])
    lost = [sd for sd in SIDE if after[sd]["n"] == 0]
    A = r["acts"]
    mem = log["mem"]
    ev: dict[str, Any] = {"j": j, "step": j - 1, "t_s": j * DT, "lost_sides": lost}
    ev["before"], ev["after"] = before, after
    # normal-force history of the lost finger(s) over the preceding 5 states
    hist = {}
    for sd in SIDE:
        hist[sd] = [float(sum(c[3] for c in pc[i]["con"] if c[0] == sd)) for i in range(max(0, j - 5), j + 1)]
    ev["fn_hist_last6"] = hist
    ev["gap_hist_last6_mm"] = {sd: [float(pc[i]["gap" + sd]) * 1e3 for i in range(max(0, j - 5), j + 1)] for sd in SIDE}
    # separation / margin / geometry diagnostics for the lost side
    if lost:
        sd = lost[0]
        g_after = after[sd]["gap"]
        marg_before = before[sd]["margin"]
        ev["lost_gap_after_mm"] = g_after * 1e3
        ev["lost_margin_before_mm"] = marg_before * 1e3 if np.isfinite(marg_before) else None
        ev["lost_fn_before"] = before[sd]["fn"]
        ev["lost_dist_min_before_mm"] = before[sd]["dist_min"] * 1e3 if np.isfinite(before[sd]["dist_min"]) else None
        ev["pairs_before"], ev["pairs_after"] = before[sd]["pairs"], after[sd]["pairs"]
        other = "R" if sd == "L" else "L"
        ev["other_side_fn_before"], ev["other_side_fn_after"] = before[other]["fn"], after[other]["fn"]
        ev["n_contacts_before"] = before[sd]["n"]
        # contact geometry switching: set of finger-object geom pairs on the lost side changed before the event
        pj2 = {(c[1], c[2]) for c in pc[max(j - 2, 0)]["con"] if c[0] == sd}
        pj1 = {(c[1], c[2]) for c in pc[j - 1]["con"] if c[0] == sd}
        ev["pair_set_changed_before_event"] = bool(pj1 != pj2)
    # flicker: bilateral restored shortly after the event
    nb = len(bil)
    ev["bilateral_restored_within"] = {str(h): bool(bil[j + 1: j + 1 + h].any()) for h in (1, 3, 10, 25)}
    ev["nonbilateral_run_length"] = int(next((i for i in range(j, nb) if bil[i]), nb) - j)
    # actions around the event (grip level, increment, height-hold command / realised motion)
    k0 = max(0, j - 4)
    ev["grip_a"] = [float(A[k, 6]) for k in range(k0, min(j + 1, len(A)))]
    ev["grip_inc"] = [float(A[k, 6] - (A[k - 1, 6] if k > 0 else float(r["pre_mem_a"][0]))) for k in range(k0, min(j + 1, len(A)))]
    ev["mem_a_pre"] = [float(mem[k][2]) for k in range(k0, min(j + 1, len(mem)))]
    ev["fn_target_pre"] = [float(mem[k][0]) for k in range(k0, min(j + 1, len(mem)))]
    ev["height_cmd_vz_w_mm_s"] = [float(r["cmd_vzw"][k]) * 1e3 for k in range(k0, min(j + 1, len(r["cmd_vzw"])))]
    hz = r["hand_z"]
    ev["hand_vz_realised_mm_s"] = [float((hz[k + 1] - hz[k]) / DT) * 1e3 for k in range(k0, min(j, len(hz) - 1))]
    if lost:
        ev["lost_depth_hist_mm"] = _depth_hist(r, lost[0], j)
    ev["disp_mm"] = float(log["disp"][j])
    ev["vrel_norm_before"] = float(np.linalg.norm(log["vrel"][j - 1]))
    ev["signed_e_mm_before"] = [float(v) for v in log["esg"][j - 1]]
    # relative object/finger motion: object linear velocity (world) before/after
    ev["obj_lin_vel_before_mm_s"] = [float(v) * 1e3 for v in log["objv"][j - 1]]
    ev["obj_lin_vel_after_mm_s"] = [float(v) * 1e3 for v in log["objv"][j]]
    return ev


def _depth_hist(r: dict, sd: str, j: int, k: int = 6) -> list[float | None]:
    """Minimum signed contact distance [mm] of the finger-object contacts of one side over the last k states before j."""
    pc = r["log"]["pre_con"]
    out = []
    for i in range(max(0, j - k), j):
        d = [c[4] for c in pc[i]["con"] if c[0] == sd]
        out.append(float(min(d)) * 1e3 if d else None)
    return out


def classify(ev: dict, r: dict | None = None) -> str:
    """Mechanism of the first non-bilateral state from verified contact geometry (no force-threshold inference).

    actual_separation        : the geometric finger-object gap on the lost side is >= the contact activation margin
    contact_geometry_switch  : the set of finger/object geom pairs of the lost side changed just before the event
    penetration_closure      : lost-side contact depth shrank over the preceding states (net) and the contacts deactivate
                               (the predicate has no force threshold)
    abrupt_deactivation_nonzero_depth : all lost-side contacts vanish in one step although the depth had not shrunk
    suffix transient_flicker : bilateral contact is back within 3 steps, persistent otherwise
    """
    if ev is None:
        return "none"
    if ev.get("entry_nonbilateral"):
        return "entry_nonbilateral"
    if not ev["lost_sides"]:
        return "other"
    gap_mm, marg_mm = ev["lost_gap_after_mm"], ev["lost_margin_before_mm"]
    restored = ev["bilateral_restored_within"]
    base = "transient_flicker" if (restored["1"] or restored["3"]) else "persistent"
    if marg_mm is not None and gap_mm >= marg_mm - 1e-6:
        return f"{base}|actual_separation"
    if ev.get("pair_set_changed_before_event"):
        return f"{base}|contact_geometry_switch"
    dh = ev.get("lost_depth_hist_mm")
    v = [x for x in (dh or []) if x is not None]
    if len(v) >= 4 and v[-1] > -0.1 and (v[-2] - v[0]) > 0:
        # signed contact distance of the lost side moved towards zero over the preceding states
        return f"{base}|penetration_closure"
    return f"{base}|abrupt_deactivation_nonzero_depth"


def window_stats(r: dict, n: int = 40) -> dict[str, Any]:
    """Per-run contact statistics of the first n slip states (actual contacts, not force thresholds)."""
    pc = r["log"]["pre_con"][:n]
    fnL = np.array([sum(c[3] for c in s["con"] if c[0] == "L") for s in pc])
    fnR = np.array([sum(c[3] for c in s["con"] if c[0] == "R") for s in pc])
    nL = np.array([sum(1 for c in s["con"] if c[0] == "L") for s in pc])
    nR = np.array([sum(1 for c in s["con"] if c[0] == "R") for s in pc])
    dL = np.array([min([c[4] for c in s["con"] if c[0] == "L"], default=np.nan) for s in pc]) * 1e3
    dR = np.array([min([c[4] for c in s["con"] if c[0] == "R"], default=np.nan) for s in pc]) * 1e3
    fmin = np.minimum(fnL, fnR)
    k = int(np.argmin(fmin))
    return {"min_finger_fn_N": float(fmin.min()), "step_of_min_fn": k,
            "min_contacts_per_side": int(min(nL.min(), nR.min())),
            "min_abs_contact_distance_mm": float(np.nanmin(np.abs(np.concatenate([dL, dR])))) if np.isfinite(np.concatenate([dL, dR])).any() else None,
            "fn_at_step10_L": float(fnL[min(10, len(fnL) - 1)]), "fn_at_step10_R": float(fnR[min(10, len(fnR) - 1)])}
