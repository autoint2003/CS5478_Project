"""Part I — Matched P vs R0 evaluation (detach + collision panels)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.precision.c3_interception_learn.execute import execute_candidate  # noqa: E402
from experiments.precision.c3_interception_learn.params import original_p_candidate  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import EVAL_ROOTS_TARGET, GAMMA, R0_CKPT, R0_OUT  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from training.recovery_execution import restore_ballistic  # noqa: E402
from envs.outcomes.ground_drop import arm, restore_state as restore_drop  # noqa: E402


def _agg(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    def rate(k):
        return float(np.mean([bool(r.get(k)) for r in rows]))
    rec = [r for r in rows if r.get("airborne_recatch")]
    return {
        "n": len(rows),
        "airborne_recatch": rate("airborne_recatch"),
        "stable_recatch": rate("stable_recatch"),
        "lift_success": rate("lift_success"),
        "survival_12s": rate("survival_12s"),
        "retention_no_detach": rate("retention_no_detach"),
        "survival_given_recatch": float(np.mean([r["survival_12s"] for r in rec])) if rec else None,
        "drop_before_recatch": float(np.mean([r.get("drop_stage") == "before_recatch" for r in rows])),
        "drop_after_recatch": float(np.mean([r.get("drop_stage") == "stabilize" for r in rows])),
        "drop_lift_hold": float(np.mean([r.get("drop_stage") in ("lift", "hold") for r in rows])),
        "t_first_contact_mean": float(np.nanmean([r["t_first_contact"] for r in rows if r.get("t_first_contact") is not None])) if any(r.get("t_first_contact") is not None for r in rows) else None,
        "t_effective_bil_mean": float(np.nanmean([r["t_effective_bil"] for r in rows if r.get("t_effective_bil") is not None])) if any(r.get("t_effective_bil") is not None for r in rows) else None,
        "v_rel_at_contact_mean": float(np.nanmean([r["v_rel_at_contact"] for r in rows if r.get("v_rel_at_contact") is not None])) if any(r.get("v_rel_at_contact") is not None for r in rows) else None,
        "infer_ms_mean": float(np.mean([r["infer_ms"] for r in rows if r.get("infer_ms") is not None])) if any(r.get("infer_ms") is not None for r in rows) else None,
        "sat_frac_mean": float(np.mean([r["sat_frac"] for r in rows if r.get("sat_frac") is not None])) if any(r.get("sat_frac") is not None for r in rows) else None,
    }


def paired(a_rows, b_rows, key="survival_12s"):
    am = {r["ic_id"]: r for r in a_rows}
    bm = {r["ic_id"]: r for r in b_rows}
    keys = sorted(set(am) & set(bm))
    rescue = reg = both = neither = 0
    for k in keys:
        a, b = bool(am[k].get(key)), bool(bm[k].get(key))
        if b and not a:
            rescue += 1
        elif a and not b:
            reg += 1
        elif a and b:
            both += 1
        else:
            neither += 1
    return {"n": len(keys), "rescue": rescue, "regression": reg, "both_ok": both, "both_fail": neither}


def run_r0(env: DirectRecatchEnv, agent: SACAgent, entries: list[dict]) -> list[dict]:
    rows = []
    for e in entries:
        obs, _ = env.reset(e)
        done = False
        info = {}
        sats = []
        infer = []
        while not done:
            t0 = time.perf_counter()
            a = agent.act(obs, deterministic=True, update_norm=False)
            infer.append((time.perf_counter() - t0) * 1000)
            sats.append(float(np.mean(np.abs(a) >= 0.999)))
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        rows.append({
            "ic_id": e["ic_id"],
            "arm": "R0",
            "airborne_recatch": bool(info.get("airborne_recatch")),
            "stable_recatch": bool(info.get("stable_recatch")),
            "lift_success": bool(info.get("lift_success")),
            "survival_12s": bool(info.get("survival_12s")),
            "retention_no_detach": bool(info.get("retention_no_detach")),
            "drop_stage": info.get("drop_stage"),
            "t_first_contact": info.get("t_first_contact"),
            "t_effective_bil": info.get("t_effective_bil"),
            "v_rel_at_contact": info.get("v_rel_at_contact"),
            "infer_ms": float(np.mean(infer)) if infer else None,
            "sat_frac": float(np.mean(sats)) if sats else None,
            "opening_trace_end": env.opening_trace[-1] if env.opening_trace else None,
            "opening_trace_min": float(np.min(env.opening_trace)) if env.opening_trace else None,
            "opening_trace_max": float(np.max(env.opening_trace)) if env.opening_trace else None,
        })
    return rows


def run_p(sim, entries: list[dict]) -> list[dict]:
    """Frozen C3 causal P + analytic A on matched snaps (detach or collision)."""
    rows = []
    for e in entries:
        restore_ballistic(sim, e["snap"])
        restore_drop(sim, None)
        arm(sim)
        params, _, _ = original_p_candidate(sim)
        out = execute_candidate(sim, e["snap"], e["ref"], params, run_survival=True)
        rows.append({
            "ic_id": e["ic_id"],
            "arm": "P",
            "airborne_recatch": bool(out.get("airborne_recatch")),
            "stable_recatch": bool(out.get("stable_recatch")),
            "lift_success": bool(out.get("lift_success")),
            "survival_12s": bool(out.get("survival_12s")),
            "retention_no_detach": bool(out.get("mechanism") in ("POST_IMPACT_GRASP_PRESERVATION", "NO_DETACH_PRESERVATION")),
            "drop_stage": out.get("drop_stage"),
            "t_first_contact": out.get("t_first_contact_s"),
            "t_effective_bil": out.get("t_airborne_recatch_s"),
            "v_rel_at_contact": out.get("v_rel_at_contact"),
            "infer_ms": None,
            "sat_frac": None,
        })
    return rows


def fresh_roots(exclude: set[str], n: int) -> list[dict]:
    sealed = set(SEALED_P64_C_TAGS)
    roots = load_roots(limit=None, seed=9090)
    cand = [r for r in roots if r["ic_id"] not in sealed and r["ic_id"] not in exclude and not r.get("was_accepted_expert")]
    rng = np.random.default_rng(9090)
    rng.shuffle(cand)
    out = []
    for r in cand[:n]:
        out.append({
            "ic_id": r["ic_id"],
            "snap": r["snap"],
            "ref": r["ref"],
            "level": "fresh_collision",
            "synthetic": False,
            "force_detached": False,
            "source": "fresh_physical",
        })
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R0_OUT.mkdir(parents=True, exist_ok=True)
    # pick best seed-20 ckpt (or last)
    ckpt = R0_CKPT / "r0_seed20_best.pt"
    if not ckpt.is_file():
        ckpt = R0_CKPT / "r0_seed20_last.pt"
    agent = None
    if ckpt.is_file():
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        cfg = SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA)
        agent = SACAgent(cfg, device=device)
        agent.load(str(ckpt))

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)

    # Panels: L* may include labeled synthetic curriculum states; collision/fresh are physical-only.
    panels = {}
    for lv in ("L0", "L1", "L2", "L3"):
        panels[f"{lv}_dev"] = list(load_split(lv, "dev"))
        panels[f"{lv}_hold"] = list(load_split(lv, "hold"))
    panels["collision"] = load_collision()[:32]

    # Fresh locked panel: exclude curriculum/collision by donor (not synthetic ic_id tags)
    exclude = set()
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            exclude |= {e.get("donor", e["ic_id"]) for e in load_split(lv, sp)}
    exclude |= {e.get("donor", e["ic_id"]) for e in load_collision()}
    panels["fresh"] = fresh_roots(exclude, EVAL_ROOTS_TARGET)

    results = {"checkpoint": None if ckpt is None else str(ckpt).replace("\\", "/"), "panels": {}}
    for name, entries in panels.items():
        if not entries:
            results["panels"][name] = {"P": {"n": 0}, "R0": {"n": 0}}
            continue
        # one entry per ic_id
        by = {}
        for e in entries:
            by.setdefault(e["ic_id"], e)
        entries = list(by.values())
        print(json.dumps({"panel": name, "n": len(entries)}), flush=True)
        p_rows = run_p(sim, entries)
        r_rows = run_r0(env, agent, entries) if agent is not None else []
        results["panels"][name] = {
            "P": _agg(p_rows),
            "R0": _agg(r_rows),
            "paired_stable": paired(p_rows, r_rows, "stable_recatch") if r_rows else None,
            "paired_survival": paired(p_rows, r_rows, "survival_12s") if r_rows else None,
            "n_unique_ics": len(entries),
        }
        print(name, results["panels"][name]["P"], results["panels"][name]["R0"], flush=True)

    (R0_OUT / "eval_summary.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({"wrote": "eval_summary.json"}, indent=1))


if __name__ == "__main__":
    main()
