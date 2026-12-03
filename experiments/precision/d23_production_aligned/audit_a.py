"""D23 Part A: programmatic protocol audit (D20 local vs D21 takeover vs D22 production slip execution)."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.precision.d23_production_aligned.paths import D23_TMP  # noqa: E402


def constants() -> dict[str, Any]:
    from data_generation.oracles.precision.mechanics.dual_loop import ForcePController
    from data_generation.oracles.precision.state import (
        A0_SLIP, FN_INIT, FN_MAX, FN_MIN, FORCE_DA, FORCE_KP, SLIP_KN, V_SLIP,
    )
    from experiments.precision.d18_slip_dagger.dualloop_local import LocalSlipDualLoop, make_slip_goal
    from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
    from experiments.precision.d20_structured_feedback.common import A_MAX, A_MIN, DA_MAX, MAX_SLIP_STEPS

    fc = ForcePController()
    loc = LocalSlipDualLoop()
    g = make_slip_goal(8.0)
    cfg = production_cfg()
    out = {
        "ForcePController_class_default": {"a_min": float(fc.a_min), "a_max": float(fc.a_max), "da_max": float(fc.da_max)},
        "production_slip_controller_explicit": {"a_min": -0.80, "a_max": 1.0, "da_max": float(FORCE_DA), "kp": float(FORCE_KP),
                                                "source": "axial_sliding.run_goal_aware_axial_slip line 345 (explicit a_min=-0.80)"},
        "D20_local_controller": {"a_min": float(loc.ctl.force.a_min), "a_max": float(loc.ctl.force.a_max),
                                 "da_max": float(loc.ctl.force.da_max)},
        "D20_execute_bounds": {"A_MIN": float(A_MIN), "A_MAX": float(A_MAX), "DA_MAX": float(DA_MAX)},
        "slip_memory_init": {"a0": float(A0_SLIP), "fn_init": float(FN_INIT), "fn_min": float(FN_MIN), "fn_max": float(FN_MAX),
                             "kn": float(SLIP_KN), "v_slip": float(V_SLIP)},
        "D20_MAX_SLIP_STEPS": int(MAX_SLIP_STEPS),
        "D20_make_slip_goal": {"max_safe_travel_mm": float(g.max_safe_travel_mm), "max_duration_s": float(g.max_duration_s),
                               "axis_tol_mm": float(g.axis_tol_mm), "target_signed_mm": g.target_signed_mm,
                               "use_euclidean_stop": bool(g.use_euclidean_stop)},
    }
    for k in ("global_action_budget", "max_total_actions", "action_budget"):
        if hasattr(cfg, k):
            out["production_cfg_" + k] = getattr(cfg, k)
    return out


def bound_activity(paths: list[Path]) -> dict[str, Any]:
    """Is the -0.85 vs -0.80 grip lower bound ever active in a slip rollout (production runs + local panel)?"""
    n_rows = 0
    live_amin = []
    gmin = 9.0
    at_bound = 0
    below = 0
    near_085 = 0
    n_runs = 0
    for p in paths:
        r = pickle.loads(p.read_bytes())
        if r.get("error"):
            continue
        n_runs += 1
        if "sub" in r:   # whole-skill run
            sub = np.asarray(r["sub"])
            m = sub == "dzIn_slip_dualloop"
            g = r["a_exec"][m, 6].astype(float)
            am = r["amin"][m]
        else:            # local panel runs
            g = (r["a_exec"][:, 6] if "a_exec" in r else r["acts"][:, 6]).astype(float)
            am = r.get("amin", np.array([]))
        if len(g) == 0:
            continue
        n_rows += len(g)
        gmin = min(gmin, float(g.min()))
        at_bound += int(np.sum(np.abs(g + 0.80) < 1e-5))
        below += int(np.sum(g < -0.80 - 1e-6))
        near_085 += int(np.sum(g < -0.75))
        if len(am):
            live_amin.append(float(np.nanmin(am)))
    return {"n_runs": n_runs, "n_slip_rows": n_rows, "min_executed_grip": gmin, "rows_at_-0.80_bound": at_bound,
            "rows_below_-0.80": below, "rows_below_-0.75": near_085,
            "live_controller_a_min_observed": sorted(set(round(v, 6) for v in live_amin))}


def entry_equivalence() -> dict[str, Any]:
    """D20 restart state (recorded D15 capture + restore_ic) vs the live committed production entry (blob capture)."""
    from data_generation.oracles.precision.mechanics.dual_loop import sample_state
    from envs.simulation.capture import restore_capture
    from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import select_restart_panel
    from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys
    from experiments.precision.d20_structured_feedback.part_e_closed_loop import D17_DATASET_DIR
    from experiments.precision.d18_slip_dagger.dualloop_local import restore_d18_ic
    from experiments.precision.d20_structured_feedback.part_e_closed_loop import _load_val_episode_data
    from experiments.precision.d23_production_aligned import local23 as L
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics

    norm = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"]
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map

    L._G["env"], L._G["ent_cache"], L._G["blob0"] = env, {}, {}
    L._G["defaults"], L._G["pm"] = defaults, load_ic_path_map()
    rows = {r["traj_id"]: r for r in L.entry_index() if r["tag"] == "O" and r["split"] == "val" and r["kind"] == "slip"
            and r["committed"]}
    out = []
    for it in panel:
        z, caps = _load_val_episode_data(it, norm)
        tr = int(it["t_restart"])
        restore_d18_ic(env, caps[tr], it["traj_id"], defaults)
        rp20 = extract_raw_phys(env.sim)
        q20, v20 = np.array(env.sim.data.qpos, float), np.array(env.sim.data.qvel, float)
        s20 = sample_state(env.sim)
        row = rows.get(it["traj_id"])
        if row is None:
            out.append({"traj_id": it["traj_id"], "live_entry": None})
            continue
        e = L.get_entry(row["src"], row["idx"])
        L.set_dynamics(env, it["traj_id"])
        restore_capture(env, e["blob"]["capture"])
        rpl = extract_raw_phys(env.sim)
        ql, vl = np.array(env.sim.data.qpos, float), np.array(env.sim.data.qvel, float)
        sl = sample_state(env.sim)
        zl = e["kw"].get("z_ref")
        zl = float(env.sim.data.xpos[env.sim.ids.object_body][2]) if zl is None else float(zl)
        out.append({
            "traj_id": it["traj_id"], "t_restart_d20": tr, "tape_len_live_entry": int(row["tape_len"]),
            "max_abs_raw_phys_d20restore_vs_live": float(np.max(np.abs(rp20 - rpl))),
            "max_abs_raw_phys_recorded_vs_live": float(np.max(np.abs(np.asarray(z["raw_phys"][tr], np.float32) - rpl))),
            "max_abs_qpos": float(np.max(np.abs(q20 - ql))), "max_abs_qvel": float(np.max(np.abs(v20 - vl))),
            "fn_tot_d20restore": float(s20["fn_tot"]), "fn_tot_live": float(sl["fn_tot"]),
            "bilateral_d20restore": bool(s20["bilateral"]), "bilateral_live": bool(sl["bilateral"]),
            "prev_action_max_abs_diff": float(np.max(np.abs(np.asarray(z["prev_actions"][tr], np.float32) - e["prev"]))),
            "z_ref_d20": float(z["raw_ref"][tr][1]), "z_ref_live": zl,
            "slip_axis_tol_mm_d20": float(z["raw_ref"][tr][17]), "tol_live": float(e["kw"]["goal"].axis_tol_mm),
        })
    return {"items": out}


if __name__ == "__main__":
    print(json.dumps(constants(), indent=1))
