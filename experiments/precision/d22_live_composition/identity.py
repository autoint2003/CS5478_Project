"""D22 Part A: A1 unit/assembly tests (pure functions, no sim) and A3 identity-gate aggregation."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
TMP = ROOT / "results" / "experiments" / "d22_live_composition" / "_tmp" / "runs"


def a1_units() -> dict:
    from controllers.recovery.action_map import AIRBORNE_V3, W_MAX, hand_translation, map_action
    from data_generation.oracles.precision.mechanics.dual_loop import DualLoopController, make_action
    from experiments.precision.d20_structured_feedback.common import A_MAX, A_MIN, DA_MAX, grip_execute
    from experiments.precision.d21_structured_orientation.common import D21_CKPT, load_ckpt
    from experiments.precision.d20_structured_feedback.common import D20_CKPT, load_ckpt as load_d20

    rng = np.random.default_rng(0)
    out: dict = {"W_MAX": float(W_MAX)}
    # (1) rotation: normalised -> physical -> normalised round trip, exactly one W_MAX division
    maxerr_rt, maxerr_map, maxerr_double = 0.0, 0.0, 0.0
    for _ in range(2000):
        net = rng.uniform(-1, 1, 3)                       # network output (normalised)
        w_phys = net * W_MAX                              # shadow API unit (rad/s)
        a = make_action([0, 0, 0], w_phys, 0.0)
        maxerr_rt = max(maxerr_rt, float(np.max(np.abs(a[3:6] - net.astype(np.float32)))))
        rd = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        m = map_action(a, rd, np.eye(3), AIRBORNE_V3)
        maxerr_map = max(maxerr_map, float(np.max(np.abs(m["w_world"] - rd @ w_phys))))
        bad = make_action([0, 0, 0], net, 0.0)            # the D21 bug: normalised value passed as rad/s
        maxerr_double = max(maxerr_double, float(np.max(np.abs(bad[3:6] * W_MAX - w_phys))))
    out["rot_roundtrip_max_err"] = maxerr_rt
    out["rot_map_action_w_world_max_err"] = maxerr_map
    out["double_normalisation_bug_detectable_err"] = maxerr_double   # >> 0 => the identity gate would expose it
    # (2) translation: asymmetric hand-frame z normalisation
    vz = np.array([-1.0, -0.5, 0.0, 1.9, 3.8])
    errs = []
    for v in vz:
        a = make_action([0.1, -0.1, v], [0, 0, 0], 0.0)
        errs.append(float(hand_translation(a, AIRBORNE_V3)[2] - v))
    out["vz_asym_pos_scale"] = 3.8
    out["vz_asym_neg_scale"] = 1.0
    out["vz_roundtrip_max_err"] = float(np.max(np.abs(errs)))
    hz = hand_translation(np.array([0, 0, 1, 0, 0, 0, 0], float), AIRBORNE_V3)[2]
    lz = hand_translation(np.array([0, 0, -1, 0, 0, 0, 0], float), AIRBORNE_V3)[2]
    out["vz_plus1_phys"], out["vz_minus1_phys"] = float(hz), float(lz)
    # (3) grip: bounds and increment limits vs production controller constants
    ctl = DualLoopController()
    out["grip_prod_a_min"], out["grip_prod_a_max"] = float(ctl.force.a_min), float(ctl.force.a_max)
    out["grip_prod_da_max"] = float(ctl.force.da_max)
    out["grip_d20_a_min"], out["grip_d20_a_max"], out["grip_d20_da_max"] = float(A_MIN), float(A_MAX), float(DA_MAX)
    viol = 0
    for _ in range(5000):
        pre = rng.uniform(A_MIN, A_MAX)
        for kind in ("abs", "inc"):
            raw = rng.uniform(-2, 2) if kind == "abs" else rng.uniform(-0.5, 0.5)
            g = grip_execute(kind, raw, pre)
            viol += int(not (A_MIN - 1e-12 <= g <= A_MAX + 1e-12)) + int(abs(g - pre) > DA_MAX + 1e-12)
    out["grip_execute_violations"] = viol
    # (4) checkpoints: networks output normalised actions (targets were normalised), and normalisation buffers exist
    seeds = {}
    for sd in (20, 21, 22):
        info = {}
        for sub in ("to_UP", "return_DOWN"):
            m = load_ckpt(D21_CKPT / f"{sub}_ref_seed{sd}.pt")[0]
            info[sub] = {"x_dim": int(m.x_mu.numel()), "dtype": str(m.x_mu.dtype)}
        for k in ("motion", "abs", "inc"):
            m = load_d20(D20_CKPT / f"{k}_seed{sd}.pt")
            info[k] = {"x_dim": int(m.x_mu.numel()), "dtype": str(m.x_mu.dtype)}
        seeds[sd] = info
    out["checkpoints"] = seeds
    return out


def d21_replay_vs_live(eps: tuple[int, ...] = (0, 3)) -> dict:
    """Resolve the D21 ~0.02-0.15 shadow-vs-tape action mismatch: it is tape-replay state divergence, not assembly error.

    Drives the committed D17 tape open-loop from the IC (the D21 replay procedure) and compares the physical observation
    vector at every step with the *live production* execution (E0).  Also reports D21's own replay max action error.
    """
    from pathlib import Path as _P
    from envs.step_legal import step_legal
    from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys
    from experiments.precision.d18_slip_dagger.dualloop_local import restore_d18_ic
    from experiments.precision.d21_structured_orientation.replay import load_episode_arrays, replay_episode
    from experiments.precision.d22_live_composition import evaluate as ev

    ev._init()
    env = ev._G["env"]
    out = {}
    for ep in eps:
        tid = ev.episodes()[ep]["traj_id"]
        blob = pickle.loads(_P(ev._G["pm"][tid]).read_bytes())
        restore_d18_ic(env, blob["capture"], tid, ev._G["defaults"])
        acts = np.asarray(load_episode_arrays(tid)["raw_actions"], np.float64)
        d = _load(f"E_O_s0_e{ep}")
        pre = d["pre"][:, :31].astype(np.float64)
        errs, first = [], None
        for t in range(len(acts)):
            e = float(np.max(np.abs(extract_raw_phys(env.sim).astype(np.float64) - pre[t])))
            errs.append(e)
            if first is None and e > 1e-6:
                first = t
            step_legal(env.sim, acts[t])
        errs = np.asarray(errs)
        r = replay_episode(env, ev._G["defaults"], tid, ev._G["pm"], collect=False)
        out[str(ep)] = {"traj_id": tid, "d21_replay_max_action_err": float(r["max_err"]),
                        "replay_vs_live_first_step_phys_diff_gt_1e-6": first,
                        "submode_at_first_divergence": d["sub"][first] if first is not None else None,
                        "replay_vs_live_phys_diff_max": float(errs.max()), "replay_vs_live_phys_diff_at_step_0_100": [float(errs[0]), float(errs[100])]}
    return out


def _load(key: str) -> dict:
    with open(TMP / (key + ".pkl"), "rb") as f:
        return pickle.load(f)


def _cmp(ref: dict, got: dict) -> dict:
    """Exact-equivalence comparison of two committed executions (arrays compared bitwise)."""
    r = {}
    ra, ga = ref["a_exec"], got["a_exec"]
    r["n_ref"], r["n_got"] = int(len(ra)), int(len(ga))
    r["actions_bitwise_equal"] = bool(ra.shape == ga.shape and np.array_equal(ra, ga))
    r["actions_max_abs_diff"] = float(np.max(np.abs(ra - ga))) if ra.shape == ga.shape and len(ra) else float("nan")
    r["pre_state_bitwise_equal"] = bool(ref["pre"].shape == got["pre"].shape and np.array_equal(ref["pre"], got["pre"], equal_nan=True))
    r["pre_state_max_abs_diff"] = float(np.nanmax(np.abs(ref["pre"] - got["pre"]))) if ref["pre"].shape == got["pre"].shape and len(ra) else float("nan")
    r["submodes_equal"] = ref["sub"] == got["sub"]
    r["bil_equal"] = bool(np.array_equal(ref["bil"], got["bil"]))
    r["rollbacks_equal"] = ref["rb"] == got["rb"]
    r["n_rollbacks"] = [len(ref["rb"]), len(got["rb"])]
    r["dz_calls_equal"] = [{k: c.get(k) for k in ("goal_driven", "ok", "n_prod_actions", "branch")} for c in ref["dz_calls"]] == \
                         [{k: c.get(k) for k in ("goal_driven", "ok", "n_prod_actions", "branch")} for c in got["dz_calls"]]
    sr, sg = ref["skill"], got["skill"]
    r["skill_ok_equal"] = bool(sr and sg and sr["ok"] == sg["ok"])
    r["phase_log_equal"] = bool(sr and sg and sr["phase_log"] == sg["phase_log"])
    r["rz_actions_equal"] = bool(sr and sg and np.array_equal(sr["rz_actions"], sg["rz_actions"]))
    fr, fg = ref["final_state"], got["final_state"]
    r["final_qpos_max_diff"] = float(np.max(np.abs(fr["qpos"] - fg["qpos"]))) if fr and fg else None
    r["final_qvel_max_diff"] = float(np.max(np.abs(fr["qvel"] - fg["qvel"]))) if fr and fg else None
    r["final_time_equal"] = bool(fr and fg and fr["time"] == fg["time"])
    r["final_err_equal"] = bool(ref["final_err"] == got["final_err"])
    return r


def a3_identity(n_eps: int = 8) -> dict:
    from experiments.precision.d17_goal_conditioned_feedback.features import PHYS_NAMES  # noqa: F401
    from experiments.precision.d21_structured_orientation.replay import load_episode_arrays
    from experiments.precision.d22_live_composition.evaluate import episodes
    from experiments.precision.d21_structured_orientation.shadow import VARIANT_PARAMS, SUBPHASE_TO_VARIANT

    eps = episodes()
    rows = []
    for i in range(n_eps):
        e0 = _load(f"E_O_s0_e{i}")
        u1 = _load(f"U1_O_s0_e{i}")
        u0 = _load(f"U0_O_s0_e{i}")
        row = {"ep": i, "traj_id": e0["traj_id"], "donor": e0["donor"]}
        d17 = np.asarray(load_episode_arrays(e0["traj_id"])["raw_actions"], np.float32)
        row["E0_vs_D17_tape_equal"] = bool(d17.shape == e0["a_exec"].shape and np.array_equal(d17, e0["a_exec"]))
        # production reference = observer (no step hook): its own returned action list == committed actions
        ref_u1 = {"a_exec": u1["skill"]["rz_actions"], "pre": e0["pre"]}
        row["U1_actions_equal_E0"] = bool(np.array_equal(u1["skill"]["rz_actions"], e0["a_exec"]))
        row["U1_vs_E0_final_qpos_max_diff"] = float(np.max(np.abs(u1["final_state"]["qpos"] - e0["final_state"]["qpos"])))
        row["U1_vs_E0_final_qvel_max_diff"] = float(np.max(np.abs(u1["final_state"]["qvel"] - e0["final_state"]["qvel"])))
        row["U1_vs_E0_phase_log_equal"] = bool(u1["skill"]["phase_log"] == e0["skill"]["phase_log"])
        row["U1_vs_E0_skill_ok"] = [bool(u1["skill"]["ok"]), bool(e0["skill"]["ok"])]
        row["U1_vs_E0_dz_calls"] = [len(u1["dz_calls"]), len(e0["dz_calls"])]
        row["U1_vs_E0_final_err_equal"] = bool(u1["final_err"] == e0["final_err"])
        if u0.get("error") is None:
            row["U0_actions_equal_E0"] = bool(np.array_equal(u0["skill"]["rz_actions"], e0["a_exec"]))
            row["U0_vs_E0_final_qpos_max_diff"] = float(np.max(np.abs(u0["final_state"]["qpos"] - e0["final_state"]["qpos"])))
            row["U0_vs_E0_final_qvel_max_diff"] = float(np.max(np.abs(u0["final_state"]["qvel"] - e0["final_state"]["qvel"])))
            row["U0_vs_E0_phase_log_equal"] = bool(u0["skill"]["phase_log"] == e0["skill"]["phase_log"])
            row["U0_run_precision"] = u0["run_precision"]
        for tag in ("C", "D"):
            g = _load(f"E_{tag}_s20_e{i}_asm1")      # perfect network, float32 grip re-rounding removed (exact gate)
            row[f"E1_{tag}_vs_E0"] = _cmp(e0, g)
            row[f"E1_{tag}_nmask_frac_steps"] = float(np.mean(g["nmask"] > 0)) if g["n"] else 0.0
            row[f"E1_{tag}_max_assembly_viol"] = g["asm_viol"]
            g2 = _load(f"E_{tag}_s20_e{i}_asm")      # perfect network with raw float32 re-rounding (<=1.2e-7): noise-floor control
            row[f"E1raw_{tag}_vs_E0"] = _cmp(e0, g2)
        au = e0["audit"]
        row["shadow_vs_production_max_err_rot_trans_grip"] = np.nanmax(au, axis=0).tolist()
        row["shadow_desync"] = e0["desync"]
        row["n_probe_rollbacks"] = len(e0["rb"])
        row["n_nonprobe_rolled_back_steps"] = int(sum(r["n_nonprobe"] for r in e0["rb"]))
        row["unknown_restores"] = e0["unknown_restore"]
        row["total_step_calls_vs_committed"] = [e0["total_calls"], e0["n"]]
        # live primitive kwargs vs static D21 variant parameters (source of the D21 replay mismatch)
        live = []
        for iv in e0["invs"]:
            if iv["kind"] == "fixed" and iv["variant"]:
                P = VARIANT_PARAMS[iv["variant"]]
                kw = iv["kw"]
                live.append({"phase": iv["phase"], "variant": iv["variant"], "live_cruise": kw.get("cruise") if kw.get("cruise") is not None else kw.get("rate_scale"),
                             "static_cruise": P.get("cruise"), "live_tol": kw.get("ang_tol_deg"), "static_tol": P.get("tol"),
                             "live_kp": kw.get("height_kp"), "static_kp": P.get("kp"), "live_boost": kw.get("z_ref_boost"),
                             "static_boost": P.get("boost"), "in_tape": iv["in_tape"], "eligible": iv["eligible"]})
        row["fixed_axis_invocations_live_vs_static"] = live
        rows.append(row)
    return {"rows": rows}


if __name__ == "__main__":
    res = {"A1": a1_units()}
    if len(sys.argv) > 1:
        res["A3"] = a3_identity()
    (ROOT / "results" / "experiments" / "d22_live_composition" / "_tmp" / "identity.json").write_text(
        json.dumps(res, indent=1, default=float), encoding="utf8")
