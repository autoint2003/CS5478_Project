"""Part F — Validated DualLoop / HoldMode Feedback Isolation (F0 vs F1 vs F2).

Uses D13's TransactionalDualLoop and TransactionalHoldMode (and transactional
ForcePController for brake+regrip) without advancing any global FSM state.

Evaluates 4 validated local domains on all 8 CORRECT_DZ_INWARD val episodes (5 donors):
  - pre_slip_hold_entry      (H=10,  HoldModeGrip(fn_hold=14.0))
  - slip_dualloop_entry      (H=min(160, rem), DualLoopController)
  - contact_brake_regrip_entry (H=34, ForcePController(kp=0.22, da_max=0.25, fn_target=14.0))
  - exit_hold_entry          (H=rem, HoldModeGrip(fn_hold=13.0))

Channel ownership verified from production code (axial_sliding.py & axial_inward.py):
  - a[0:3]: _height_hold_v_hand(env.sim, z_ref)   (feedback-controlled height hold)
  - a[3:6]: [0, 0, 0]                             (student-owned residual rotation check)
  - a[6]:   DualLoop / HoldMode / ForceP          (feedback-controlled grip)

Variants:
  - F0:       Pure learned student (Arms A/B/C/D)
  - F1:       Student a[0:6] + validated local Oracle a[6]
  - F2:       Oracle a[0:3] (_height_hold) + Student a[3:6] + Oracle a[6]
  - F1_m111:  M111-encoded F1 action (uses commit_off_policy)
  - F2_m111:  M111-encoded F2 action (uses commit_off_policy)
  - OracleRef: Pure local Oracle ([_height_hold, 0,0,0, a_oracle[6]])

Output: results/experiments/d16_dz_submode_feedback/HYBRID_FEEDBACK_INTERVENTION.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.corrections.orientation import _height_hold_v_hand
from data_generation.oracles.precision.mechanics.dual_loop import (
    ForcePController,
    DualLoopController,
    SlipOuterLoop,
    make_action,
    sample_state,
)
from data_generation.oracles.precision.mechanics.finger_vertical import U_OPEN_HAND
from data_generation.oracles.precision.mechanics.reverse_rotation import HoldModeGrip
from data_generation.oracles.precision.state import (
    A0_SLIP,
    FN_BRAKE,
    FN_INIT,
    FN_MAX,
    FN_MIN,
    FORCE_DA,
    FORCE_KP,
    SLIP_KN,
    V_SLIP,
)
from envs.observations.airborne_obs import observe_airborne
from envs.outcomes.support_drop import latched
from envs.step_legal import step_legal
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    TransactionalDualLoop,
    _apply_force,
    _force_snap,
)
from experiments.precision.d13_stateful_precision_refactor.hold_mode_tx import (
    TransactionalHoldMode,
)
from experiments.precision.d16_dz_submode_feedback.d16_models import load_d16_checkpoint
from experiments.precision.d16_dz_submode_feedback.io_util import write_json
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import (
    ARM_SPECS,
    D16ClosedLoopPolicy,
    _evaluate_horizon,
    _measure_step,
    load_ckpt_map,
    read_json,
    select_restart_panel,
)
from experiments.precision.d16_dz_submode_feedback.paths import (
    D15_OUT,
    D16_OUT,
    RHO,
    SEEDS,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import load_m111_book

VALIDATED_CONDITIONS = (
    "pre_slip_hold_entry",
    "slip_dualloop_entry",
    "contact_brake_regrip_entry",
    "exit_hold_entry",
)
PART_F_SHARDS = D16_OUT / "part_f_shards"


@dataclass
class ForcePProposal:
    a: float
    fn_target: float
    tentative_force: dict
    pre_force: dict
    committed: bool = False


@dataclass
class TransactionalForceP:
    """Propose/commit wrapper for brake+regrip ForcePController matching D13 semantics."""

    ctl: ForcePController = field(
        default_factory=lambda: ForcePController(kp=0.22, da_max=0.25, a_min=-0.5, a_max=1.0)
    )
    fn_target: float = float(max(FN_BRAKE, 14.0))
    pending: ForcePProposal | None = None
    n_propose: int = 0
    n_commit: int = 0

    def propose(self, state: dict) -> ForcePProposal:
        pre_f = _force_snap(self.ctl)
        force = ForcePController(
            kp=self.ctl.kp,
            a_min=self.ctl.a_min,
            a_max=self.ctl.a_max,
            da_max=self.ctl.da_max,
            fn_filter=self.ctl.fn_filter,
            a=self.ctl.a,
            fn_filt=self.ctl.fn_filt,
            saturated=self.ctl.saturated,
        )
        a, _ = force.step(state["fn_tot"], self.fn_target)
        assert abs(self.ctl.a - pre_f["a"]) < 1e-12
        prop = ForcePProposal(
            a=float(a),
            fn_target=float(self.fn_target),
            tentative_force=_force_snap(force),
            pre_force=pre_f,
        )
        self.pending = prop
        self.n_propose += 1
        return prop

    def commit_on_policy(self, prop: ForcePProposal) -> None:
        if prop.committed:
            raise RuntimeError("double commit")
        _apply_force(self.ctl, prop.tentative_force)
        prop.committed = True
        self.pending = None
        self.n_commit += 1

    def commit_off_policy(self, prop: ForcePProposal, executed_grip: float, post_obs: dict) -> None:
        if prop.committed:
            raise RuntimeError("double commit")
        _apply_force(self.ctl, prop.pre_force)
        self.ctl.step(float(post_obs["fn_tot"]), self.fn_target)
        self.ctl.a = float(np.clip(executed_grip, self.ctl.a_min, self.ctl.a_max))
        prop.committed = True
        self.pending = None
        self.n_commit += 1


def _build_local_tx(submode: str, st0: dict) -> tuple[str, Any]:
    if submode == "pre_slip_hold":
        tx = TransactionalHoldMode(HoldModeGrip(fn_hold=14.0))
        tx.hold.reset(st0["fn_tot"])
        return "hold", tx
    if submode == "exit_hold":
        tx = TransactionalHoldMode(HoldModeGrip(fn_hold=13.0))
        tx.hold.reset(st0["fn_tot"])
        return "hold", tx
    if submode == "slip_dualloop":
        dl = DualLoopController(
            force=ForcePController(kp=FORCE_KP, da_max=FORCE_DA, a_min=-0.80, a_max=1.0),
            slip=SlipOuterLoop(vx_target=V_SLIP, fn_min=FN_MIN, fn_max=FN_MAX, kn=SLIP_KN),
            use_slip=True,
        )
        dl.reset(a0=A0_SLIP, fn0=st0["fn_tot"], fn_target=FN_INIT, slip_axis=tuple(U_OPEN_HAND.tolist()))
        return "dualloop", TransactionalDualLoop(ctl=dl)
    if submode == "contact_brake_regrip":
        fp = ForcePController(kp=0.22, da_max=0.25, a_min=-0.5, a_max=1.0)
        fp.reset(0.95, st0["fn_tot"])
        return "forcep", TransactionalForceP(ctl=fp, fn_target=float(max(FN_BRAKE, 14.0)))
    raise ValueError(f"unsupported submode for Part F: {submode}")


def _run_hybrid_rollout(
    *,
    env,
    snap_dyn: dict,
    cap: dict,
    item: dict[str, Any],
    z: dict[str, np.ndarray],
    z_ref: float,
    pol: D16ClosedLoopPolicy | None,
    obs_hist: np.ndarray,
    prev_hist: np.ndarray,
    sub_hist: np.ndarray,
    variant: str,
    codec: M111Codec,
) -> dict[str, Any]:
    """Run F0 / F1 / F2 / F1_m111 / F2_m111 / OracleRef under validated TX semantics."""
    tr = item["t_restart"]
    sm = item["submode"]
    rem = item["submode_remaining"]
    H = 10 if sm == "pre_slip_hold" else (34 if sm == "contact_brake_regrip" else (rem if sm == "exit_hold" else min(160, rem)))
    sid = int(item["submode_id"])

    if pol is not None:
        pol.prefill(obs_hist, prev_hist, sub_hist)
    restore_ic(env, cap, defaults=snap_dyn)
    st0 = sample_state(env.sim)
    tx_kind, tx = _build_local_tx(sm, st0)

    states = [_measure_step(env.sim)]
    actions: list[np.ndarray] = []
    prev_act = np.asarray(z["prev_actions"][tr], np.float32)

    n_on_policy = 0
    n_off_policy = 0
    invariants_ok = True
    stopped_outside_domain = False
    stop_reason = "horizon_complete"
    consec_lost = 0

    for k in range(H):
        # Domain validity check BEFORE querying local controller (do not query outside valid domain)
        cur_meas = states[-1]
        if cur_meas["support_drop"] or bool(latched(env.sim)) or consec_lost >= 2:
            stopped_outside_domain = True
            stop_reason = "latched_or_sustained_contact_loss"
            break

        obs_k = (
            np.asarray(z["observations"][tr], np.float32)
            if k == 0
            else np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                np.float32,
            )
        )
        st_pre = sample_state(env.sim)

        # Student action
        if pol is not None:
            _, _, a_stu = pol.step(obs_k, prev_act, sid)
        else:
            a_stu = np.zeros(7, np.float32)

        # Local Oracle feedback proposal (strictly non-mutating before commit)
        prop = tx.propose(st_pre)
        ag_orc = float(prop.meta["a"]) if tx_kind == "dualloop" else float(prop.a)
        v_hold = _height_hold_v_hand(env.sim, z_ref)
        a_orc_full = make_action(v_hold, [0.0, 0.0, 0.0], ag_orc)

        if variant == "F0":
            executed = a_stu.copy()
        elif variant == "OracleRef":
            executed = a_orc_full.copy()
        elif variant in ("F1", "F1_m111"):
            executed = a_stu.copy()
            executed[6] = a_orc_full[6]
            if variant == "F1_m111":
                executed = np.asarray(codec.encode_decode(executed)["recon"], np.float32)
        elif variant in ("F2", "F2_m111"):
            executed = a_orc_full.copy()
            executed[3:6] = a_stu[3:6]
            if variant == "F2_m111":
                executed = np.asarray(codec.encode_decode(executed)["recon"], np.float32)
        else:
            raise ValueError(variant)

        # Step simulator with actual executed hybrid vector
        step_legal(env.sim, executed)
        env._prev = executed.copy()
        prev_act = executed.copy()
        actions.append(executed.copy())

        st_post = sample_state(env.sim)
        meas_post = _measure_step(env.sim)
        states.append(meas_post)
        consec_lost = 0 if meas_post["bilateral"] else (consec_lost + 1)

        # Transactional state commit matching D13 semantics
        if variant != "F0":
            if abs(float(executed[6]) - float(a_orc_full[6])) <= 1e-5:
                tx.commit_on_policy(prop)
                n_on_policy += 1
            else:
                tx.commit_off_policy(
                    prop,
                    executed if tx_kind == "dualloop" else float(executed[6]),
                    st_post,
                )
                n_off_policy += 1
            if tx.pending is not None:
                invariants_ok = False

    # Pad states/actions ONLY conceptually via actual valid horizon h_actual
    h_actual = len(actions)
    ev = _evaluate_horizon(item, h_actual, states, actions, z) if h_actual > 0 else {"useful_local_control": False, "strict_bilateral_survival": False}
    if stopped_outside_domain:
        ev["useful_local_control"] = False
        ev["strict_bilateral_survival"] = False

    fn_arr = np.array([s["fn_tot"] for s in states], float)
    va_arr = np.array([s["v_along_mm_s"] for s in states], float)
    dz_arr = np.array([s["dz_mm"] for s in states], float)
    grip_arr = np.array([float(a[6]) for a in actions], float) if actions else np.zeros(1)

    return {
        "condition": item["condition"],
        "submode": sm,
        "traj_id": item["traj_id"],
        "donor_id": item["donor_id"],
        "t_restart": tr,
        "target_H": int(H),
        "actual_H": int(h_actual),
        "variant": variant,
        "stopped_outside_domain": stopped_outside_domain,
        "stop_reason": stop_reason,
        "tx_semantics": {
            "invariants_ok": invariants_ok,
            "n_on_policy_commit": n_on_policy,
            "n_off_policy_commit": n_off_policy,
        },
        "useful_local_control": bool(ev["useful_local_control"]),
        "strict_bilateral_survival": bool(ev["strict_bilateral_survival"]),
        "terminal_bilateral": bool(states[-1]["bilateral"]),
        "dz_0_mm": float(dz_arr[0]),
        "dz_end_mm": float(dz_arr[-1]),
        "dz_reduction_mm": float(dz_arr[0] - dz_arr[-1]),
        "overshoot_past_entry_mm": float(max(0.0, dz_arr[0] - np.min(dz_arr))),
        "fn_mean": float(np.mean(fn_arr)),
        "fn_var": float(np.var(fn_arr)),
        "fn_peak": float(np.max(fn_arr)),
        "fn_osc_step_N": float(np.mean(np.abs(np.diff(fn_arr)))) if len(fn_arr) > 1 else 0.0,
        "v_along_mean_mm_s": float(np.mean(va_arr)),
        "v_along_end_mm_s": float(va_arr[-1]),
        "grip_mean": float(np.mean(grip_arr)),
        "grip_k0": float(grip_arr[0]),
        "grip_k5": float(grip_arr[min(5, len(grip_arr) - 1)]),
    }


def run_seed_worker(seed: int) -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    PART_F_SHARDS.mkdir(parents=True, exist_ok=True)

    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    codec = M111Codec.load(rho=RHO)
    ckpt_map = load_ckpt_map()
    panel = [p for p in select_restart_panel() if p["condition"] in VALIDATED_CONDITIONS]

    env = make_env()
    snap_dyn = snapshot_default_dynamics(env.sim)

    models = {}
    for arm_name, spec in ARM_SPECS.items():
        mdl, _, _ = load_d16_checkpoint(ckpt_map[(spec["arm"], seed)], device, arm_override=spec["arm"])
        models[arm_name] = mdl.float().eval()

    npz_cache: dict[str, dict[str, np.ndarray]] = {}
    cap_cache: dict[str, dict[int, Any]] = {}
    sub_cache: dict[str, np.ndarray] = {}
    zref_cache: dict[str, float] = {}
    rows: list[dict[str, Any]] = []

    for item in panel:
        tid = item["traj_id"]
        if tid not in npz_cache:
            z = np.load(D15_OUT / item["npz_relpath"], allow_pickle=True)
            npz_cache[tid] = {k: z[k] for k in z.files}
            blob = pickle.loads((D15_OUT / item["val_captures_relpath"]).read_bytes())
            cap_cache[tid] = blob["captures"] if isinstance(blob, dict) and "captures" in blob else blob
            dz_len = int(sum(1 for s in z["skills"] if str(s) == "CORRECT_DZ_INWARD"))
            subs = [SUBPHASE_TO_SUBMODE[str(s)] for s in z["subphases"][:dz_len]]
            sub_cache[tid] = np.array([SUBMODE_TO_ID[s] for s in subs], dtype=np.int64)
            t_psh = subs.index("pre_slip_hold")
            zref_cache[tid] = float(z["obj_z"][t_psh])

        z = npz_cache[tid]
        tr = item["t_restart"]
        cap = cap_cache[tid][tr]
        z_ref = zref_cache[tid]
        obs_hist = z["observations"][:tr]
        prev_hist = z["prev_actions"][:tr]
        sub_hist = sub_cache[tid][:tr]

        if seed == SEEDS[0]:
            res_ref = _run_hybrid_rollout(
                env=env, snap_dyn=snap_dyn, cap=cap, item=item, z=z, z_ref=z_ref,
                pol=None, obs_hist=obs_hist, prev_hist=prev_hist, sub_hist=sub_hist,
                variant="OracleRef", codec=codec,
            )
            rows.append({"arm": "OracleRef", "seed": 0, **res_ref})

        for arm_name in ARM_SPECS:
            for variant in ("F0", "F1", "F2", "F1_m111", "F2_m111"):
                pol = D16ClosedLoopPolicy(models[arm_name], arm_name, book, device)
                res = _run_hybrid_rollout(
                    env=env, snap_dyn=snap_dyn, cap=cap, item=item, z=z, z_ref=z_ref,
                    pol=pol, obs_hist=obs_hist, prev_hist=prev_hist, sub_hist=sub_hist,
                    variant=variant, codec=codec,
                )
                rows.append({"arm": arm_name, "seed": int(seed), **res})

    (PART_F_SHARDS / f"hybrid_seed_{seed}.json").write_text(
        json.dumps({"wall_sec": time.time() - t0, "seed": int(seed), "rows": rows}),
        encoding="utf-8",
    )
    print(f"[PartF seed={seed}] done in {time.time() - t0:.1f}s ({len(rows)} rollouts)")


def aggregate_part_f() -> None:
    all_rows: list[dict[str, Any]] = []
    wall_secs = {}
    for sd in SEEDS:
        sb = read_json(PART_F_SHARDS / f"hybrid_seed_{sd}.json")
        all_rows.extend(sb["rows"])
        wall_secs[f"seed_{sd}"] = sb["wall_sec"]

    ref_rows = [r for r in all_rows if r["arm"] == "OracleRef"]

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "useful_local_control_rate": float(np.mean([r["useful_local_control"] for r in sub])),
            "strict_bilateral_survival": float(np.mean([r["strict_bilateral_survival"] for r in sub])),
            "terminal_bilateral": float(np.mean([r["terminal_bilateral"] for r in sub])),
            "stopped_outside_domain_frac": float(np.mean([r["stopped_outside_domain"] for r in sub])),
            "tx_invariants_all_ok": bool(all(r["tx_semantics"]["invariants_ok"] for r in sub)),
            "dz_reduction_mean_mm": float(np.mean([r["dz_reduction_mm"] for r in sub])),
            "overshoot_past_entry_mean_mm": float(np.mean([r["overshoot_past_entry_mm"] for r in sub])),
            "fn_mean": float(np.mean([r["fn_mean"] for r in sub])),
            "fn_var": float(np.mean([r["fn_var"] for r in sub])),
            "fn_osc_step_N": float(np.mean([r["fn_osc_step_N"] for r in sub])),
            "v_along_mean_mm_s": float(np.mean([r["v_along_mean_mm_s"] for r in sub])),
            "grip_mean": float(np.mean([r["grip_mean"] for r in sub])),
            "grip_k0": float(np.mean([r["grip_k0"] for r in sub])),
            "grip_k5": float(np.mean([r["grip_k5"] for r in sub])),
        }

    by_cond_arm_var: dict[str, Any] = {}
    macro_by_arm_var: dict[str, Any] = {}
    for cond in VALIDATED_CONDITIONS:
        by_cond_arm_var[cond] = {"OracleRef": _agg([r for r in ref_rows if r["condition"] == cond])}
        for arm in ARM_SPECS:
            by_cond_arm_var[cond][arm] = {
                var: _agg([r for r in all_rows if r["condition"] == cond and r["arm"] == arm and r["variant"] == var])
                for var in ("F0", "F1", "F2", "F1_m111", "F2_m111")
            }

    by_arm_seed: dict[str, Any] = {}
    by_arm_donor: dict[str, Any] = {}
    for arm in ARM_SPECS:
        macro_by_arm_var[arm] = {}
        for var in ("F0", "F1", "F2", "F1_m111", "F2_m111"):
            per_c = [by_cond_arm_var[c][arm][var] for c in VALIDATED_CONDITIONS]
            macro_by_arm_var[arm][var] = {
                "macro_useful_local_control": float(np.mean([x["useful_local_control_rate"] for x in per_c])),
                "macro_strict_bilateral_survival": float(np.mean([x["strict_bilateral_survival"] for x in per_c])),
                "macro_fn_osc_step_N": float(np.mean([x["fn_osc_step_N"] for x in per_c])),
                "macro_stopped_outside_domain": float(np.mean([x["stopped_outside_domain_frac"] for x in per_c])),
            }
        by_arm_seed[arm] = {
            str(sd): {
                var: {
                    "macro_useful": float(np.mean([_agg([r for r in all_rows if r["condition"] == c and r["arm"] == arm and r["variant"] == var and r["seed"] == sd])["useful_local_control_rate"] for c in VALIDATED_CONDITIONS])),
                    "macro_bilateral": float(np.mean([_agg([r for r in all_rows if r["condition"] == c and r["arm"] == arm and r["variant"] == var and r["seed"] == sd])["strict_bilateral_survival"] for c in VALIDATED_CONDITIONS])),
                }
                for var in ("F0", "F1", "F2", "F1_m111", "F2_m111")
            }
            for sd in SEEDS
        }
        donors = sorted({r["donor_id"] for r in all_rows if r["arm"] == arm})
        by_arm_donor[arm] = {
            d: {
                var: {
                    "macro_useful": float(np.mean([_agg([r for r in all_rows if r["condition"] == c and r["arm"] == arm and r["variant"] == var and r["donor_id"] == d])["useful_local_control_rate"] for c in VALIDATED_CONDITIONS])),
                    "macro_bilateral": float(np.mean([_agg([r for r in all_rows if r["condition"] == c and r["arm"] == arm and r["variant"] == var and r["donor_id"] == d])["strict_bilateral_survival"] for c in VALIDATED_CONDITIONS])),
                }
                for var in ("F0", "F1", "F2", "F1_m111", "F2_m111")
            }
            for d in donors
        }

    out = {
        "provenance": {
            "channel_ownership_verified_from_production": {
                "a[0:3]": "_height_hold_v_hand(env.sim, z_ref) using latched pre_slip_hold obj_z",
                "a[3:6]": "[0, 0, 0] in production (student-owned in F1 & F2)",
                "a[6]": "DualLoopController / HoldModeGrip / ForcePController",
            },
            "tx_controllers": ["TransactionalHoldMode(14N)", "TransactionalDualLoop", "TransactionalForceP(14N)", "TransactionalHoldMode(13N)"],
            "oracle_fsm_advanced": False,
            "hybrid_is_diagnostic_not_fully_neural": True,
            "wall_sec_workers": wall_secs,
        },
        "macro_summary_4_validated_domains": macro_by_arm_var,
        "by_condition_arm_variant": by_cond_arm_var,
        "by_arm_seed": by_arm_seed,
        "by_arm_donor": by_arm_donor,
    }
    write_json(D16_OUT / "HYBRID_FEEDBACK_INTERVENTION.json", out)
    print(f"[PartF agg] wrote HYBRID_FEEDBACK_INTERVENTION.json ({len(all_rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=["seed_20", "seed_21", "seed_22", "agg"])
    args = ap.parse_args()
    if args.worker == "agg":
        aggregate_part_f()
    else:
        run_seed_worker(int(args.worker.split("_")[1]))


if __name__ == "__main__":
    main()
