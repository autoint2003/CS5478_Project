"""Validated local slip_dualloop DualLoop wrapper, physical restoration, and domain guards."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from data_generation.oracles.precision.corrections.orientation import _height_hold_v_hand
from data_generation.oracles.precision.mechanics.axial_sliding import LATERAL_DRIFT_ABORT_MM
from data_generation.oracles.precision.mechanics.dual_loop import (
    DualLoopController,
    ForcePController,
    SlipOuterLoop,
    make_action,
    sample_state,
)
from data_generation.oracles.precision.mechanics.finger_vertical import U_OPEN_HAND
from data_generation.oracles.precision.mechanics.open_axis import gates
from data_generation.oracles.precision.residuals import evaluate_slip_goal, measure_errors
from data_generation.oracles.precision.state import (
    A0_SLIP,
    FN_INIT,
    FN_MAX,
    FN_MIN,
    FORCE_DA,
    FORCE_KP,
    SLIP_KN,
    SlipGoal,
    V_SLIP,
)
from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.outcomes.support_drop import latched
from envs.simulation.capture import restore_capture, restore_snapshot, take_snapshot
from envs.step_legal import step_legal
from experiments.precision.d13_stateful_precision_refactor.dual_loop_tx import (
    DualLoopProposal,
    TransactionalDualLoop,
)
from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
)
from experiments.precision.d18_slip_dagger.paths import (
    D17_EPISODES_DIR,
    D_LEGAL_MEM,
    D_MEM_SLOT,
    MAX_SLIP_STEPS,
    PROVENANCE_BODY_MASS,
)
from experiments.precision.d2_d_only_imitation_setup.record_expert import traj_stem_hash
from experiments.precision.p34_precision_data_expansion.builder import (
    DynamicsOverride,
    apply_dynamics_override,
    restore_default_dynamics,
    restore_ic,
)


def resolve_episode_dynamics(
    cap: dict[str, Any] | None,
    traj_id: str,
    defaults: DynamicsOverride,
) -> DynamicsOverride | None:
    """Resolve exact physical dynamics override for an episode/capture."""
    ov = DynamicsOverride.from_dict(cap.get("dynamics_override") if isinstance(cap, dict) else None)
    if ov is not None:
        return ov
    prov_m = PROVENANCE_BODY_MASS.get(traj_id)
    if prov_m is not None:
        return DynamicsOverride(
            body_mass=float(prov_m),
            geom_friction=defaults.geom_friction,
        )
    return None


def restore_d18_ic(
    env,
    cap: dict[str, Any],
    traj_id: str,
    defaults: DynamicsOverride,
) -> DynamicsOverride | None:
    """Restore exact physical configuration (including A1 provenance mass fix)."""
    ov = resolve_episode_dynamics(cap, traj_id, defaults)
    restore_default_dynamics(env.sim, defaults)
    if ov is not None:
        apply_dynamics_override(env.sim, ov)
        # Preserve capture while injecting resolved dynamics_override cleanly
        cap_patched = dict(cap)
        cap_patched["dynamics_override"] = ov.to_dict()
        restore_ic(env, cap_patched, defaults=defaults)
    else:
        restore_ic(env, cap, defaults=defaults)
    return ov


def restore_d18_snapshot(
    env,
    snap: dict[str, Any],
    ov: DynamicsOverride | None,
    defaults: DynamicsOverride,
) -> None:
    """Restore full MjData + dynamics_override cleanly for training mid-slip restarts."""
    restore_default_dynamics(env.sim, defaults)
    if ov is not None:
        apply_dynamics_override(env.sim, ov)
    restore_snapshot(env, snap)
    mujoco.mj_forward(env.sim.model, env.sim.data)
    mujoco.mj_copyData(env.sim.data, env.sim.model, snap["data"])


def compute_mem_norm_stats(raw_mem_train: np.ndarray) -> dict[str, Any]:
    """Compute z-score stats strictly on training slip_dualloop steps."""
    mean = np.mean(raw_mem_train, axis=0).astype(np.float64)
    std = np.maximum(np.std(raw_mem_train, axis=0), 1e-6).astype(np.float64)
    return {
        "mem_mean": mean.tolist(),
        "mem_std": std.tolist(),
        "n_train_slip_steps": int(len(raw_mem_train)),
    }


def normalize_legal_mem(
    raw_mem: np.ndarray,
    is_slip_mask: np.ndarray | bool,
    mem_stats: dict[str, Any],
) -> np.ndarray:
    """Normalize 5-D pre-action memory + 1-D validity flag -> 6-D slot (masked outside slip)."""
    mean = np.asarray(mem_stats["mem_mean"], dtype=np.float32)
    std = np.asarray(mem_stats["mem_std"], dtype=np.float32)
    arr = np.asarray(raw_mem, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        valid = bool(is_slip_mask)
        if not valid:
            return np.zeros(D_MEM_SLOT, dtype=np.float32)
        z = np.clip((arr - mean) / std, -10.0, 10.0)
        return np.concatenate([z, np.array([1.0], dtype=np.float32)], axis=-1).astype(np.float32)
    mask = np.asarray(is_slip_mask, dtype=bool)
    out = np.zeros((arr.shape[0], D_MEM_SLOT), dtype=np.float32)
    if np.any(mask):
        z = np.clip((arr[mask] - mean) / std, -10.0, 10.0)
        out[mask, :D_LEGAL_MEM] = z
        out[mask, D_LEGAL_MEM] = 1.0
    return out


def make_slip_goal(axis_tol_mm: float = 8.0) -> SlipGoal:
    return SlipGoal(
        axis="dz",
        desired_direction=-np.asarray(U_OPEN_HAND, float),
        max_safe_travel_mm=12.0,
        max_duration_s=12.0,
        axis_tol_mm=float(axis_tol_mm),
        use_euclidean_stop=False,
    )


@dataclass
class LocalDomainStatus:
    valid_for_query: bool
    stop_reason: str | None
    goal_hit: bool
    bilateral: bool


class LocalSlipDualLoop:
    """State-consistent local DualLoop interface restricted strictly to slip_dualloop."""

    def __init__(self) -> None:
        self.ctl = DualLoopController(
            force=ForcePController(kp=FORCE_KP, da_max=FORCE_DA, a_min=-0.80, a_max=1.0),
            slip=SlipOuterLoop(vx_target=V_SLIP, fn_min=FN_MIN, fn_max=FN_MAX, kn=SLIP_KN),
            use_slip=True,
        )
        self.tx = TransactionalDualLoop(ctl=self.ctl)

    def reset_entry(self, fn0: float) -> None:
        self.ctl.reset(
            a0=A0_SLIP,
            fn0=float(fn0),
            fn_target=FN_INIT,
            slip_axis=tuple(U_OPEN_HAND.tolist()),
        )
        self.tx.pending = None

    def reset_state(
        self,
        *,
        fn_target: float,
        fn_filt: float,
        force_a: float,
        stick_count: int,
        slip_count: int,
    ) -> None:
        self.ctl.reset(
            a0=float(force_a),
            fn0=float(fn_filt),
            fn_target=float(fn_target),
            slip_axis=tuple(U_OPEN_HAND.tolist()),
        )
        self.ctl.slip.stick_count = int(stick_count)
        self.ctl.slip.slip_count = int(slip_count)
        self.tx.pending = None

    def snapshot(self) -> dict[str, Any]:
        return self.tx.snapshot()

    def restore(self, snap: dict[str, Any]) -> None:
        self.tx.restore(snap)

    def clone(self) -> "LocalSlipDualLoop":
        out = LocalSlipDualLoop()
        out.restore(self.snapshot())
        out.tx.n_propose = self.tx.n_propose
        out.tx.n_commit = self.tx.n_commit
        out.tx.n_abort = self.tx.n_abort
        return out

    def pre_memory(self) -> np.ndarray:
        """Strictly pre-action persistent DualLoop state (5-D, zero current-action leakage)."""
        return np.array(
            [
                float(self.ctl.slip.fn_target),
                float(self.ctl.force.fn_filt),
                float(self.ctl.force.a),
                float(self.ctl.slip.stick_count),
                float(self.ctl.slip.slip_count),
            ],
            dtype=np.float32,
        )

    def propose_local_expert(
        self,
        sim,
        state: dict[str, Any],
        z_ref: float,
    ) -> tuple[DualLoopProposal, np.ndarray]:
        """Non-mutating 7-D slip_dualloop expert proposal (height-hold + DualLoop grip)."""
        prop = self.tx.propose(state)
        v_h = _height_hold_v_hand(sim, float(z_ref))
        a_exp = make_action(v_h, [0.0, 0.0, 0.0], float(prop.meta["a"]))
        return prop, np.asarray(a_exp, dtype=np.float32)

    def commit_on_policy(self, prop: DualLoopProposal) -> None:
        self.tx.commit_on_policy(prop)

    def commit_executed(self, prop: DualLoopProposal, executed_action: np.ndarray) -> None:
        """Causal single-step local commit: pre-obs slip + fn_filt, actual executed grip a[6].

        Mathematically bit-equivalent to commit_on_policy when executed == proposed;
        never double-steps post-observation st_{t+1} and never mutates ambiguous global FSM flags.
        """
        exe = np.asarray(executed_action, dtype=np.float32).reshape(7)
        self.tx.commit_on_policy(prop)
        self.ctl.force.a = float(np.clip(exe[6], self.ctl.force.a_min, self.ctl.force.a_max))

    def update_online_memory_from_executed(self, state: dict[str, Any], executed_action: np.ndarray) -> None:
        """Online analytic state update for Arm C/D closed-loop evaluation (never proposes expert action)."""
        prop = self.tx.propose(state)
        self.commit_executed(prop, executed_action)


def check_local_slip_domain(
    sim,
    st: dict[str, Any],
    goal: SlipGoal,
    *,
    dx_entry: float,
    step_from_entry: int,
    max_steps: int = MAX_SLIP_STEPS,
    require_bilateral: bool = True,
) -> LocalDomainStatus:
    """Check whether simulator state remains in the valid slip_dualloop local domain."""
    err = measure_errors(sim)
    hit, _ = evaluate_slip_goal(err, goal)
    if hit and (bool(st["bilateral"]) or not require_bilateral):
        return LocalDomainStatus(False, "goal_reached", True, bool(st["bilateral"]))
    if step_from_entry >= max_steps:
        return LocalDomainStatus(False, "time_budget", False, bool(st["bilateral"]))
    obj_z = float(sim.data.xpos[sim.ids.object_body][2])
    bil_bad = require_bilateral and (not bool(st["bilateral"]))
    if bil_bad or float(st["fn_tot"]) < 0.5 or latched(sim) or obj_z < 0.25:
        return LocalDomainStatus(False, "contact_loss", False, bool(st["bilateral"]))
    g = gates(sim)
    # alpha_up_deg is angle from fingertips-UP (0 deg = UP, 180 deg = DOWN)
    if float(g["alpha_up_deg"]) > 40.0:
        return LocalDomainStatus(False, "domain_exit_orientation", False, bool(st["bilateral"]))
    if abs(float(st["e_signed_mm"][0]) - float(dx_entry)) > float(LATERAL_DRIFT_ABORT_MM) + 1.5:
        return LocalDomainStatus(False, "domain_exit_lateral_drift", False, bool(st["bilateral"]))
    if abs(float(st["e_signed_mm"][2])) > 26.0 or float(st["v_rel_norm"]) > 0.25:
        return LocalDomainStatus(False, "domain_exit_kinematics", False, bool(st["bilateral"]))
    return LocalDomainStatus(True, None, False, bool(st["bilateral"]))


def replay_train_episode_slip_snapshots(
    env,
    defaults: DynamicsOverride,
    traj_id: str,
    path_map: dict[str, str],
) -> dict[str, Any]:
    """Replay a training episode from initial pkl capture along D17 raw_actions to cache
    exact slip_dualloop snapshots and committed DualLoop memory states.
    """
    blob = pickle.loads(Path(path_map[traj_id]).read_bytes())
    cap0 = blob["capture"]
    ov = DynamicsOverride.from_dict(cap0.get("dynamics_override") if isinstance(cap0, dict) else None)
    restore_d18_ic(env, cap0, traj_id, defaults)

    stem = traj_stem_hash(traj_id)
    z17 = np.load(D17_EPISODES_DIR / "npz" / f"{stem}.npz", allow_pickle=True)
    raw_actions = z17["raw_actions"]
    raw_phys = z17["raw_phys"]
    raw_ref = z17["raw_ref"]
    obs_rec = z17["observations"]
    prev_rec = z17["prev_actions"]
    subphases = [str(s) for s in z17["subphases"]]
    submode_ids = np.array([SUBMODE_TO_ID[SUBPHASE_TO_SUBMODE[s]] for s in subphases], dtype=np.int64)
    slip_id = SUBMODE_TO_ID["slip_dualloop"]
    idxs = np.where(submode_ids == slip_id)[0]
    t_entry, t_end = int(idxs[0]), int(idxs[-1])

    # Reset ObservableObsState cleanly at episode start
    env._hist = ObservableObsState(0.02)
    env._prev = np.zeros(7, dtype=np.float32)

    local_dl = LocalSlipDualLoop()
    snapshots: dict[int, dict[str, Any]] = {}
    max_obs_replay_err = 0.0
    max_phys_replay_err = 0.0
    max_act_replay_err = 0.0

    for t in range(t_end + 1):
        obs_t = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
            dtype=np.float32,
        )
        max_obs_replay_err = max(max_obs_replay_err, float(np.max(np.abs(obs_t - obs_rec[t]))))
        rp_t = extract_raw_phys(env.sim)
        max_phys_replay_err = max(max_phys_replay_err, float(np.max(np.abs(rp_t - raw_phys[t]))))

        if t == t_entry:
            s0 = sample_state(env.sim)
            local_dl.reset_entry(s0["fn_tot"])

        if t >= t_entry:
            st = sample_state(env.sim)
            pre_mem = local_dl.pre_memory()
            prop, a_exp = local_dl.propose_local_expert(env.sim, st, float(raw_ref[t, 1]))
            max_act_replay_err = max(max_act_replay_err, float(np.max(np.abs(a_exp - raw_actions[t]))))
            snapshots[t] = {
                "sim_snap": take_snapshot(env),
                "dl_snap": local_dl.snapshot(),
                "pre_mem": pre_mem,
                "t_entry": t_entry,
                "step_from_entry": t - t_entry,
                "dx_entry": float(raw_phys[t_entry, 13]),
                "dz_entry": float(raw_phys[t_entry, 15]),
                "z_ref": float(raw_ref[t, 1]),
                "slip_axis_tol_mm": float(raw_ref[t, 17]),
                "raw_ref": np.asarray(raw_ref[t], dtype=np.float32).copy(),
            }
            step_legal(env.sim, raw_actions[t])
            local_dl.commit_executed(prop, raw_actions[t])
        else:
            step_legal(env.sim, raw_actions[t])
        env._prev = np.asarray(raw_actions[t], dtype=np.float32).copy()

    restore_default_dynamics(env.sim, defaults)
    return {
        "traj_id": traj_id,
        "ov": ov,
        "t_entry": t_entry,
        "t_end": t_end,
        "n_slip": len(idxs),
        "obs_rec": obs_rec,
        "prev_rec": prev_rec,
        "raw_phys": raw_phys,
        "raw_ref": raw_ref,
        "submode_ids": submode_ids,
        "raw_actions": raw_actions,
        "snapshots": snapshots,
        "max_obs_replay_err": max_obs_replay_err,
        "max_phys_replay_err": max_phys_replay_err,
        "max_act_replay_err": max_act_replay_err,
    }
