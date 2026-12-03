"""Part E — Submode-local fp32 closed-loop evaluation for D17.

Evaluates RawOracle, M111Oracle, and D17 Arms A, B, C, D (seeds 20, 21, 22, upd=1600)
on the matched 88-restart D16 panel across all 8 val episodes (5 donors), PLUS:
  - E1 Long Slip Rollouts (up to 600 steps = 12s) testing actual evaluate_slip_goal completion
  - E2 Brake-Regrip (H=34) verifying preserved braking response & height hold
  - E3 Full Remaining return_DOWN segments (up to submode_remaining ~670 steps), especially return_DOWN_late

Privileged diagnostic conditions explicitly maintained & reported:
  - True submode at restart (no global FSM advancement)
  - Causally established expert-prefix references restored at restart (never refreshed from future expert steps;
    return_DOWN_entry updates z_ref once at pre_lift_s=12 steps using learner's live obj_z per production semantics)
  - Enhanced physical observations computed online from current simulator state

Supports parallel workers:
  --worker ref
  --worker seed_20
  --worker seed_21
  --worker seed_22
  --worker agg
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from data_generation.oracles.precision.mechanics.finger_vertical import U_OPEN_HAND
from data_generation.oracles.precision.mechanics.open_axis import gates
from data_generation.oracles.precision.mechanics.support_verification import classify_contact_mode
from data_generation.oracles.precision.state import Z_ABORT
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d14_horizon_corrected_eval.fast_policy import _causal_mask
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import (
    BALANCED_HORIZONS,
    CRITICAL_CONDITIONS,
    _evaluate_horizon,
    select_restart_panel,
)
from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_PHYS,
    D_REF,
    extract_raw_phys,
    normalize_phys,
    normalize_ref,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CTX,
    D15_OUT,
    D17_OUT,
    DATASET_DIR,
    EPISODES_DIR,
    SEEDS,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
)
from experiments.precision.d2_d_only_imitation_setup.record_expert import traj_stem_hash
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, load_m111_book

OUT_SHARDS = D17_OUT / "part_e_shards"
MAX_LONG_SLIP_STEPS = 600  # 12.0s production Goal.max_duration_s

ARM_NAMES = {
    "A": "ArmA_BaselineD16",
    "B": "ArmB_EnhPhys",
    "C": "ArmC_LatchedRef",
    "D": "ArmD_PhysAndRef",
}


class D17ClosedLoopPolicy:
    """Strict fp32 causal CTX=160 sliding-window policy for Arms A, B, C, D."""

    def __init__(
        self,
        model,
        arm: str,
        book: np.ndarray,
        device: torch.device,
        *,
        max_pos: int = CTX,
    ):
        self.model = model.float().eval()
        self.arm = str(arm)
        self.book = np.asarray(book, np.float32)
        self.device = device
        self.max_pos = int(max_pos)
        self.obs: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.prev: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.enh: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.ref: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.sub_ids: deque[int] = deque(maxlen=self.max_pos)

    def prefill(
        self,
        obs_hist: np.ndarray,
        prev_hist: np.ndarray,
        enh_hist: np.ndarray,
        ref_hist: np.ndarray,
        sub_hist: np.ndarray,
    ) -> None:
        self.obs.clear()
        self.prev.clear()
        self.enh.clear()
        self.ref.clear()
        self.sub_ids.clear()
        n = len(obs_hist)
        start = max(0, n - (self.max_pos - 1))
        for i in range(start, n):
            self.obs.append(np.asarray(obs_hist[i], np.float32))
            self.prev.append(np.asarray(prev_hist[i], np.float32))
            self.enh.append(np.asarray(enh_hist[i], np.float32))
            self.ref.append(np.asarray(ref_hist[i], np.float32))
            self.sub_ids.append(int(sub_hist[i]))

    def step(
        self,
        obs_np: np.ndarray,
        prev_np: np.ndarray,
        enh_np: np.ndarray,
        ref_np: np.ndarray,
        submode_id: int,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        self.obs.append(np.asarray(obs_np, np.float32))
        self.prev.append(np.asarray(prev_np, np.float32))
        self.enh.append(np.asarray(enh_np, np.float32))
        self.ref.append(np.asarray(ref_np, np.float32))
        self.sub_ids.append(int(submode_id))

        o = torch.as_tensor(np.stack(self.obs), dtype=torch.float32, device=self.device)
        p = torch.as_tensor(np.stack(self.prev), dtype=torch.float32, device=self.device)
        s = torch.as_tensor(list(self.sub_ids), dtype=torch.long, device=self.device)

        with torch.inference_mode():
            if self.arm == "A":
                x = torch.cat([o, p], dim=-1)
            else:
                e = torch.as_tensor(np.stack(self.enh), dtype=torch.float32, device=self.device)
                r = torch.as_tensor(np.stack(self.ref), dtype=torch.float32, device=self.device)
                x = self.model.pack_inputs(o, p, enh_obs=e, ref_obs=r)
            t = x.shape[-2]
            h = self.model.in_proj(x) + self.model.pos(torch.arange(t, device=x.device))
            h = h + self.model.submode_emb(s)
            mask = _causal_mask(t, x.device, int(self.model.max_pos)).contiguous()
            try:
                ctx = self.model.enc(h.unsqueeze(0), mask=mask, is_causal=True)[0]
            except TypeError:
                ctx = self.model.enc(h.unsqueeze(0), mask=mask)[0]
            logits = self.model.logits(ctx)
            resid = self.model.res_cap * torch.tanh(self.model.res(ctx))

        lg = logits[-1].float().clone()
        lg[HANDOFF] = float("-inf")
        tok = int(torch.argmax(lg).item())
        res = resid[-1].float().detach().cpu().numpy().astype(np.float32)
        act = np.clip(self.book[tok] + res, -1.0, 1.0).astype(np.float32)
        return tok, res, act


def _measure_step(sim) -> dict[str, Any]:
    st = sample_state(sim)
    g = gates(sim)
    cm = classify_contact_mode(sim, sliding="dz")
    v_rel = np.asarray(st["v_rel_h"], float)
    v_along_mm_s = float(np.dot(v_rel, np.asarray(U_OPEN_HAND, float)) * 1e3)
    obj_z = float(sim.data.xpos[sim.ids.object_body][2])
    floor_drop = obj_z < 0.08
    table_drop = obj_z < 0.25
    return {
        "dx_mm": float(st["e_signed_mm"][0]),
        "dy_mm": float(st["e_signed_mm"][1]),
        "dz_mm": float(st["e_signed_mm"][2]),
        "e_pos_mm": float(st["e_pos_mm"]),
        "dtheta_deg": float(st["e_theta_deg"]),
        "alpha_up_deg": float(g["alpha_up_deg"]),
        "bilateral": bool(st["bilateral"]),
        "fn_L": float(st["fn_L"]),
        "fn_R": float(st["fn_R"]),
        "fn_tot": float(st["fn_tot"]),
        "v_along_mm_s": v_along_mm_s,
        "v_rel_norm": float(st["v_rel_norm"]),
        "w_rel_norm": float(st["w_rel_norm"]),
        "obj_z": obj_z,
        "contact_mode": str(cm.get("mode")),
        "table_drop": bool(table_drop),
        "ground_drop": bool(floor_drop),
        "support_drop": bool(table_drop or floor_drop),
    }


def _pack_trace(states: list[dict[str, Any]], actions: list[np.ndarray], z_ref_seq: list[float]) -> dict[str, Any]:
    return {
        "bil": [bool(s["bilateral"]) for s in states],
        "dz": [round(float(s["dz_mm"]), 4) for s in states],
        "dx": [round(float(s["dx_mm"]), 4) for s in states],
        "al": [round(float(s["alpha_up_deg"]), 4) for s in states],
        "dth": [round(float(s["dtheta_deg"]), 4) for s in states],
        "fn": [round(float(s["fn_tot"]), 4) for s in states],
        "va": [round(float(s["v_along_mm_s"]), 4) for s in states],
        "vr": [round(float(s["v_rel_norm"]), 5) for s in states],
        "obj_z": [round(float(s["obj_z"]), 5) for s in states],
        "z_ref": [round(float(z), 5) for z in z_ref_seq],
        "grip": [round(float(a[6]), 5) for a in actions],
        "wx": [round(float(a[3]), 5) for a in actions],
        "wy": [round(float(a[4]), 5) for a in actions],
        "wz": [round(float(a[5]), 5) for a in actions],
    }


def _load_val_episode_data(item: dict[str, Any], norm_stats: dict[str, Any]) -> tuple[dict[str, Any], dict[int, Any]]:
    tid = item["traj_id"]
    stem = traj_stem_hash(tid)
    z17 = np.load(EPISODES_DIR / "npz" / f"{stem}.npz", allow_pickle=True)
    d = {k: z17[k] for k in z17.files}
    d15_z = np.load(D15_OUT / item["npz_relpath"], allow_pickle=True)
    d["dtheta_deg"] = np.asarray(d15_z["dtheta_deg"][: len(d["raw_actions"])], dtype=np.float32)
    d["enh_obs"] = normalize_phys(d["raw_phys"], norm_stats)
    d["ref_obs"] = normalize_ref(d["raw_ref"], norm_stats)
    d["submode_ids"] = np.array(
        [SUBMODE_TO_ID[SUBPHASE_TO_SUBMODE[str(s)]] for s in d["subphases"]],
        dtype=np.int64,
    )
    blob = pickle.loads((D15_OUT / item["val_captures_relpath"]).read_bytes())
    caps = blob["captures"] if isinstance(blob, dict) and "captures" in blob else blob
    return d, caps


def _rollout_d17(
    *,
    env,
    snap_dyn: dict,
    cap: dict,
    policy_fn,
    max_steps: int,
    obs0: np.ndarray,
    raw_phys0: np.ndarray,
    raw_ref0: np.ndarray,
    norm_stats: dict[str, Any],
    condition: str,
    stop_on_drop: bool = False,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[float]]:
    restore_ic(env, cap, defaults=snap_dyn)
    states = [_measure_step(env.sim)]
    actions: list[np.ndarray] = []
    cur_raw_ref = np.asarray(raw_ref0, np.float32).copy()
    z_ref_seq = [float(cur_raw_ref[1]) if cur_raw_ref[0] > 0.5 else states[0]["obj_z"]]

    for k in range(max_steps):
        if k == 0:
            obs_k = np.asarray(obs0, np.float32)
            raw_p_k = np.asarray(raw_phys0, np.float32)
        else:
            obs_k = np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                np.float32,
            )
            raw_p_k = extract_raw_phys(env.sim)

        # Validated causal production pre_lift transition for return_DOWN_entry ONLY:
        # at k==12 (0.25s pre_lift_s), run_fixed_axis_tilt samples learner's live obj_z once.
        if condition == "return_DOWN_entry" and k == 12 and cur_raw_ref[0] > 0.5:
            z_live = float(env.sim.data.xpos[env.sim.ids.object_body][2])
            cur_raw_ref[1] = float(max(z_live + 0.12, Z_ABORT + 0.05))

        enh_k = normalize_phys(raw_p_k, norm_stats)
        ref_k = normalize_ref(cur_raw_ref, norm_stats)
        act_k = np.asarray(policy_fn(k, obs_k, enh_k, ref_k, states[-1]), np.float32)
        step_legal(env.sim, act_k)
        env._prev = act_k.copy()
        actions.append(act_k.copy())
        st_next = _measure_step(env.sim)
        states.append(st_next)
        z_ref_seq.append(float(cur_raw_ref[1]) if cur_raw_ref[0] > 0.5 else st_next["obj_z"])
        if stop_on_drop and st_next["support_drop"]:
            break

    return states, actions, z_ref_seq


def _max_rollout_horizon(item: dict[str, Any]) -> int:
    cond = item["condition"]
    rem = int(item["submode_remaining"])
    if cond == "slip_dualloop_entry":
        return MAX_LONG_SLIP_STEPS
    if cond in ("return_DOWN_entry", "return_DOWN_late", "return_DOWN_near_exit"):
        return max(160, rem)
    return 160


def run_ref_worker() -> None:
    t0 = time.time()
    OUT_SHARDS.mkdir(parents=True, exist_ok=True)
    norm_stats = json.loads((DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    panel = select_restart_panel()
    env = make_env()
    snap_dyn = snapshot_default_dynamics(env.sim)
    ep_cache: dict[str, tuple[dict[str, Any], dict[int, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for item in panel:
        tid = item["traj_id"]
        if tid not in ep_cache:
            ep_cache[tid] = _load_val_episode_data(item, norm_stats)
        z, caps = ep_cache[tid]
        tr = item["t_restart"]
        cap = caps[tr]
        rem = item["submode_remaining"]
        avail = len(z["raw_actions"]) - tr
        max_h = min(_max_rollout_horizon(item), avail)
        hs = sorted(
            set(
                [h for h in BALANCED_HORIZONS if h <= max_h]
                + ([rem] if 0 < rem <= max_h else [])
            )
        )

        for ref_name, act_key in (("RawOracle", "raw_actions"), ("M111Oracle", "recon_actions")):
            act_arr = z[act_key]
            states, actions, z_ref_seq = _rollout_d17(
                env=env,
                snap_dyn=snap_dyn,
                cap=cap,
                policy_fn=lambda k, _o, _e, _r, _st, arr=act_arr, t0_=tr: arr[t0_ + k],
                max_steps=max_h,
                obs0=z["observations"][tr],
                raw_phys0=z["raw_phys"][tr],
                raw_ref0=z["raw_ref"][tr],
                norm_stats=norm_stats,
                condition=item["condition"],
            )
            by_h = {str(h): _evaluate_horizon(item, h, states, actions, z) for h in hs if h < len(states)}
            rows.append(
                {
                    "arm": ref_name,
                    "seed": 0,
                    "restart_id": item["restart_id"],
                    "traj_id": tid,
                    "donor_id": item["donor_id"],
                    "condition": item["condition"],
                    "submode": item["submode"],
                    "submode_remaining": rem,
                    "t_restart": tr,
                    "slip_axis_tol_mm": item["slip_axis_tol_mm"],
                    "data_limited": item["data_limited"],
                    "by_horizon": by_h,
                    "trace": _pack_trace(states, actions, z_ref_seq),
                }
            )

    (OUT_SHARDS / "rollouts_ref.json").write_text(
        json.dumps({"wall_sec": time.time() - t0, "rollouts": rows}),
        encoding="utf-8",
    )
    print(f"[D17 Part E ref] done in {time.time() - t0:.1f}s ({len(rows)} rollouts)", flush=True)


def run_seed_worker(seed: int) -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    OUT_SHARDS.mkdir(parents=True, exist_ok=True)

    norm_stats = json.loads((DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    cm = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    ckpt_map = {(r["arm"], int(r["seed"])): Path(r["snapshots"]["1600"]) for r in cm["runs"]}

    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    panel = select_restart_panel()
    env = make_env()
    snap_dyn = snapshot_default_dynamics(env.sim)

    models: dict[str, Any] = {}
    for arm in ("A", "B", "C", "D"):
        mdl, _, _ = load_d17_checkpoint(ckpt_map[(arm, int(seed))], device=device, arm_override=arm)
        models[arm] = mdl.float().eval()

    ep_cache: dict[str, tuple[dict[str, Any], dict[int, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for item in panel:
        tid = item["traj_id"]
        if tid not in ep_cache:
            ep_cache[tid] = _load_val_episode_data(item, norm_stats)
        z, caps = ep_cache[tid]
        tr = item["t_restart"]
        cap = caps[tr]
        rem = item["submode_remaining"]
        max_h = _max_rollout_horizon(item)
        hs = sorted(
            set(
                [h for h in BALANCED_HORIZONS if h <= max_h]
                + ([rem] if 0 < rem <= max_h else [])
            )
        )

        obs_hist = z["observations"][:tr]
        prev_hist = z["prev_actions"][:tr]
        enh_hist = z["enh_obs"][:tr]
        ref_hist = z["ref_obs"][:tr]
        sub_hist = z["submode_ids"][:tr]
        prev0 = z["prev_actions"][tr]
        fixed_sid = int(item["submode_id"])

        for arm in ("A", "B", "C", "D"):
            arm_name = ARM_NAMES[arm]
            pol = D17ClosedLoopPolicy(models[arm], arm, book, device, max_pos=CTX)
            pol.prefill(obs_hist, prev_hist, enh_hist, ref_hist, sub_hist)
            prev_holder = [np.asarray(prev0, np.float32)]

            def _step_fn(
                _k: int,
                obs_k: np.ndarray,
                enh_k: np.ndarray,
                ref_k: np.ndarray,
                _st: dict[str, Any],
                _p=pol,
                _ph=prev_holder,
                _sid=fixed_sid,
            ):
                _, _, act = _p.step(obs_k, _ph[0], enh_k, ref_k, _sid)
                _ph[0] = act
                return act

            states, actions, z_ref_seq = _rollout_d17(
                env=env,
                snap_dyn=snap_dyn,
                cap=cap,
                policy_fn=_step_fn,
                max_steps=max_h,
                obs0=z["observations"][tr],
                raw_phys0=z["raw_phys"][tr],
                raw_ref0=z["raw_ref"][tr],
                norm_stats=norm_stats,
                condition=item["condition"],
                stop_on_drop=(max_h > 160),
            )
            by_h = {}
            for h in hs:
                if h < len(states):
                    by_h[str(h)] = _evaluate_horizon(item, h, states, actions, z)
            # If stopped early due to drop on >160 rollout, evaluate terminal failure at target horizons too
            if len(states) - 1 < max_h and states[-1]["support_drop"]:
                for h in hs:
                    if str(h) not in by_h:
                        # Pad failed state so horizon metric reflects drop cleanly
                        pad_states = states + [states[-1]] * (h - (len(states) - 1))
                        pad_acts = actions + [np.zeros(7, np.float32)] * (h - len(actions))
                        by_h[str(h)] = _evaluate_horizon(item, h, pad_states, pad_acts, z)

            rows.append(
                {
                    "arm": arm_name,
                    "arm_code": arm,
                    "seed": int(seed),
                    "restart_id": item["restart_id"],
                    "traj_id": tid,
                    "donor_id": item["donor_id"],
                    "condition": item["condition"],
                    "submode": item["submode"],
                    "submode_remaining": rem,
                    "t_restart": tr,
                    "slip_axis_tol_mm": item["slip_axis_tol_mm"],
                    "data_limited": item["data_limited"],
                    "by_horizon": by_h,
                    "trace": _pack_trace(states, actions, z_ref_seq),
                }
            )

    (OUT_SHARDS / f"rollouts_seed_{seed}.json").write_text(
        json.dumps({"wall_sec": time.time() - t0, "seed": int(seed), "rollouts": rows}),
        encoding="utf-8",
    )
    print(f"[D17 Part E seed={seed}] done in {time.time() - t0:.1f}s ({len(rows)} rollouts)", flush=True)


def _agg_horizon(rows: list[dict[str, Any]], h_str: str) -> dict[str, Any]:
    sub = [r["by_horizon"][h_str] for r in rows if h_str in r["by_horizon"]]
    if not sub:
        return {"n": 0}
    return {
        "n": len(sub),
        "strict_within_submode_frac": float(np.mean([x["strict_within_submode"] for x in sub])),
        "useful_local_control_rate": float(np.mean([x["useful_local_control"] for x in sub])),
        "strict_bilateral_survival": float(np.mean([x["strict_bilateral_survival"] for x in sub])),
        "terminal_bilateral": float(np.mean([x["terminal_bilateral"] for x in sub])),
        "irreversible_failure_rate": float(np.mean([x["irreversible_failure"] for x in sub])),
        "phys_wrong_direction_rate": float(np.mean([x["phys_wrong_direction"] for x in sub])),
        "dz_reduction_mean_mm": float(np.mean([x["dz_reduction_mm"] for x in sub])),
        "alpha_up_delta_mean_deg": float(np.mean([x["alpha_up_delta_deg"] for x in sub])),
        "dtheta_growth_mean_deg": float(np.mean([x["dtheta_growth_deg"] for x in sub])),
    }


def _analyze_e1_slip(all_rows: list[dict[str, Any]], arms_order: tuple[str, ...]) -> dict[str, Any]:
    """E1 — Long slip regulation & audited evaluate_slip_goal completion (up to 600 steps)."""
    slip_rows = [r for r in all_rows if r["condition"] == "slip_dualloop_entry"]

    def _sum(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        va_means, va_rms_err, fn_means, fn_vars = [], [], [], []
        z_err_means, hold_like, dz_prog, bil_surv = [], [], [], []
        goal_hit_valid, goal_hit_raw, hit_times_s = [], [], []
        useful_160, bil_160 = [], []
        for r in sub:
            tr = r["trace"]
            tol = float(r["slip_axis_tol_mm"])
            dz = np.array(tr["dz"], float)
            bil = np.array(tr["bil"], bool)
            fn = np.array(tr["fn"], float)
            va = np.array(tr["va"], float)
            oz = np.array(tr["obj_z"], float)
            zr = np.array(tr["z_ref"], float)
            grip = np.array(tr["grip"], float)

            # Determine first audited evaluate_slip_goal hit (must maintain bilateral up to hit)
            hit_k = None
            raw_hit_k = None
            for k in range(len(dz)):
                if raw_hit_k is None and abs(dz[k]) <= tol:
                    raw_hit_k = k
                if hit_k is None and abs(dz[k]) <= tol and bool(np.all(bil[: k + 1])):
                    hit_k = k
            goal_hit_valid.append(hit_k is not None)
            goal_hit_raw.append(raw_hit_k is not None)
            if hit_k is not None:
                hit_times_s.append(hit_k * 0.02)

            # Evaluate slip metrics over valid domain window up to hit_k (or full rollout)
            w_end = hit_k if hit_k is not None else (len(dz) - 1)
            w_end = max(1, min(w_end, len(grip)))
            va_w = va[: w_end + 1]
            fn_w = fn[: w_end + 1]
            bil_w = bil[: w_end + 1]
            oz_w = oz[: w_end + 1]
            zr_w = zr[: w_end + 1]
            g_w = grip[:w_end]

            va_means.append(float(np.mean(va_w)))
            va_rms_err.append(float(np.sqrt(np.mean((va_w + 1.0) ** 2))))
            fn_means.append(float(np.mean(fn_w)))
            fn_vars.append(float(np.var(fn_w)))
            z_err_means.append(float(np.mean(np.abs(oz_w - zr_w))))
            hold_like.append(float(np.mean(np.logical_or(g_w > 0.20, np.logical_and(np.abs(va[:w_end]) < 0.4, fn[:w_end] > 12.0)))))
            dz_prog.append(float(dz[0] - dz[w_end]))
            bil_surv.append(bool(np.all(bil_w)))
            if "160" in r["by_horizon"]:
                useful_160.append(r["by_horizon"]["160"]["useful_local_control"])
                bil_160.append(r["by_horizon"]["160"]["strict_bilateral_survival"])

        return {
            "n": len(sub),
            "goal_completion_bilateral_rate": float(np.mean(goal_hit_valid)),
            "goal_trigger_raw_rate": float(np.mean(goal_hit_raw)),
            "time_to_goal_median_s": float(np.median(hit_times_s)) if hit_times_s else None,
            "time_to_goal_mean_s": float(np.mean(hit_times_s)) if hit_times_s else None,
            "v_along_mean_mm_s": float(np.mean(va_means)),
            "v_along_target_rms_err_mm_s": float(np.mean(va_rms_err)),
            "fn_mean": float(np.mean(fn_means)),
            "fn_var": float(np.mean(fn_vars)),
            "height_hold_err_mean_mm": float(np.mean(z_err_means) * 1000.0),
            "hold_like_behavior_frac": float(np.mean(hold_like)),
            "dz_progress_mean_mm": float(np.mean(dz_prog)),
            "bilateral_survival_long": float(np.mean(bil_surv)),
            "useful_local_control_H160": float(np.mean(useful_160)) if useful_160 else None,
            "bilateral_survival_H160": float(np.mean(bil_160)) if bil_160 else None,
        }

    out: dict[str, Any] = {"by_arm": {}, "by_arm_seed": {}, "by_arm_donor": {}}
    for arm in arms_order:
        ar = [r for r in slip_rows if r["arm"] == arm]
        out["by_arm"][arm] = _sum(ar)
        if arm in ARM_NAMES.values():
            out["by_arm_seed"][arm] = {str(sd): _sum([r for r in ar if r["seed"] == sd]) for sd in SEEDS}
            out["by_arm_donor"][arm] = {d: _sum([r for r in ar if r["donor_id"] == d]) for d in sorted({r["donor_id"] for r in ar})}
    return out


def _analyze_e2_brake(all_rows: list[dict[str, Any]], arms_order: tuple[str, ...]) -> dict[str, Any]:
    """E2 — Brake-regrip at H=34."""
    brk_rows = [r for r in all_rows if r["condition"] == "contact_brake_regrip_entry"]

    def _sum(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        g_mag, t_brake, over_tgt, fn_std, z_err, useful_34, bil_34 = [], [], [], [], [], [], []
        for r in sub:
            tr = r["trace"]
            grip = np.array(tr["grip"][:34], float)
            fn = np.array(tr["fn"][:35], float)
            dz = np.array(tr["dz"][:35], float)
            oz = np.array(tr["obj_z"][:35], float)
            zr = np.array(tr["z_ref"][:35], float)
            g_mag.append(float(np.max(grip[:20]) - grip[0]) if len(grip) >= 20 else 0.0)
            hits = [k for k, g in enumerate(grip) if g >= 0.30]
            if hits:
                t_brake.append(hits[0])
            over_tgt.append(float(max(0.0, dz[0] - np.min(dz))))
            fn_std.append(float(np.std(fn[10:])))
            z_err.append(float(np.mean(np.abs(oz - zr)) * 1000.0))
            if "34" in r["by_horizon"]:
                useful_34.append(r["by_horizon"]["34"]["useful_local_control"])
                bil_34.append(r["by_horizon"]["34"]["strict_bilateral_survival"])
        return {
            "n": len(sub),
            "grip_response_0_20": float(np.mean(g_mag)),
            "strong_brake_frac": float(len(t_brake) / len(sub)),
            "brake_delay_median_k": float(np.median(t_brake)) if t_brake else None,
            "max_overshoot_mm": float(np.mean(over_tgt)),
            "fn_post_std_N": float(np.mean(fn_std)),
            "height_hold_err_mm": float(np.mean(z_err)),
            "bilateral_survival_H34": float(np.mean(bil_34)) if bil_34 else None,
            "useful_local_control_H34": float(np.mean(useful_34)) if useful_34 else None,
        }

    return {arm: _sum([r for r in brk_rows if r["arm"] == arm]) for arm in arms_order}


def _analyze_e3_return_down(all_rows: list[dict[str, Any]], arms_order: tuple[str, ...]) -> dict[str, Any]:
    """E3 — return_DOWN full remaining rotation horizon & reversal analysis."""
    conds = ("return_DOWN_entry", "return_DOWN_late", "return_DOWN_near_exit")
    raw_by_rid = {
        r["restart_id"]: r
        for r in all_rows
        if r["arm"] == "RawOracle" and r["condition"] in conds
    }

    def _sum(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        al0_l, al_end_l, ang_red_l, cos_l = [], [], [], []
        rev_frac_l, rev_k_l, comp_160_l, comp_170_l = [], [], [], []
        dx_drift_l, dz_drift_l, z_err_l, bil_full_l, useful_full_l, useful_160_l = [], [], [], [], [], []
        for r in sub:
            tr = r["trace"]
            rem = int(r["submode_remaining"])
            al = np.array(tr["al"][: rem + 1], float)
            dx = np.array(tr["dx"][: rem + 1], float)
            dz = np.array(tr["dz"][: rem + 1], float)
            bil = np.array(tr["bil"][: rem + 1], bool)
            oz = np.array(tr["obj_z"][: rem + 1], float)
            zr = np.array(tr["z_ref"][: rem + 1], float)
            w_arr = np.column_stack([tr["wx"][:rem], tr["wy"][:rem], tr["wz"][:rem]])
            raw_r = raw_by_rid[r["restart_id"]]
            raw_w = np.column_stack([raw_r["trace"]["wx"][:rem], raw_r["trace"]["wy"][:rem], raw_r["trace"]["wz"][:rem]])

            al0_l.append(float(al[0]))
            al_end_l.append(float(al[-1]))
            ang_red_l.append(float(al[-1] - al[0]))
            # Skip 12-step pre_lift on entry when measuring initial active rotation direction
            k0_rot = 12 if r["condition"] == "return_DOWN_entry" else 0
            dots = []
            for k in range(k0_rot, min(k0_rot + 15, len(w_arr), len(raw_w))):
                n1 = float(np.linalg.norm(w_arr[k]))
                n2 = float(np.linalg.norm(raw_w[k]))
                if n2 > 0.01:
                    dots.append(float(np.dot(w_arr[k], raw_w[k]) / max(n1 * n2, 1e-8)))
            if dots:
                cos_l.append(float(np.mean(dots)))

            peak = al[0]
            first_rev = None
            for k in range(1, len(al)):
                if al[k] > peak:
                    peak = al[k]
                if first_rev is None and (peak - al[k]) >= 2.0:
                    first_rev = k
            rev_frac_l.append(first_rev is not None)
            if first_rev is not None:
                rev_k_l.append(first_rev)

            strict_bil = bool(np.all(bil)) and (len(al) == rem + 1)
            bil_full_l.append(strict_bil)
            comp_160_l.append(bool(strict_bil and al[-1] >= 160.0))
            comp_170_l.append(bool(strict_bil and al[-1] >= 170.0))
            dx_drift_l.append(float(np.max(np.abs(dx - dx[0]))))
            dz_drift_l.append(float(np.max(np.abs(dz - dz[0]))))
            z_err_l.append(float(np.mean(np.abs(oz - zr)) * 1000.0))

            h_full = str(rem)
            if h_full in r["by_horizon"]:
                useful_full_l.append(r["by_horizon"][h_full]["useful_local_control"])
            if "160" in r["by_horizon"]:
                useful_160_l.append(r["by_horizon"]["160"]["useful_local_control"])

        return {
            "n": len(sub),
            "alpha_up_0_mean_deg": float(np.mean(al0_l)),
            "alpha_up_end_mean_deg": float(np.mean(al_end_l)),
            "angular_progress_deg": float(np.mean(ang_red_l)),
            "init_w_cosine": float(np.mean(cos_l)) if cos_l else None,
            "reversal_frac": float(np.mean(rev_frac_l)),
            "first_reversal_median_k": float(np.median(rev_k_l)) if rev_k_l else None,
            "completion_160_frac": float(np.mean(comp_160_l)),
            "completion_170_frac": float(np.mean(comp_170_l)),
            "max_dx_drift_mm": float(np.mean(dx_drift_l)),
            "max_dz_drift_mm": float(np.mean(dz_drift_l)),
            "height_hold_err_mm": float(np.mean(z_err_l)),
            "bilateral_survival_full": float(np.mean(bil_full_l)),
            "useful_local_control_full": float(np.mean(useful_full_l)) if useful_full_l else None,
            "useful_local_control_H160": float(np.mean(useful_160_l)) if useful_160_l else None,
        }

    out: dict[str, Any] = {"by_condition": {}, "overall": {}, "by_arm_seed": {}, "by_arm_donor": {}}
    for cond in conds:
        out["by_condition"][cond] = {
            arm: _sum([r for r in all_rows if r["condition"] == cond and r["arm"] == arm])
            for arm in arms_order
        }
    for arm in arms_order:
        ar = [r for r in all_rows if r["condition"] in conds and r["arm"] == arm]
        out["overall"][arm] = _sum(ar)
        if arm in ARM_NAMES.values():
            out["by_arm_seed"][arm] = {str(sd): _sum([r for r in ar if r["seed"] == sd]) for sd in SEEDS}
            out["by_arm_donor"][arm] = {d: _sum([r for r in ar if r["donor_id"] == d]) for d in sorted({r["donor_id"] for r in ar})}
    return out


def aggregate_part_e() -> dict[str, Any]:
    ref_blob = json.loads((OUT_SHARDS / "rollouts_ref.json").read_text(encoding="utf-8"))
    all_rows: list[dict[str, Any]] = list(ref_blob["rollouts"])
    wall = {"ref": ref_blob["wall_sec"]}
    for sd in SEEDS:
        sb = json.loads((OUT_SHARDS / f"rollouts_seed_{sd}.json").read_text(encoding="utf-8"))
        all_rows.extend(sb["rollouts"])
        wall[f"seed_{sd}"] = sb["wall_sec"]

    # Normalize hold-submode stillness check matching D16
    for r in all_rows:
        if r["submode"] in ("pre_slip_hold", "exit_hold", "exit_settle"):
            tr = r["trace"]
            for h_str, ev in r["by_horizon"].items():
                H = int(h_str)
                if H < len(tr["vr"]):
                    fn_arr = tr["fn"][: H + 1]
                    dx_arr = tr["dx"][: H + 1]
                    fn_ok = float(fn_arr[-1]) >= 6.0 and float(min(fn_arr)) >= 2.0
                    still_ok = (
                        abs(tr["dz"][H] - tr["dz"][0]) <= 2.0
                        and abs(tr["al"][H] - tr["al"][0]) <= 10.0
                        and float(tr["vr"][H]) <= 0.05
                    )
                    dx_drift = max(abs(x - dx_arr[0]) for x in dx_arr)
                    ev["useful_local_control"] = bool(
                        ev["strict_bilateral_survival"]
                        and fn_ok
                        and still_ok
                        and ev["dtheta_growth_deg"] <= 3.0
                        and dx_drift <= 3.0
                    )

    balanced = [r for r in all_rows if not r["data_limited"]]
    arms_order = ("RawOracle", "M111Oracle", *ARM_NAMES.values())
    conds_bal = sorted({r["condition"] for r in balanced})

    by_arm_cond: dict[str, Any] = {}
    macro_crit: dict[str, Any] = {}
    strict_vs_stress: dict[str, Any] = {}
    by_arm_seed: dict[str, Any] = {}
    by_arm_donor: dict[str, Any] = {}

    for arm in arms_order:
        ar = [r for r in balanced if r["arm"] == arm]
        by_arm_cond[arm] = {}
        for cond in conds_bal:
            cr = [r for r in ar if r["condition"] == cond]
            hs = sorted({int(h) for r in cr for h in r["by_horizon"].keys()})
            by_arm_cond[arm][cond] = {str(h): _agg_horizon(cr, str(h)) for h in hs}

        macro_crit[arm] = {}
        for h_str in ("10", "20", "40", "80", "160"):
            per_c = [
                by_arm_cond[arm][c][h_str]
                for c in CRITICAL_CONDITIONS
                if h_str in by_arm_cond[arm][c] and by_arm_cond[arm][c][h_str]["n"] > 0
            ]
            if per_c:
                macro_crit[arm][h_str] = {
                    "macro_useful_local_control": float(np.mean([x["useful_local_control_rate"] for x in per_c])),
                    "macro_strict_bilateral_survival": float(np.mean([x["strict_bilateral_survival"] for x in per_c])),
                    "macro_irreversible_failure": float(np.mean([x["irreversible_failure_rate"] for x in per_c])),
                }

        strict_items = []
        for c in conds_bal:
            sub_hs = [int(h) for h in by_arm_cond[arm][c] if by_arm_cond[arm][c][h]["strict_within_submode_frac"] >= 0.99]
            if sub_hs:
                best_h = str(max(sub_hs))
                strict_items.append((c, best_h, by_arm_cond[arm][c][best_h]))
        strict_vs_stress[arm] = {
            "strict_within_critical_macro_useful": float(
                np.mean([m["useful_local_control_rate"] for c, _, m in strict_items if c in CRITICAL_CONDITIONS])
            ) if strict_items else None,
            "strict_within_critical_macro_bilateral": float(
                np.mean([m["strict_bilateral_survival"] for c, _, m in strict_items if c in CRITICAL_CONDITIONS])
            ) if strict_items else None,
            "extended_H160_critical_macro_useful": macro_crit[arm].get("160", {}).get("macro_useful_local_control"),
            "extended_H160_critical_macro_bilateral": macro_crit[arm].get("160", {}).get("macro_strict_bilateral_survival"),
        }

        if arm in ARM_NAMES.values():
            by_arm_seed[arm] = {}
            for sd in SEEDS:
                sr = [r for r in ar if r["seed"] == sd]
                vals_crit = [
                    _agg_horizon([r for r in sr if r["condition"] == c], h)
                    for c in CRITICAL_CONDITIONS
                    for h in ([str(max(int(x) for x in by_arm_cond[arm][c] if by_arm_cond[arm][c][x]["strict_within_submode_frac"] >= 0.99))])
                ]
                vals_160 = [_agg_horizon([r for r in sr if r["condition"] == c], "160") for c in CRITICAL_CONDITIONS]
                by_arm_seed[arm][str(sd)] = {
                    "strict_within_critical_macro_useful": float(np.mean([v["useful_local_control_rate"] for v in vals_crit if v["n"] > 0])),
                    "H160_critical_macro_useful": float(np.mean([v["useful_local_control_rate"] for v in vals_160 if v["n"] > 0])),
                    "H160_critical_macro_bilateral": float(np.mean([v["strict_bilateral_survival"] for v in vals_160 if v["n"] > 0])),
                }
            by_arm_donor[arm] = {}
            for d in sorted({r["donor_id"] for r in ar}):
                dr = [r for r in ar if r["donor_id"] == d]
                vals_160 = [_agg_horizon([r for r in dr if r["condition"] == c], "160") for c in CRITICAL_CONDITIONS]
                by_arm_donor[arm][d] = {
                    "H160_critical_macro_useful": float(np.mean([v["useful_local_control_rate"] for v in vals_160 if v["n"] > 0])),
                    "H160_critical_macro_bilateral": float(np.mean([v["strict_bilateral_survival"] for v in vals_160 if v["n"] > 0])),
                }

    out = {
        "provenance": {
            "precision_dtype": "fp32",
            "privileged_diagnostic_conditions": True,
            "true_submode_at_restart": True,
            "expert_prefix_latched_ref_init": True,
            "future_expert_ref_never_refreshed": True,
            "global_fsm_advanced": False,
            "wall_sec_workers": wall,
        },
        "macro_critical_submodes": macro_crit,
        "strict_within_vs_extended": strict_vs_stress,
        "by_arm_condition": by_arm_cond,
        "by_arm_seed": by_arm_seed,
        "by_arm_donor": by_arm_donor,
        "e1_slip_long_horizon": _analyze_e1_slip(balanced, arms_order),
        "e2_brake_regrip": _analyze_e2_brake(balanced, arms_order),
        "e3_return_down_full": _analyze_e3_return_down(balanced, arms_order),
    }
    D17_OUT.mkdir(parents=True, exist_ok=True)
    (D17_OUT / "closed_loop_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[D17 Part E agg] wrote closed_loop_metrics.json ({len(balanced)} balanced rollouts)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=["ref", "seed_20", "seed_21", "seed_22", "agg"])
    args = ap.parse_args()
    if args.worker == "ref":
        run_ref_worker()
    elif args.worker.startswith("seed_"):
        run_seed_worker(int(args.worker.split("_")[1]))
    elif args.worker == "agg":
        aggregate_part_e()


if __name__ == "__main__":
    main()
