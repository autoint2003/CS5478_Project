"""Part E — Skill-local closed-loop evaluation from genuine on-policy Oracle restarts.

Evaluates Arm A (Flat), Arm B (Skill-Conditioned), and Arm C (Independent Specialists)
at H = 40, 80, 160 (plus exact expert duration checkpoints t=25 for FINAL_DOWN_AND_SETTLE
and t=20/35 for CORRECT_DTHETA) across all 3 matched seeds (20, 21, 22).

Fixes vs initial draft:
  - Uses sign-aware alpha_up_deg progress against Oracle direction (alpha_up=180 is
    fingertips-down upright, 0 is fingertips-up; to_UP decreases alpha_up, return_DOWN
    increases alpha_up).
  - Irreversible physical failure checks table/ground/support drop, >=10 consecutive steps
    without bilateral contact, or pose blowup (e_pos > 35mm or dtheta > 35deg), without
    penalizing intact grasped downward motion (obj_z moving together with the hand).
  - Supports --seed for parallel per-seed execution on CPU (faster than batch=1 CUDA).
  - Stores compact step traces (every step's bil/dz/dth/al/fn/epos/action) for Part F.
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
from data_generation.oracles.precision.mechanics.open_axis import gates
from data_generation.oracles.precision.mechanics.support_verification import classify_contact_mode
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d14_horizon_corrected_eval.fast_policy import _causal_mask
from experiments.precision.d15_skill_specialized_imitation.d15_models import load_d15_checkpoint
from experiments.precision.d15_skill_specialized_imitation.io_util import write_json
from experiments.precision.d15_skill_specialized_imitation.paths import (
    CTX,
    OUT,
    SEEDS,
    SKILL_NAMES,
    SKILL_TO_ID,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF

HORIZONS = (40, 80, 160)


class D15SkillRingPolicy:
    """Causal CTX=160 ring buffer supporting Arm A, Arm B (fixed skill_id), and Arm C."""

    def __init__(
        self,
        model,
        arm: str,
        book: np.ndarray,
        device: torch.device,
        *,
        max_pos: int = CTX,
        fixed_skill_id: int | None = None,
    ):
        self.model = model
        self.arm = arm
        self.book = np.asarray(book, np.float32)
        self.device = device
        self.max_pos = int(max_pos)
        self.fixed_skill_id = fixed_skill_id
        self.obs: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.prev: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.skill_ids: deque[int] = deque(maxlen=self.max_pos)

    def prefill(
        self,
        obs_hist: np.ndarray,
        prev_hist: np.ndarray,
        skill_hist: np.ndarray | None = None,
    ) -> None:
        self.obs.clear()
        self.prev.clear()
        self.skill_ids.clear()
        n = len(obs_hist)
        start = max(0, n - (self.max_pos - 1))
        for i in range(start, n):
            self.obs.append(np.asarray(obs_hist[i], np.float32))
            self.prev.append(np.asarray(prev_hist[i], np.float32))
            if skill_hist is not None:
                self.skill_ids.append(int(skill_hist[i]))

    def step(self, obs_np: np.ndarray, prev_np: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
        self.obs.append(np.asarray(obs_np, np.float32))
        self.prev.append(np.asarray(prev_np, np.float32))
        if self.arm == "B":
            assert self.fixed_skill_id is not None
            self.skill_ids.append(int(self.fixed_skill_id))

        o = torch.as_tensor(np.stack(self.obs), device=self.device)
        p = torch.as_tensor(np.stack(self.prev), device=self.device)
        with torch.inference_mode():
            logits, resid = self._forward_last(o, p)

        lg = logits[-1].float().clone()
        lg[HANDOFF] = float("-inf")
        tok = int(torch.argmax(lg).item())
        res = resid[-1].float().detach().cpu().numpy().astype(np.float32)
        act = np.clip(self.book[tok] + res, -1.0, 1.0).astype(np.float32)
        return tok, res, act

    def _forward_last(self, obs: torch.Tensor, prev: torch.Tensor):
        x = torch.cat([obs, prev], dim=-1)
        t = x.shape[-2]
        h = self.model.in_proj(x) + self.model.pos(torch.arange(t, device=x.device))
        if self.arm == "B":
            sk = torch.as_tensor(list(self.skill_ids), dtype=torch.long, device=x.device)
            h = h + self.model.skill_emb(sk)
        mask = _causal_mask(t, x.device, int(self.model.max_pos)).contiguous()
        try:
            ctx = self.model.enc(h.unsqueeze(0), mask=mask, is_causal=True)[0]
        except TypeError:
            ctx = self.model.enc(h.unsqueeze(0), mask=mask)[0]
        logits = self.model.logits(ctx)
        res = self.model.res_cap * torch.tanh(self.model.res(ctx))
        return logits, res


def select_restart_panel() -> list[dict[str, Any]]:
    """Build deterministic, non-overlapping matched restart panel from all 9 val episodes."""
    ext = json.loads((OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))
    val_eps = [e for e in ext["episodes"] if e["split"] == "val"]
    panel: list[dict[str, Any]] = []

    for ep in val_eps:
        tid = ep["traj_id"]
        donor_id = ep["donor_id"]
        z = np.load(OUT / ep["npz_relpath"], allow_pickle=True)
        blob = pickle.loads((OUT / ep["val_captures_relpath"]).read_bytes())
        caps = blob["captures"] if isinstance(blob, dict) and "captures" in blob else blob
        cap_keys = sorted(int(k) for k in caps.keys())
        skills = [str(s) for s in z["skills"]]
        subs = [str(s) for s in z["subphases"]]
        n = len(skills)

        segs = []
        a = 0
        while a < n:
            b = a + 1
            while b < n and skills[b] == skills[a]:
                b += 1
            segs.append((skills[a], a, b))
            a = b

        for sk, seg_a, seg_b in segs:
            if sk == "CORRECT_DTHETA":
                assert seg_a in cap_keys
                panel.append(
                    {
                        "restart_id": f"{tid}__dtheta_entry_t{seg_a}",
                        "traj_id": tid,
                        "donor_id": donor_id,
                        "skill": sk,
                        "condition": "dtheta_entry_data_limited",
                        "t_restart": int(seg_a),
                        "seg_start": int(seg_a),
                        "seg_end": int(seg_b),
                        "expert_remaining": int(seg_b - seg_a),
                        "subphase_at_restart": subs[seg_a],
                        "data_limited": True,
                    }
                )
            elif sk == "CORRECT_DZ_INWARD":
                t1 = 0
                cand2 = [
                    k for k in cap_keys
                    if seg_a <= k < seg_b
                    and subs[k] in ("dzIn_shallow_s1_tip", "dzIn_to_UP", "dzIn_to_UP_adaptive_fallback")
                    and (k - t1) >= 100
                ]
                t2 = cand2[0]
                cand3 = [k for k in cap_keys if seg_a <= k < seg_b and subs[k] == "dzIn_slip_dualloop"]
                t3 = cand3[0]
                cand4 = [k for k in cap_keys if seg_a <= k < seg_b and subs[k] == "dzIn_slip_brake_regrip"]
                t4 = cand4[0]
                cand5 = [
                    k for k in cap_keys
                    if seg_a <= k < seg_b
                    and "return_DOWN" in subs[k]
                    and 180 <= (seg_b - k) <= 230
                ]
                t5 = cand5[-1]
                cand6 = [
                    k for k in cap_keys
                    if seg_a <= k < seg_b
                    and 42 <= (seg_b - k) <= 65
                    and (k - t5) >= 100
                ]
                t6 = cand6[-1]

                picks = [
                    ("1_early_entry", t1),
                    ("2_contact_S1_or_toUP", t2),
                    ("3_slip_dualloop_large_err", t3),
                    ("4_contact_brake_regrip", t4),
                    ("5_late_return_down_small_err", t5),
                    ("6_near_stabilization", t6),
                ]
                for cond, tr in picks:
                    assert tr in cap_keys, f"{tid} {cond} t={tr} not in cap_keys"
                    panel.append(
                        {
                            "restart_id": f"{tid}__{cond}_t{tr}",
                            "traj_id": tid,
                            "donor_id": donor_id,
                            "skill": sk,
                            "condition": cond,
                            "t_restart": int(tr),
                            "seg_start": int(seg_a),
                            "seg_end": int(seg_b),
                            "expert_remaining": int(seg_b - tr),
                            "subphase_at_restart": subs[tr],
                            "data_limited": False,
                        }
                    )
            elif sk == "FINAL_DOWN_AND_SETTLE":
                assert seg_a in cap_keys
                panel.append(
                    {
                        "restart_id": f"{tid}__final_settle_entry_t{seg_a}",
                        "traj_id": tid,
                        "donor_id": donor_id,
                        "skill": sk,
                        "condition": "final_settle_entry",
                        "t_restart": int(seg_a),
                        "seg_start": int(seg_a),
                        "seg_end": int(seg_b),
                        "expert_remaining": int(seg_b - seg_a),
                        "subphase_at_restart": subs[seg_a],
                        "data_limited": False,
                    }
                )
    return panel


def _measure_step(sim) -> dict[str, Any]:
    st = sample_state(sim)
    g = gates(sim)
    cm = classify_contact_mode(sim)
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
        "v_rel_norm": float(st["v_rel_norm"]),
        "w_rel_norm": float(st["w_rel_norm"]),
        "obj_z": float(sim.data.xpos[sim.ids.object_body][2]),
        "contact_mode": str(cm.get("mode")),
        "table_drop": bool(getattr(sim, "_table_dropped", False)),
        "ground_drop": bool(getattr(sim, "_ground_dropped", False)),
        "support_drop": bool(getattr(sim, "_support_dropped", False)),
    }


def _evaluate_horizon(
    *,
    item: dict[str, Any],
    H: int,
    states: list[dict[str, Any]],
    actions: list[np.ndarray],
    oracle_obs_states: dict[str, np.ndarray],
) -> dict[str, Any]:
    s0 = states[0]
    sh = states[H]
    sk = item["skill"]
    cond = item["condition"]
    rem = int(item["expert_remaining"])
    tr = int(item["t_restart"])

    bil_arr = [st["bilateral"] for st in states[: H + 1]]
    strict_bil = all(bil_arr)
    first_cl = next((k for k, b in enumerate(bil_arr) if not b), None)

    consec_lost = 0
    first_irrev = None
    irrev_reason = None
    for k, st in enumerate(states[: H + 1]):
        if not st["bilateral"]:
            consec_lost += 1
        else:
            consec_lost = 0
        if st["table_drop"] or st["ground_drop"] or st["support_drop"]:
            first_irrev = k
            irrev_reason = "drop_latch"
            break
        if consec_lost >= 10:
            first_irrev = k
            irrev_reason = "sustained_contact_loss_10steps"
            break
        if st["e_pos_mm"] > 35.0 or st["dtheta_deg"] > 35.0:
            first_irrev = k
            irrev_reason = "pose_blowup"
            break

    dz0, dzh = s0["dz_mm"], sh["dz_mm"]
    dx0, dxh = s0["dx_mm"], sh["dx_mm"]
    dth0, dthh = s0["dtheta_deg"], sh["dtheta_deg"]
    al0, alh = s0["alpha_up_deg"], sh["alpha_up_deg"]

    orc_dz = oracle_obs_states["e_signed_mm"][:, 2]
    orc_dth = oracle_obs_states["dtheta_deg"]
    orc_al = oracle_obs_states["alpha_up_deg"]
    orc_raw = oracle_obs_states["raw_actions"]
    n_orc = len(orc_dz)
    first_div = None
    first_div_dim = None
    k_cmp_max = min(H, rem, n_orc - tr - 1)
    for k in range(1, k_cmp_max + 1):
        st = states[k]
        ddz = abs(st["dz_mm"] - float(orc_dz[tr + k]))
        ddth = abs(st["dtheta_deg"] - float(orc_dth[tr + k]))
        dal = abs(st["alpha_up_deg"] - float(orc_al[tr + k]))
        if ddz > 2.0 or ddth > 2.0 or dal > 5.0:
            first_div = k
            first_div_dim = "dz" if ddz > 2.0 else ("dtheta" if ddth > 2.0 else "alpha_up")
            break

    t_orc_end = min(tr + H, int(item["seg_end"]) - 1)
    orc_al_end = float(orc_al[t_orc_end])
    orc_dz_end = float(orc_dz[t_orc_end])

    acts = np.stack(actions[:H], axis=0)
    prim_ch = [3, 4, 5] if sk == "CORRECT_DTHETA" else ([2, 6] if sk == "FINAL_DOWN_AND_SETTLE" else [0, 2, 3, 4, 6])
    osc_flips = 0
    osc_pairs = 0
    for c in prim_ch:
        v = acts[:, c]
        for k in range(1, len(v)):
            if abs(v[k]) > 0.05 and abs(v[k - 1]) > 0.05:
                osc_pairs += 1
                if (v[k] > 0) != (v[k - 1] > 0):
                    osc_flips += 1
    osc_rate = float(osc_flips / max(1, osc_pairs))

    k_wd = min(10, rem, H, n_orc - tr)
    wd_count = 0
    wd_tot = 0
    for k in range(k_wd):
        for c in prim_ch:
            if abs(float(orc_raw[tr + k, c])) > 0.05:
                wd_tot += 1
                if np.sign(float(acts[k, c])) != np.sign(float(orc_raw[tr + k, c])):
                    wd_count += 1
    wrong_dir_action_rate_early = float(wd_count / max(1, wd_tot)) if wd_tot > 0 else 0.0

    force_imb = abs(sh["fn_L"] - sh["fn_R"]) / max(sh["fn_tot"], 1e-3)
    dz_red = dz0 - dzh
    dth_red = dth0 - dthh
    dx_drift = abs(dxh - dx0)
    dth_growth = max(0.0, dthh - dth0)
    epos_growth = max(0.0, sh["e_pos_mm"] - s0["e_pos_mm"])

    useful = False
    phys_wrong_dir = False
    if sk == "CORRECT_DTHETA":
        useful = bool(strict_bil and (dth_red >= 2.0 or dthh <= 6.0) and dx_drift <= 3.0)
        phys_wrong_dir = bool(dthh > dth0 + 1.5)
    elif sk == "FINAL_DOWN_AND_SETTLE":
        useful = bool(
            strict_bil
            and sh["fn_tot"] >= 8.0
            and force_imb <= 0.45
            and sh["v_rel_norm"] <= 0.02
            and abs(dzh - dz0) <= 1.5
            and dth_growth <= 1.5
            and dx_drift <= 1.5
        )
        phys_wrong_dir = bool(abs(dzh - dz0) > 2.5 or dth_growth > 2.0)
    elif sk == "CORRECT_DZ_INWARD":
        orc_delta_al = orc_al_end - al0
        al_delta = alh - al0
        if cond in ("1_early_entry", "2_contact_S1_or_toUP", "5_late_return_down_small_err", "6_near_stabilization"):
            if abs(orc_delta_al) > 5.0:
                sgn = 1.0 if orc_delta_al > 0 else -1.0
                al_ok = (al_delta * sgn >= 0.3 * abs(orc_delta_al)) and (abs(alh - orc_al_end) <= 25.0)
                phys_wrong_dir = bool((al_delta * sgn < -5.0) or (dzh > dz0 + 2.5))
            else:
                al_ok = abs(alh - orc_al_end) <= 8.0
                phys_wrong_dir = bool((abs(alh - orc_al_end) > 15.0) or (dzh > dz0 + 2.5))
            dz_bound = abs(dzh - dz0) <= 5.0 if cond in ("1_early_entry", "2_contact_S1_or_toUP") else abs(dzh) <= 12.5
            useful = bool(strict_bil and al_ok and dz_bound and dth_growth <= 3.0 and dx_drift <= 4.0)
        elif cond == "3_slip_dualloop_large_err":
            useful = bool(strict_bil and (dz_red >= 1.0 or dzh <= 12.0) and dth_growth <= 3.0 and dx_drift <= 4.0)
            phys_wrong_dir = bool(dzh > dz0 + 2.0)
        elif cond == "4_contact_brake_regrip":
            useful = bool(strict_bil and sh["fn_tot"] >= 8.0 and abs(dzh - dz0) <= 2.5 and dth_growth <= 3.0)
            phys_wrong_dir = bool(dzh > dz0 + 3.0 or dzh < dz0 - 4.0)

    return {
        "H": int(H),
        "within_expert_skill_duration": bool(H <= rem),
        "strict_bilateral_survival": bool(strict_bil),
        "terminal_bilateral": bool(sh["bilateral"]),
        "first_contact_loss_step": first_cl,
        "irreversible_failure": bool(first_irrev is not None),
        "first_irreversible_step": first_irrev,
        "irrev_reason": irrev_reason,
        "first_physical_divergence_step": first_div,
        "first_div_dim": first_div_dim,
        "useful_local_control": bool(useful),
        "phys_wrong_direction": bool(phys_wrong_dir),
        "wrong_dir_action_rate_early": wrong_dir_action_rate_early,
        "oscillation_flip_rate": osc_rate,
        "dz_0_mm": float(dz0),
        "dz_H_mm": float(dzh),
        "dz_reduction_mm": float(dz_red),
        "oracle_dz_end_mm": float(orc_dz_end),
        "dtheta_0_deg": float(dth0),
        "dtheta_H_deg": float(dthh),
        "dtheta_reduction_deg": float(dth_red),
        "dtheta_growth_deg": float(dth_growth),
        "dx_drift_mm": float(dx_drift),
        "epos_growth_mm": float(epos_growth),
        "alpha_up_0_deg": float(al0),
        "alpha_up_H_deg": float(alh),
        "oracle_alpha_up_end_deg": float(orc_al_end),
        "fn_tot_0_N": float(s0["fn_tot"]),
        "fn_tot_H_N": float(sh["fn_tot"]),
        "force_imbalance_H": float(force_imb),
        "v_rel_H_mps": float(sh["v_rel_norm"]),
    }


def run_rollout(
    env,
    defaults,
    *,
    item: dict[str, Any],
    z: np.lib.npyio.NpzFile,
    cap: dict,
    ring: D15SkillRingPolicy,
    max_H: int = 160,
    extra_checkpoints: tuple[int, ...] = (),
) -> dict[str, Any]:
    tr = int(item["t_restart"])
    restore_ic(env, cap, defaults=defaults)
    obs_arr = np.asarray(z["observations"], np.float32)
    prev_arr = np.asarray(z["prev_actions"], np.float32)
    sk_arr = np.asarray([SKILL_TO_ID[str(s)] for s in z["skills"]], np.int64)
    ring.prefill(obs_arr[:tr], prev_arr[:tr], sk_arr[:tr] if ring.arm == "B" else None)

    states: list[dict[str, Any]] = [_measure_step(env.sim)]
    actions: list[np.ndarray] = []

    for k in range(max_H):
        if k == 0:
            obs_k = obs_arr[tr]
            prev_k = prev_arr[tr]
        else:
            obs_k = np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                np.float32,
            )
            prev_k = np.asarray(env._prev, np.float32)

        _tok, _res, act = ring.step(obs_k, prev_k)
        actions.append(act)
        step_legal(env.sim, act)
        env._prev = act.copy()
        states.append(_measure_step(env.sim))

    oracle_obs_states = {
        "e_signed_mm": z["e_signed_mm"],
        "dtheta_deg": z["dtheta_deg"],
        "alpha_up_deg": z["alpha_up_deg"],
        "raw_actions": z["raw_actions"],
    }
    eval_hs = sorted(set(list(HORIZONS) + list(extra_checkpoints)))
    by_h = {
        str(H): _evaluate_horizon(
            item=item, H=H, states=states, actions=actions, oracle_obs_states=oracle_obs_states
        )
        for H in eval_hs
        if H <= max_H
    }
    # Compact sampled trace every 5 steps + steps 0..5 for Part F failure attribution
    trace_idx = sorted(set(list(range(0, min(11, max_H + 1))) + list(range(0, max_H + 1, 5))))
    trace = [
        {
            "k": int(k),
            "bil": bool(states[k]["bilateral"]),
            "dz": round(states[k]["dz_mm"], 3),
            "dx": round(states[k]["dx_mm"], 3),
            "dth": round(states[k]["dtheta_deg"], 3),
            "al": round(states[k]["alpha_up_deg"], 2),
            "fn": round(states[k]["fn_tot"], 2),
            "grip_act": round(float(actions[k][6]), 3) if k < len(actions) else None,
            "vz_act": round(float(actions[k][2]), 3) if k < len(actions) else None,
        }
        for k in trace_idx
    ]
    return {
        **item,
        "by_horizon": by_h,
        "trace": trace,
    }


def _agg_rollouts(rows: list[dict[str, Any]], H_key: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    hs = [r["by_horizon"][H_key] for r in rows if H_key in r["by_horizon"]]
    if not hs:
        return {"n": 0}
    cls = [h["first_contact_loss_step"] for h in hs if h["first_contact_loss_step"] is not None]
    irrs = [h["first_irreversible_step"] for h in hs if h["first_irreversible_step"] is not None]
    divs = [h["first_physical_divergence_step"] for h in hs if h["first_physical_divergence_step"] is not None]
    return {
        "n": len(hs),
        "within_expert_frac": float(np.mean([h["within_expert_skill_duration"] for h in hs])),
        "strict_bilateral_survival": float(np.mean([h["strict_bilateral_survival"] for h in hs])),
        "terminal_bilateral": float(np.mean([h["terminal_bilateral"] for h in hs])),
        "useful_local_control_rate": float(np.mean([h["useful_local_control"] for h in hs])),
        "irreversible_failure_rate": float(np.mean([h["irreversible_failure"] for h in hs])),
        "phys_wrong_direction_rate": float(np.mean([h["phys_wrong_direction"] for h in hs])),
        "mean_wrong_dir_action_rate_early": float(np.mean([h["wrong_dir_action_rate_early"] for h in hs])),
        "mean_oscillation_flip_rate": float(np.mean([h["oscillation_flip_rate"] for h in hs])),
        "mean_dz_reduction_mm": float(np.mean([h["dz_reduction_mm"] for h in hs])),
        "mean_dtheta_reduction_deg": float(np.mean([h["dtheta_reduction_deg"] for h in hs])),
        "mean_dtheta_growth_deg": float(np.mean([h["dtheta_growth_deg"] for h in hs])),
        "mean_dx_drift_mm": float(np.mean([h["dx_drift_mm"] for h in hs])),
        "mean_epos_growth_mm": float(np.mean([h["epos_growth_mm"] for h in hs])),
        "first_contact_loss_median": float(np.median(cls)) if cls else None,
        "first_contact_loss_min": int(min(cls)) if cls else None,
        "n_contact_loss": len(cls),
        "first_irreversible_median": float(np.median(irrs)) if irrs else None,
        "n_irreversible": len(irrs),
        "first_divergence_median": float(np.median(divs)) if divs else None,
        "n_diverged": len(divs),
    }


def run_seed_worker(seed: int) -> list[dict[str, Any]]:
    panel = select_restart_panel()
    ext = json.loads((OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))
    ep_meta = {e["traj_id"]: e for e in ext["episodes"] if e["split"] == "val"}
    npz_cache = {tid: np.load(OUT / m["npz_relpath"], allow_pickle=True) for tid, m in ep_meta.items()}
    cap_cache = {}
    for tid, m in ep_meta.items():
        blob = pickle.loads((OUT / m["val_captures_relpath"]).read_bytes())
        cap_cache[tid] = blob["captures"] if isinstance(blob, dict) and "captures" in blob else blob

    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    # CPU avoids batch=1 CUDA kernel launch overhead (~2x faster per step)
    device = torch.device("cpu")

    ckpt_a = OUT / "checkpoints" / f"seed_{seed}" / "ArmA_Flat" / "checkpoint_upd_1600.pt"
    ckpt_b = OUT / "checkpoints" / f"seed_{seed}" / "ArmB_SkillCond" / "checkpoint_upd_1600.pt"
    mod_a, book, _ = load_d15_checkpoint(ckpt_a, device)
    mod_b, _, _ = load_d15_checkpoint(ckpt_b, device)
    mods_c = {}
    for sk in SKILL_NAMES:
        ckpt_c = OUT / "checkpoints" / f"seed_{seed}" / f"ArmC_{sk}" / "checkpoint_upd_1600.pt"
        mc, _, _ = load_d15_checkpoint(ckpt_c, device)
        mods_c[sk] = mc

    seed_rollouts: list[dict[str, Any]] = []
    for arm_name in ("ArmA_Flat", "ArmB_SkillCond", "ArmC_Specialists"):
        t_arm = time.time()
        arm_code = "A" if arm_name == "ArmA_Flat" else ("B" if arm_name == "ArmB_SkillCond" else "C")
        for item in panel:
            sk = item["skill"]
            model = mod_a if arm_code == "A" else (mod_b if arm_code == "B" else mods_c[sk])
            ring = D15SkillRingPolicy(
                model,
                arm_code,
                book,
                device,
                max_pos=CTX,
                fixed_skill_id=SKILL_TO_ID[sk] if arm_code == "B" else None,
            )
            extra_ck = (25,) if sk == "FINAL_DOWN_AND_SETTLE" else ((20, 35) if sk == "CORRECT_DTHETA" else ())
            res = run_rollout(
                env,
                defaults,
                item=item,
                z=npz_cache[item["traj_id"]],
                cap=cap_cache[item["traj_id"]][item["t_restart"]],
                ring=ring,
                max_H=160,
                extra_checkpoints=extra_ck,
            )
            res["seed"] = int(seed)
            res["arm"] = arm_name
            seed_rollouts.append(res)
        print(f"  [Part E] seed={seed} {arm_name:<16} done in {time.time() - t_arm:.1f}s", flush=True)

    shard_path = OUT / "part_e_shards" / f"rollouts_seed_{seed}.json"
    write_json(shard_path, seed_rollouts)
    return seed_rollouts


def merge_and_finalize(total_wall_sec: float = 0.0) -> tuple[dict[str, Any], dict[str, Any]]:
    panel = select_restart_panel()
    ext = json.loads((OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))
    ep_meta = {e["traj_id"]: e for e in ext["episodes"] if e["split"] == "val"}
    npz_cache = {tid: np.load(OUT / m["npz_relpath"], allow_pickle=True) for tid, m in ep_meta.items()}

    # Oracle reference self-check using exact same _evaluate_horizon logic
    oracle_ref = []
    oracle_self_check = []
    for item in panel:
        z = npz_cache[item["traj_id"]]
        tr = item["t_restart"]
        end = item["seg_end"]
        dz0 = float(z["e_signed_mm"][tr, 2])
        dth0 = float(z["dtheta_deg"][tr])
        al0 = float(z["alpha_up_deg"][tr])
        ref_h = {}
        for H in (25, 35, 40, 80, 160):
            te = min(tr + H, end - 1)
            ref_h[str(H)] = {
                "within_expert_skill": bool(H <= item["expert_remaining"]),
                "bilateral_all": bool(np.all(z["bilateral"][tr : te + 1])),
                "dz_0_mm": dz0,
                "dz_end_mm": float(z["e_signed_mm"][te, 2]),
                "dz_reduction_mm": dz0 - float(z["e_signed_mm"][te, 2]),
                "dtheta_0_deg": dth0,
                "dtheta_end_deg": float(z["dtheta_deg"][te]),
                "dtheta_reduction_deg": dth0 - float(z["dtheta_deg"][te]),
                "alpha_up_0_deg": al0,
                "alpha_up_end_deg": float(z["alpha_up_deg"][te]),
            }
        oracle_ref.append({**item, "oracle_by_horizon": ref_h})

        # Golden check on Oracle's own clean trajectory up to min(160, seg_end-1-tr)
        rem_avail = end - 1 - tr
        if rem_avail >= 25:
            h_chk = min(160, rem_avail)
            orc_states = [
                {
                    "dx_mm": float(z["e_signed_mm"][tr + k, 0]),
                    "dy_mm": float(z["e_signed_mm"][tr + k, 1]),
                    "dz_mm": float(z["e_signed_mm"][tr + k, 2]),
                    "e_pos_mm": float(z["e_pos_mm"][tr + k]),
                    "dtheta_deg": float(z["dtheta_deg"][tr + k]),
                    "alpha_up_deg": float(z["alpha_up_deg"][tr + k]),
                    "bilateral": bool(z["bilateral"][tr + k]),
                    "fn_L": float(z["fn_L"][tr + k]),
                    "fn_R": float(z["fn_R"][tr + k]),
                    "fn_tot": float(z["fn_tot"][tr + k]),
                    "v_rel_norm": float(z["v_rel_norm"][tr + k]),
                    "w_rel_norm": float(z["w_rel_norm"][tr + k]),
                    "obj_z": float(z["obj_z"][tr + k]),
                    "contact_mode": str(z["contact_mode"][tr + k]),
                    "table_drop": False,
                    "ground_drop": False,
                    "support_drop": False,
                }
                for k in range(h_chk + 1)
            ]
            orc_acts = [z["raw_actions"][tr + k] for k in range(h_chk)]
            orc_obs = {
                "e_signed_mm": z["e_signed_mm"],
                "dtheta_deg": z["dtheta_deg"],
                "alpha_up_deg": z["alpha_up_deg"],
                "raw_actions": z["raw_actions"],
            }
            chk = _evaluate_horizon(item=item, H=h_chk, states=orc_states, actions=orc_acts, oracle_obs_states=orc_obs)
            oracle_self_check.append({"restart_id": item["restart_id"], "H_checked": h_chk, "useful": chk["useful_local_control"], "bil": chk["strict_bilateral_survival"], "irrev": chk["irreversible_failure"], "wrong_dir": chk["phys_wrong_direction"]})

    all_rollouts: list[dict[str, Any]] = []
    for sd in SEEDS:
        sp = OUT / "part_e_shards" / f"rollouts_seed_{sd}.json"
        all_rollouts.extend(json.loads(sp.read_text(encoding="utf-8")))

    by_arm_skill: dict[str, dict[str, Any]] = {}
    by_arm_cond: dict[str, dict[str, Any]] = {}
    by_arm_donor: dict[str, dict[str, Any]] = {}
    by_arm_seed: dict[str, dict[str, Any]] = {}
    contact_survival: dict[str, Any] = {"by_arm_skill": {}, "by_arm_condition": {}, "by_arm_donor": {}}

    for arm_name in ("ArmA_Flat", "ArmB_SkillCond", "ArmC_Specialists"):
        arm_rows = [r for r in all_rollouts if r["arm"] == arm_name]
        by_arm_skill[arm_name] = {}
        by_arm_cond[arm_name] = {}
        by_arm_donor[arm_name] = {}
        by_arm_seed[arm_name] = {}
        contact_survival["by_arm_skill"][arm_name] = {}
        contact_survival["by_arm_condition"][arm_name] = {}
        contact_survival["by_arm_donor"][arm_name] = {}

        for sk in SKILL_NAMES:
            sk_rows = [r for r in arm_rows if r["skill"] == sk]
            hs = ["25", "40", "80", "160"] if sk == "FINAL_DOWN_AND_SETTLE" else (["20", "35", "40", "80", "160"] if sk == "CORRECT_DTHETA" else ["40", "80", "160"])
            by_arm_skill[arm_name][sk] = {h: _agg_rollouts(sk_rows, h) for h in hs}
            contact_survival["by_arm_skill"][arm_name][sk] = {
                h: {
                    "n": by_arm_skill[arm_name][sk][h]["n"],
                    "strict_bilateral_survival": by_arm_skill[arm_name][sk][h]["strict_bilateral_survival"],
                    "terminal_bilateral": by_arm_skill[arm_name][sk][h]["terminal_bilateral"],
                    "first_contact_loss_median": by_arm_skill[arm_name][sk][h]["first_contact_loss_median"],
                    "first_contact_loss_min": by_arm_skill[arm_name][sk][h]["first_contact_loss_min"],
                    "n_contact_loss": by_arm_skill[arm_name][sk][h]["n_contact_loss"],
                    "irreversible_failure_rate": by_arm_skill[arm_name][sk][h]["irreversible_failure_rate"],
                    "first_irreversible_median": by_arm_skill[arm_name][sk][h]["first_irreversible_median"],
                    "first_divergence_median": by_arm_skill[arm_name][sk][h]["first_divergence_median"],
                }
                for h in hs
            }
            by_arm_seed[arm_name][sk] = {
                str(sd): {h: _agg_rollouts([r for r in sk_rows if r["seed"] == sd], h) for h in hs}
                for sd in SEEDS
            }

        for cond in sorted({r["condition"] for r in arm_rows}):
            c_rows = [r for r in arm_rows if r["condition"] == cond]
            by_arm_cond[arm_name][cond] = {h: _agg_rollouts(c_rows, h) for h in ("40", "80", "160")}
            contact_survival["by_arm_condition"][arm_name][cond] = {
                h: {
                    "n": by_arm_cond[arm_name][cond][h]["n"],
                    "strict_bilateral_survival": by_arm_cond[arm_name][cond][h]["strict_bilateral_survival"],
                    "useful_local_control_rate": by_arm_cond[arm_name][cond][h]["useful_local_control_rate"],
                    "first_contact_loss_median": by_arm_cond[arm_name][cond][h]["first_contact_loss_median"],
                    "first_divergence_median": by_arm_cond[arm_name][cond][h]["first_divergence_median"],
                    "irreversible_failure_rate": by_arm_cond[arm_name][cond][h]["irreversible_failure_rate"],
                }
                for h in ("40", "80", "160")
            }

        for donor in sorted({r["donor_id"] for r in arm_rows}):
            d_rows = [r for r in arm_rows if r["donor_id"] == donor]
            by_arm_donor[arm_name][donor] = {
                sk: {h: _agg_rollouts([r for r in d_rows if r["skill"] == sk], h) for h in ("40", "80", "160")}
                for sk in SKILL_NAMES
                if any(r["skill"] == sk for r in d_rows)
            }
            contact_survival["by_arm_donor"][arm_name][donor] = {
                h: _agg_rollouts(d_rows, h) for h in ("40", "80", "160")
            }

    local_metrics = {
        "provenance": {
            "total_wall_sec": total_wall_sec,
            "checkpoint_budget": "upd_1600_primary",
            "seeds": list(SEEDS),
            "n_restarts_per_arm_seed": len(panel),
            "total_rollouts": len(all_rollouts),
            "handoff_masked_during_rollout": True,
            "fixed_skill_during_rollout": True,
            "oracle_fsm_advanced_off_policy": False,
            "data_limited_caveats": {
                "CORRECT_DTHETA": "ONLY 1 donor / 1 ep / expert_remaining=35 (< H=40, 80, 160); 0 restore_down steps",
                "FINAL_DOWN_AND_SETTLE": "expert_remaining=25 (< H=40, 80, 160); H=40/80/160 test extended hold stability",
            },
        },
        "oracle_metric_self_check": {
            "n": len(oracle_self_check),
            "useful_frac": float(np.mean([x["useful"] for x in oracle_self_check])),
            "bilateral_frac": float(np.mean([x["bil"] for x in oracle_self_check])),
            "irrev_frac": float(np.mean([x["irrev"] for x in oracle_self_check])),
            "wrong_dir_frac": float(np.mean([x["wrong_dir"] for x in oracle_self_check])),
            "failures": [x for x in oracle_self_check if not x["useful"] or x["irrev"] or x["wrong_dir"]],
        },
        "restart_panel": panel,
        "oracle_reference": oracle_ref,
        "by_arm_skill": by_arm_skill,
        "by_arm_condition": by_arm_cond,
        "by_arm_donor": by_arm_donor,
        "by_arm_seed": by_arm_seed,
        "per_rollout": all_rollouts,
    }
    write_json(OUT / "LOCAL_CLOSED_LOOP_METRICS.json", local_metrics)
    write_json(OUT / "CONTACT_SURVIVAL_METRICS.json", contact_survival)
    print(
        f"[D15 Part E] Merged {len(all_rollouts)} rollouts. Oracle self-check useful="
        f"{local_metrics['oracle_metric_self_check']['useful_frac']:.3f}, "
        f"failures={len(local_metrics['oracle_metric_self_check']['failures'])}",
        flush=True,
    )
    return local_metrics, contact_survival


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--merge-only", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    if args.merge_only:
        merge_and_finalize(total_wall_sec=0.0)
        return
    if args.seed is not None:
        run_seed_worker(args.seed)
        return
    for sd in SEEDS:
        run_seed_worker(sd)
    merge_and_finalize(total_wall_sec=time.time() - t0)


if __name__ == "__main__":
    main()
