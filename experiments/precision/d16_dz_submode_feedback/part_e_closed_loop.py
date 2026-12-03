"""Part E — Submode-local fp32 closed-loop evaluation (E1–E6).

Evaluates all 4 factorial arms (A/B/C/D, seeds 20/21/22, upd=1600, fp32 CPU)
alongside Raw Oracle and M111-encoded Oracle references across all 8
CORRECT_DZ_INWARD validation episodes (5 validation donors).

Deliverables written under results/experiments/d16_dz_submode_feedback/:
  - LOCAL_CLOSED_LOOP_METRICS.json  (E1 within-submode + stress tests + E2 guards)
  - BRAKE_REGRIP_ANALYSIS.json      (E3 contact_brake_regrip metrics)
  - SLIP_DUALLOOP_ANALYSIS.json     (E4 slip_dualloop metrics)
  - RETURN_DOWN_ANALYSIS.json       (E5 return_DOWN metrics + trajectory classes)

Supports parallel workers:
  --worker ref      (RawOracle + M111Oracle)
  --worker seed_20  (Arms A/B/C/D seed 20 + E2 guard & privileged schedule)
  --worker seed_21  (...)
  --worker seed_22  (...)
  --worker agg      (aggregate shards -> 4 Part E JSON deliverables)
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
from envs.observations.airborne_obs import observe_airborne
from envs.step_legal import step_legal
from experiments.precision.d14_horizon_corrected_eval.fast_policy import _causal_mask
from experiments.precision.d16_dz_submode_feedback.d16_models import (
    arm_uses_submode,
    arm_zeros_prev,
    load_d16_checkpoint,
)
from experiments.precision.d16_dz_submode_feedback.io_util import write_json
from experiments.precision.d16_dz_submode_feedback.paths import (
    CRITICAL_SUBMODES,
    CTX,
    D15_OUT,
    D16_OUT,
    SEEDS,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_ic,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, load_m111_book

OUT = D16_OUT
OUT_SHARDS = OUT / "part_e_shards"
WORKING_POS_MM = 12.0
BALANCED_HORIZONS = (10, 20, 40, 80, 160)
ARM_SPECS = {
    "ArmA_Baseline": {"arm": "A", "use_submode": False, "zero_prev": False},
    "ArmB_SubmodeCond": {"arm": "B", "use_submode": True, "zero_prev": False},
    "ArmC_ObsOnly": {"arm": "C", "use_submode": False, "zero_prev": True},
    "ArmD_SubmodeObsOnly": {"arm": "D", "use_submode": True, "zero_prev": True},
}
CRITICAL_CONDITIONS = (
    "pre_slip_hold_entry",
    "slip_dualloop_entry",
    "contact_brake_regrip_entry",
    "return_DOWN_entry",
    "return_DOWN_late",
)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_ckpt_map() -> dict[tuple[str, int], Path]:
    cm = read_json(OUT / "CHECKPOINT_MANIFEST.json")
    return {(r["arm"], int(r["seed"])): Path(r["snapshots"]["1600"]) for r in cm["runs"]}


class D16ClosedLoopPolicy:
    """Strict fp32 causal CTX=160 policy for Arms A, B, C, D."""

    def __init__(
        self,
        model,
        arm_name: str,
        book: np.ndarray,
        device: torch.device,
        *,
        max_pos: int = CTX,
    ):
        spec = ARM_SPECS[arm_name]
        self.model = model.float()
        self.arm_name = arm_name
        self.use_submode = bool(spec["use_submode"])
        self.zero_prev = bool(spec["zero_prev"])
        self.book = np.asarray(book, np.float32)
        self.device = device
        self.max_pos = int(max_pos)
        self.obs: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.prev: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.sub_ids: deque[int] = deque(maxlen=self.max_pos)

    def prefill(
        self,
        obs_hist: np.ndarray,
        prev_hist: np.ndarray,
        sub_hist: np.ndarray,
    ) -> None:
        self.obs.clear()
        self.prev.clear()
        self.sub_ids.clear()
        n = len(obs_hist)
        start = max(0, n - (self.max_pos - 1))
        for i in range(start, n):
            self.obs.append(np.asarray(obs_hist[i], np.float32))
            if self.zero_prev:
                self.prev.append(np.zeros(7, np.float32))
            else:
                self.prev.append(np.asarray(prev_hist[i], np.float32))
            self.sub_ids.append(int(sub_hist[i]))

    def step(
        self,
        obs_np: np.ndarray,
        prev_np: np.ndarray,
        submode_id: int,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        self.obs.append(np.asarray(obs_np, np.float32))
        if self.zero_prev:
            self.prev.append(np.zeros(7, np.float32))
        else:
            self.prev.append(np.asarray(prev_np, np.float32))
        self.sub_ids.append(int(submode_id))

        o = torch.as_tensor(np.stack(self.obs), dtype=torch.float32, device=self.device)
        p = torch.as_tensor(np.stack(self.prev), dtype=torch.float32, device=self.device)
        s = torch.as_tensor(list(self.sub_ids), dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits, resid = self._forward_last(o, p, s)

        lg = logits[-1].float().clone()
        lg[HANDOFF] = float("-inf")
        tok = int(torch.argmax(lg).item())
        res = resid[-1].float().detach().cpu().numpy().astype(np.float32)
        act = np.clip(self.book[tok] + res, -1.0, 1.0).astype(np.float32)
        return tok, res, act

    def _forward_last(self, obs: torch.Tensor, prev: torch.Tensor, sub: torch.Tensor):
        if self.zero_prev:
            prev = torch.zeros_like(prev)
        x = torch.cat([obs, prev], dim=-1)
        t = x.shape[-2]
        h = self.model.in_proj(x) + self.model.pos(torch.arange(t, device=x.device))
        if self.use_submode:
            h = h + self.model.submode_emb(sub)
        mask = _causal_mask(t, x.device, int(self.model.max_pos)).contiguous()
        try:
            ctx = self.model.enc(h.unsqueeze(0), mask=mask, is_causal=True)[0]
        except TypeError:
            ctx = self.model.enc(h.unsqueeze(0), mask=mask)[0]
        logits = self.model.logits(ctx)
        res = self.model.res_cap * torch.tanh(self.model.res(ctx))
        return logits, res


def select_restart_panel() -> list[dict[str, Any]]:
    """Build deterministic matched restart panel across all 8 val CORRECT_DZ_INWARD eps."""
    ext = json.loads((D15_OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))
    val_eps = [e for e in ext["episodes"] if e["split"] == "val"]
    panel: list[dict[str, Any]] = []

    for ep in val_eps:
        tid = ep["traj_id"]
        donor_id = ep["donor_id"]
        z = np.load(D15_OUT / ep["npz_relpath"], allow_pickle=True)
        blob = pickle.loads((D15_OUT / ep["val_captures_relpath"]).read_bytes())
        caps = blob["captures"] if isinstance(blob, dict) and "captures" in blob else blob
        cap_keys = sorted(int(k) for k in caps.keys())
        skills = [str(s) for s in z["skills"]]
        if "CORRECT_DZ_INWARD" not in skills:
            continue
        dz_len = sum(1 for s in skills if s == "CORRECT_DZ_INWARD")
        subphases = [str(s) for s in z["subphases"][:dz_len]]
        subs = [SUBPHASE_TO_SUBMODE[s] for s in subphases]

        def _bounds(sm_name: str) -> tuple[int, int]:
            idxs = [i for i, s in enumerate(subs) if s == sm_name]
            return idxs[0], idxs[-1] + 1

        t_s1, e_s1 = _bounds("S1_prep")
        t_up, e_up = _bounds("to_UP")
        t_psh, e_psh = _bounds("pre_slip_hold")
        t_slip, e_slip = _bounds("slip_dualloop")
        t_brk, e_brk = _bounds("contact_brake_regrip")
        t_eh, e_eh = _bounds("exit_hold")
        t_ret, e_ret = _bounds("return_DOWN")
        t_es, e_es = _bounds("exit_settle")

        # Match D15 non-entry restarts for direct comparison
        cand_mid = [
            k
            for k in cap_keys
            if 0 <= k < dz_len
            and subphases[k] in ("dzIn_shallow_s1_tip", "dzIn_to_UP", "dzIn_to_UP_adaptive_fallback")
            and k >= 100
        ][0]
        cand_ret_late = [
            k
            for k in cap_keys
            if 0 <= k < dz_len and "return_DOWN" in subphases[k] and 180 <= (dz_len - k) <= 230
        ][-1]
        cand_ret_near = [
            k
            for k in cap_keys
            if 0 <= k < dz_len and 42 <= (dz_len - k) <= 65 and (k - cand_ret_late) >= 100
        ][-1]

        picks = [
            ("S1_prep_entry", "S1_prep", t_s1, e_s1, False),
            ("S1_mid_or_toUP", subs[cand_mid], cand_mid, _bounds(subs[cand_mid])[1], False),
            ("to_UP_entry", "to_UP", t_up, e_up, False),
            ("pre_slip_hold_entry", "pre_slip_hold", t_psh, e_psh, False),
            ("slip_dualloop_entry", "slip_dualloop", t_slip, e_slip, False),
            ("contact_brake_regrip_entry", "contact_brake_regrip", t_brk, e_brk, False),
            ("exit_hold_entry", "exit_hold", t_eh, e_eh, False),
            ("return_DOWN_entry", "return_DOWN", t_ret, e_ret, False),
            ("return_DOWN_late", "return_DOWN", cand_ret_late, e_ret, False),
            ("return_DOWN_near_exit", "return_DOWN", cand_ret_near, e_ret, False),
            ("exit_settle_entry", "exit_settle", t_es, e_es, False),
        ]

        # Also include slip_nudge_entry on the 1 episode that executes it (marked data_limited)
        if "slip_nudge" in subs:
            t_ndg, e_ndg = _bounds("slip_nudge")
            picks.append(("slip_nudge_entry", "slip_nudge", t_ndg, e_ndg, True))

        # Exact submode segment end checkpoint if < 160
        for cond, sm_name, tr, sub_end, data_lim in picks:
            assert tr in cap_keys, f"{tid} {cond} t={tr} missing in val_captures"
            rem = int(sub_end - tr)
            # Compute audited evaluate_slip_goal axis_tol at slip_dualloop_entry
            dx0, dy0 = float(z["e_signed_mm"][t_slip, 0]), float(z["e_signed_mm"][t_slip, 1])
            bsq = WORKING_POS_MM ** 2 - dx0 ** 2 - dy0 ** 2
            axis_tol = float(np.clip(np.sqrt(max(bsq, 0.0)) if bsq > 0 else 3.0, 3.0, 8.0))
            panel.append(
                {
                    "restart_id": f"{tid}__{cond}_t{tr}",
                    "traj_id": tid,
                    "donor_id": donor_id,
                    "npz_relpath": ep["npz_relpath"],
                    "val_captures_relpath": ep["val_captures_relpath"],
                    "condition": cond,
                    "submode": sm_name,
                    "submode_id": SUBMODE_TO_ID[sm_name],
                    "t_restart": int(tr),
                    "sub_end": int(sub_end),
                    "dz_inward_end": int(dz_len),
                    "n_ep_motion": int(len(z["raw_actions"])),
                    "submode_remaining": rem,
                    "subphase_at_restart": subphases[tr],
                    "slip_axis_tol_mm": axis_tol,
                    "slip_dx0_mm": dx0,
                    "data_limited": bool(data_lim),
                }
            )
    return panel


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


def _rollout_episode(
    env,
    snap_dyn: dict,
    cap: dict,
    policy_fn,
    max_steps: int,
    *,
    obs0: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    restore_ic(env, cap, defaults=snap_dyn)
    states = [_measure_step(env.sim)]
    actions: list[np.ndarray] = []
    for k in range(max_steps):
        if k == 0 and obs0 is not None:
            obs_k = np.asarray(obs0, np.float32)
        else:
            obs_k = np.asarray(
                observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                np.float32,
            )
        act_k = np.asarray(policy_fn(k, obs_k, states[-1]), np.float32)
        step_legal(env.sim, act_k)
        env._prev = act_k.copy()
        actions.append(act_k.copy())
        states.append(_measure_step(env.sim))
    return states, actions


def _evaluate_horizon(
    item: dict[str, Any],
    H: int,
    states: list[dict[str, Any]],
    actions: list[np.ndarray],
    oracle_trace: dict[str, Any],
) -> dict[str, Any]:
    """Compute physical survival, divergence, and submode-specific useful local control at horizon H."""
    sub_states = states[: H + 1]
    sub_acts = actions[:H]
    bil_arr = np.array([s["bilateral"] for s in sub_states], dtype=bool)
    strict_bil = bool(np.all(bil_arr))
    term_bil = bool(bil_arr[-1])
    first_loss = int(np.where(~bil_arr)[0][0]) if np.any(~bil_arr) else None

    # Contact flicker frequency (bilateral transitions per 100 steps)
    flickers = int(np.sum(bil_arr[1:] != bil_arr[:-1]))
    flicker_per_100 = float(flickers / max(H, 1) * 100.0)

    # Irreversible failure: drop, >=10 consecutive non-bilateral, or severe blowup
    first_irrev = None
    consec_loss = 0
    for k, s in enumerate(sub_states):
        if s["support_drop"] or s["e_pos_mm"] > 35.0 or s["dtheta_deg"] > 35.0:
            first_irrev = k
            break
        consec_loss = 0 if s["bilateral"] else (consec_loss + 1)
        if consec_loss >= 10:
            first_irrev = k
            break

    s0, sh = sub_states[0], sub_states[-1]
    dz0, dzh = s0["dz_mm"], sh["dz_mm"]
    al0, alh = s0["alpha_up_deg"], sh["alpha_up_deg"]
    dth0, dthh = s0["dtheta_deg"], sh["dtheta_deg"]
    dx_drift = max(abs(s["dx_mm"] - s0["dx_mm"]) for s in sub_states)
    dth_growth = dthh - dth0
    dz_arr = np.array([s["dz_mm"] for s in sub_states], float)
    al_arr = np.array([s["alpha_up_deg"] for s in sub_states], float)
    fn_arr = np.array([s["fn_tot"] for s in sub_states], float)
    va_arr = np.array([s["v_along_mm_s"] for s in sub_states], float)
    vr_arr = np.array([s["v_rel_norm"] for s in sub_states], float)
    wr_arr = np.array([s["w_rel_norm"] for s in sub_states], float)
    grip_arr = np.array([float(a[6]) for a in sub_acts], float) if sub_acts else np.zeros(1)

    tr = item["t_restart"]
    dz_orc_end = float(oracle_trace["e_signed_mm"][min(tr + H, len(oracle_trace["e_signed_mm"]) - 1), 2])
    al_orc_end = float(oracle_trace["alpha_up_deg"][min(tr + H, len(oracle_trace["alpha_up_deg"]) - 1)])
    orc_dz_red = dz0 - dz_orc_end
    orc_al_delta = al_orc_end - al0
    dz_red = dz0 - dzh
    al_delta = alh - al0

    # First physical divergence from Oracle (>6mm dz, >12deg alpha_up, or >10 deg dtheta)
    first_div = None
    for k, s in enumerate(sub_states):
        idx_o = min(tr + k, len(oracle_trace["e_signed_mm"]) - 1)
        if (
            not s["bilateral"]
            or abs(s["dz_mm"] - float(oracle_trace["e_signed_mm"][idx_o, 2])) > 6.0
            or abs(s["alpha_up_deg"] - float(oracle_trace["alpha_up_deg"][idx_o])) > 12.0
            or abs(s["dtheta_deg"] - float(oracle_trace["dtheta_deg"][idx_o])) > 10.0
        ):
            first_div = k
            break

    sm = item["submode"]
    cond = item["condition"]
    rem = item["submode_remaining"]
    strict_within = bool(H <= rem)

    # Submode-specific physically grounded useful_local_control
    useful = False
    wrong_dir = False
    if sm in ("pre_slip_hold", "exit_hold", "exit_settle"):
        # Hold / settle: keep bilateral grasp (>=6N), minimal slip, stable posture
        fn_ok = float(fn_arr[-1]) >= 6.0 and float(np.min(fn_arr)) >= 2.0
        still_ok = abs(dzh - dz0) <= 2.0 and abs(alh - al0) <= 10.0 and float(vr_arr[-1]) <= 0.05
        useful = bool(strict_bil and fn_ok and still_ok and dth_growth <= 3.0 and dx_drift <= 3.0)
        wrong_dir = bool(abs(dzh - dz0) > 4.0 or abs(alh - al0) > 20.0)
    elif sm == "contact_brake_regrip":
        # Brake + regrip: freeze dz near entry target (~8mm) WITHOUT overshooting, recover force & damp v_along
        overshoot_target = float(max(0.0, dz0 - float(np.min(dz_arr))))
        v_tol = 2.0 if H <= 10 else 0.9
        useful = bool(
            strict_bil
            and float(fn_arr[-1]) >= 7.0
            and abs(dzh - dz0) <= 1.8
            and overshoot_target <= 2.2
            and abs(float(va_arr[-1])) <= v_tol
            and dth_growth <= 3.0
            and dx_drift <= 3.5
        )
        wrong_dir = bool(overshoot_target > 2.5 or float(np.min(dz_arr)) < -0.5 or dzh - dz0 > 2.5)
    elif sm == "slip_dualloop":
        # Active inward slip toward 0..axis_tol without losing contact or overshooting
        req_red = min(0.35, 0.4 * max(0.0, orc_dz_red)) if H <= 20 else (0.5 if H <= 40 else 1.0)
        # If trajectory reaches brake target early (rem < H), holding around ~8mm is also good if strict_within False
        if strict_within:
            prog_ok = dz_red >= req_red and float(np.min(dz_arr)) >= -1.0
        else:
            prog_ok = dz_red >= min(1.0, 0.5 * max(0.0, orc_dz_red)) and float(np.min(dz_arr)) >= -1.0
        useful = bool(
            strict_bil
            and prog_ok
            and abs(dzh) <= max(abs(dz0) + 1.5, 12.5)
            and dth_growth <= 3.0
            and dx_drift <= 4.0
        )
        wrong_dir = bool(dz_red < -1.0 or float(np.min(dz_arr)) < -1.5)
    elif sm == "slip_nudge":
        useful = bool(strict_bil and abs(dzh - dz0) <= 4.0 and dth_growth <= 3.0 and dx_drift <= 4.0)
    else:
        # Orientation-driven submodes: S1_prep, to_UP, return_DOWN
        if abs(orc_al_delta) > 5.0:
            sgn = 1.0 if orc_al_delta > 0 else -1.0
            prog_ok = (al_delta * sgn >= 0.3 * abs(orc_al_delta)) and (abs(alh - al_orc_end) <= 25.0)
            wrong_dir = bool(al_delta * sgn < -5.0)
        else:
            prog_ok = abs(alh - al_orc_end) <= 8.0
            wrong_dir = bool(abs(alh - al_orc_end) > 20.0)
        dz_ok = abs(dzh - dz0) <= 5.0 and abs(dzh) <= max(abs(dz0) + 2.0, 25.0 if sm != "return_DOWN" else 12.5)
        useful = bool(strict_bil and prog_ok and dz_ok and dth_growth <= 3.5 and dx_drift <= 4.0)

    return {
        "H": int(H),
        "strict_within_submode": strict_within,
        "strict_bilateral_survival": strict_bil,
        "terminal_bilateral": term_bil,
        "first_contact_loss": first_loss,
        "contact_flicker_per_100": flicker_per_100,
        "irreversible_failure": first_irrev is not None,
        "first_irreversible": first_irrev,
        "first_divergence": first_div,
        "useful_local_control": useful,
        "phys_wrong_direction": wrong_dir,
        "dz_0_mm": float(dz0),
        "dz_end_mm": float(dzh),
        "dz_reduction_mm": float(dz_red),
        "alpha_up_0_deg": float(al0),
        "alpha_up_end_deg": float(alh),
        "alpha_up_delta_deg": float(al_delta),
        "dtheta_0_deg": float(dth0),
        "dtheta_end_deg": float(dthh),
        "dtheta_growth_deg": float(dth_growth),
        "dx_drift_max_mm": float(dx_drift),
        "fn_mean": float(np.mean(fn_arr)),
        "fn_min": float(np.min(fn_arr)),
        "fn_max": float(np.max(fn_arr)),
        "fn_end": float(fn_arr[-1]),
        "v_along_mean_mm_s": float(np.mean(va_arr)),
        "v_along_end_mm_s": float(va_arr[-1]),
        "grip_mean": float(np.mean(grip_arr)),
        "grip_end": float(grip_arr[-1]),
    }


def _pack_trace(states: list[dict[str, Any]], actions: list[np.ndarray]) -> dict[str, Any]:
    return {
        "bil": [bool(s["bilateral"]) for s in states],
        "dz": [round(float(s["dz_mm"]), 4) for s in states],
        "dx": [round(float(s["dx_mm"]), 4) for s in states],
        "al": [round(float(s["alpha_up_deg"]), 4) for s in states],
        "dth": [round(float(s["dtheta_deg"]), 4) for s in states],
        "fn": [round(float(s["fn_tot"]), 4) for s in states],
        "va": [round(float(s["v_along_mm_s"]), 4) for s in states],
        "vr": [round(float(s["v_rel_norm"]), 5) for s in states],
        "wr": [round(float(s["w_rel_norm"]), 5) for s in states],
        "grip": [round(float(a[6]), 5) for a in actions],
        "wx": [round(float(a[3]), 5) for a in actions],
        "wy": [round(float(a[4]), 5) for a in actions],
        "wz": [round(float(a[5]), 5) for a in actions],
    }


def run_ref_worker() -> None:
    t0 = time.time()
    OUT_SHARDS.mkdir(parents=True, exist_ok=True)
    panel = select_restart_panel()
    env = make_env()
    snap_dyn = snapshot_default_dynamics(env.sim)
    npz_cache: dict[str, dict[str, np.ndarray]] = {}
    cap_cache: dict[str, dict[int, Any]] = {}
    rows: list[dict[str, Any]] = []

    for item in panel:
        tid = item["traj_id"]
        if tid not in npz_cache:
            z = np.load(D15_OUT / item["npz_relpath"], allow_pickle=True)
            npz_cache[tid] = {k: z[k] for k in z.files}
            blob = pickle.loads((D15_OUT / item["val_captures_relpath"]).read_bytes())
            cap_cache[tid] = blob["captures"] if isinstance(blob, dict) and "captures" in blob else blob

        z = npz_cache[tid]
        tr = item["t_restart"]
        cap = cap_cache[tid][tr]
        rem = item["submode_remaining"]
        avail = item["n_ep_motion"] - tr
        max_h = min(160, avail)
        hs = sorted(set([h for h in BALANCED_HORIZONS if h <= max_h] + ([rem] if 0 < rem <= max_h else [])))

        for ref_name, act_key in (("RawOracle", "raw_actions"), ("M111Oracle", "recon_actions")):
            act_arr = z[act_key]
            states, actions = _rollout_episode(
                env,
                snap_dyn,
                cap,
                lambda k, _obs, _st, arr=act_arr, t0_=tr: arr[t0_ + k],
                max_h,
                obs0=z["observations"][tr],
            )
            by_h = {str(h): _evaluate_horizon(item, h, states, actions, z) for h in hs}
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
                    "trace": _pack_trace(states, actions),
                }
            )

    # Also run RawOracle & M111Oracle E2 slip->brake guard transition on slip_dualloop_entry
    guard_rows: list[dict[str, Any]] = []
    for item in [p for p in panel if p["condition"] == "slip_dualloop_entry"]:
        tid = item["traj_id"]
        z = npz_cache[tid]
        tr = item["t_restart"]
        cap = cap_cache[tid][tr]
        avail = min(item["submode_remaining"] + 34, item["n_ep_motion"] - tr)
        for ref_name, act_key in (("RawOracle", "raw_actions"), ("M111Oracle", "recon_actions")):
            act_arr = z[act_key]
            restore_ic(env, cap, defaults=snap_dyn)
            states = [_measure_step(env.sim)]
            actions = []
            trig_k = None
            for k in range(avail):
                if trig_k is None and abs(states[-1]["dz_mm"]) <= item["slip_axis_tol_mm"]:
                    trig_k = k
                a = np.asarray(act_arr[tr + k], np.float32)
                step_legal(env.sim, a)
                actions.append(a.copy())
                states.append(_measure_step(env.sim))
                if trig_k is not None and (k - trig_k + 1) >= 34:
                    break
            guard_rows.append(
                {
                    "arm": ref_name,
                    "seed": 0,
                    "traj_id": tid,
                    "donor_id": item["donor_id"],
                    "t_restart": tr,
                    "axis_tol_mm": item["slip_axis_tol_mm"],
                    "guard_triggered": trig_k is not None,
                    "trigger_step_k": trig_k,
                    "post_trigger_steps": len(actions) - trig_k if trig_k is not None else 0,
                    "trace": _pack_trace(states, actions),
                }
            )

    (OUT_SHARDS / "rollouts_ref.json").write_text(
        json.dumps({"wall_sec": time.time() - t0, "rollouts": rows, "e2_guard": guard_rows}),
        encoding="utf-8",
    )
    print(f"[ref] done in {time.time() - t0:.1f}s ({len(rows)} E1, {len(guard_rows)} E2)")


def run_seed_worker(seed: int) -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    OUT_SHARDS.mkdir(parents=True, exist_ok=True)

    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    ckpt_map = load_ckpt_map()
    panel = select_restart_panel()
    env = make_env()
    snap_dyn = snapshot_default_dynamics(env.sim)

    npz_cache: dict[str, dict[str, np.ndarray]] = {}
    cap_cache: dict[str, dict[int, Any]] = {}
    sub_hist_cache: dict[str, np.ndarray] = {}
    models: dict[str, Any] = {}
    for arm_name, spec in ARM_SPECS.items():
        cp = ckpt_map[(spec["arm"], int(seed))]
        mdl, _, _ = load_d16_checkpoint(cp, device=device, arm_override=spec["arm"])
        mdl = mdl.float().eval()
        models[arm_name] = mdl

    rows: list[dict[str, Any]] = []
    guard_rows: list[dict[str, Any]] = []
    priv_sched_rows: list[dict[str, Any]] = []

    for item in panel:
        tid = item["traj_id"]
        if tid not in npz_cache:
            z = np.load(D15_OUT / item["npz_relpath"], allow_pickle=True)
            npz_cache[tid] = {k: z[k] for k in z.files}
            blob = pickle.loads((D15_OUT / item["val_captures_relpath"]).read_bytes())
            cap_cache[tid] = blob["captures"] if isinstance(blob, dict) and "captures" in blob else blob
            dz_len = int(sum(1 for s in z["skills"] if str(s) == "CORRECT_DZ_INWARD"))
            sub_hist_cache[tid] = np.array(
                [SUBMODE_TO_ID[SUBPHASE_TO_SUBMODE[str(s)]] for s in z["subphases"][:dz_len]],
                dtype=np.int64,
            )

        z = npz_cache[tid]
        tr = item["t_restart"]
        cap = cap_cache[tid][tr]
        rem = item["submode_remaining"]
        # Run 160 steps on all conditions (so strict_within vs extended stress tests both exist!)
        max_h = 160
        hs = sorted(set(list(BALANCED_HORIZONS) + ([rem] if 0 < rem < 160 else [])))
        obs_hist = z["observations"][:tr]
        prev_hist = z["prev_actions"][:tr]
        sub_hist = sub_hist_cache[tid][:tr]
        prev0 = z["prev_actions"][tr]
        fixed_sid = int(item["submode_id"])

        for arm_name in ARM_SPECS:
            pol = D16ClosedLoopPolicy(models[arm_name], arm_name, book, device)
            pol.prefill(obs_hist, prev_hist, sub_hist)
            prev_holder = [np.asarray(prev0, np.float32)]

            def _step_fn(_k: int, obs_k: np.ndarray, _st: dict[str, Any], _p=pol, _ph=prev_holder, _sid=fixed_sid):
                _, _, act = _p.step(obs_k, _ph[0], _sid)
                _ph[0] = act
                return act

            states, actions = _rollout_episode(
                env, snap_dyn, cap, _step_fn, max_h, obs0=z["observations"][tr]
            )
            by_h = {str(h): _evaluate_horizon(item, h, states, actions, z) for h in hs}
            rows.append(
                {
                    "arm": arm_name,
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
                    "trace": _pack_trace(states, actions),
                }
            )

        # E2 Guard-Triggered Transition on slip_dualloop_entry (max 200 steps + 34 post-trigger)
        if item["condition"] == "slip_dualloop_entry":
            for arm_name in ARM_SPECS:
                pol = D16ClosedLoopPolicy(models[arm_name], arm_name, book, device)
                pol.prefill(obs_hist, prev_hist, sub_hist)
                restore_ic(env, cap, defaults=snap_dyn)
                states = [_measure_step(env.sim)]
                actions = []
                prev_act = np.asarray(prev0, np.float32)
                cur_sid = SUBMODE_TO_ID["slip_dualloop"]
                trig_k = None
                max_g_steps = 200
                for k in range(max_g_steps):
                    if trig_k is None and abs(states[-1]["dz_mm"]) <= item["slip_axis_tol_mm"]:
                        trig_k = k
                        cur_sid = SUBMODE_TO_ID["contact_brake_regrip"]
                    if k == 0:
                        obs_k = np.asarray(z["observations"][tr], np.float32)
                    else:
                        obs_k = np.asarray(
                            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, env._hist),
                            np.float32,
                        )
                    _, _, act = pol.step(obs_k, prev_act, cur_sid)
                    step_legal(env.sim, act)
                    env._prev = act.copy()
                    actions.append(act.copy())
                    prev_act = act
                    states.append(_measure_step(env.sim))
                    if trig_k is not None and (k - trig_k + 1) >= 34:
                        break
                guard_rows.append(
                    {
                        "arm": arm_name,
                        "seed": int(seed),
                        "traj_id": tid,
                        "donor_id": item["donor_id"],
                        "t_restart": tr,
                        "axis_tol_mm": item["slip_axis_tol_mm"],
                        "guard_triggered": trig_k is not None,
                        "trigger_step_k": trig_k,
                        "post_trigger_steps": len(actions) - trig_k if trig_k is not None else 0,
                        "trace": _pack_trace(states, actions),
                    }
                )

        # E2 Separately Labeled Privileged Prerecorded Schedule Diagnostic (B & D only, crossing boundaries)
        if item["condition"] in ("pre_slip_hold_entry", "contact_brake_regrip_entry"):
            priv_h = 80 if item["condition"] == "pre_slip_hold_entry" else 80
            sub_arr = sub_hist_cache[tid]
            for arm_name in ("ArmB_SubmodeCond", "ArmD_SubmodeObsOnly"):
                pol = D16ClosedLoopPolicy(models[arm_name], arm_name, book, device)
                pol.prefill(obs_hist, prev_hist, sub_hist)
                prev_holder = [np.asarray(prev0, np.float32)]

                def _priv_fn(k: int, obs_k: np.ndarray, _st: dict[str, Any], _p=pol, _ph=prev_holder, _t0=tr, _sa=sub_arr):
                    sid = int(_sa[min(_t0 + k, len(_sa) - 1)])
                    _, _, act = _p.step(obs_k, _ph[0], sid)
                    _ph[0] = act
                    return act

                states, actions = _rollout_episode(
                    env, snap_dyn, cap, _priv_fn, priv_h, obs0=z["observations"][tr]
                )
                by_h = {str(h): _evaluate_horizon(item, h, states, actions, z) for h in (20, 40, 80)}
                priv_sched_rows.append(
                    {
                        "arm": arm_name,
                        "seed": int(seed),
                        "condition": item["condition"],
                        "traj_id": tid,
                        "donor_id": item["donor_id"],
                        "privileged_schedule": True,
                        "autonomous": False,
                        "by_horizon": by_h,
                    }
                )

    (OUT_SHARDS / f"rollouts_seed_{seed}.json").write_text(
        json.dumps(
            {
                "wall_sec": time.time() - t0,
                "seed": int(seed),
                "rollouts": rows,
                "e2_guard": guard_rows,
                "e2_privileged_schedule": priv_sched_rows,
            }
        ),
        encoding="utf-8",
    )
    print(f"[seed={seed}] done in {time.time() - t0:.1f}s ({len(rows)} E1, {len(guard_rows)} E2)")


def _agg_horizon(rows: list[dict[str, Any]], h_str: str) -> dict[str, Any]:
    sub = [r["by_horizon"][h_str] for r in rows if h_str in r["by_horizon"]]
    if not sub:
        return {"n": 0}
    fl = [x["first_contact_loss"] for x in sub if x["first_contact_loss"] is not None]
    fd = [x["first_divergence"] for x in sub if x["first_divergence"] is not None]
    fi = [x["first_irreversible"] for x in sub if x["first_irreversible"] is not None]
    return {
        "n": len(sub),
        "strict_within_submode_frac": float(np.mean([x["strict_within_submode"] for x in sub])),
        "useful_local_control_rate": float(np.mean([x["useful_local_control"] for x in sub])),
        "strict_bilateral_survival": float(np.mean([x["strict_bilateral_survival"] for x in sub])),
        "terminal_bilateral": float(np.mean([x["terminal_bilateral"] for x in sub])),
        "irreversible_failure_rate": float(np.mean([x["irreversible_failure"] for x in sub])),
        "phys_wrong_direction_rate": float(np.mean([x["phys_wrong_direction"] for x in sub])),
        "contact_flicker_per_100": float(np.mean([x["contact_flicker_per_100"] for x in sub])),
        "dz_reduction_mean_mm": float(np.mean([x["dz_reduction_mm"] for x in sub])),
        "alpha_up_delta_mean_deg": float(np.mean([x["alpha_up_delta_deg"] for x in sub])),
        "dtheta_growth_mean_deg": float(np.mean([x["dtheta_growth_deg"] for x in sub])),
        "fn_mean": float(np.mean([x["fn_mean"] for x in sub])),
        "first_contact_loss_median": float(np.median(fl)) if fl else None,
        "n_contact_loss": len(fl),
        "first_divergence_median": float(np.median(fd)) if fd else None,
        "first_irreversible_median": float(np.median(fi)) if fi else None,
    }


def _analyze_brake_regrip(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """E3 — Brake-regrip deep diagnostic on contact_brake_regrip_entry."""
    brk_rows = [r for r in all_rows if r["condition"] == "contact_brake_regrip_entry"]
    arms_order = ("RawOracle", "M111Oracle", *ARM_SPECS.keys())
    summary: dict[str, Any] = {}
    per_seed: dict[str, Any] = {}
    per_donor: dict[str, Any] = {}

    def _summarize(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub_rows:
            return {"n": 0}
        g_k = {k: [] for k in (0, 1, 5, 10, 20)}
        t_pos = []
        t_brake = []
        g_mag = []
        g_mean_34 = []
        persist_neg029 = []
        fn_k = {k: [] for k in (0, 5, 10, 20, 34)}
        va_k = {k: [] for k in (0, 5, 10, 20, 34)}
        dz_k = {k: [] for k in (0, 10, 20, 34)}
        over_tgt = []
        over_zero = []
        useful_34 = []
        bil_34 = []
        useful_40 = []
        for r in sub_rows:
            tr = r["trace"]
            grip = tr["grip"]
            fn = tr["fn"]
            va = tr["va"]
            dz = tr["dz"]
            dz0 = dz[0]
            for k in g_k:
                if k < len(grip):
                    g_k[k].append(grip[k])
            pos_hits = [k for k, g in enumerate(grip[:34]) if g > 0.0]
            brk_hits = [k for k, g in enumerate(grip[:34]) if g >= 0.30]
            if pos_hits:
                t_pos.append(pos_hits[0])
            if brk_hits:
                t_brake.append(brk_hits[0])
            g_mag.append(float(np.max(grip[:20]) - grip[0]) if len(grip) >= 20 else 0.0)
            g_mean_34.append(float(np.mean(grip[:34])))
            # D15 persistent -0.29 signature: mean(grip[:34]) < -0.10 and max(grip[:34]) < 0.05
            persist_neg029.append(bool(np.mean(grip[:34]) < -0.10 and np.max(grip[:34]) < 0.05))
            for k in fn_k:
                if k < len(fn):
                    fn_k[k].append(fn[k])
                    va_k[k].append(va[k])
            for k in dz_k:
                if k < len(dz):
                    dz_k[k].append(dz[k])
            over_tgt.append(float(max(0.0, dz0 - min(dz[:35]))))
            over_zero.append(float(max(0.0, -min(dz[:35]))))
            if "34" in r["by_horizon"]:
                useful_34.append(r["by_horizon"]["34"]["useful_local_control"])
                bil_34.append(r["by_horizon"]["34"]["strict_bilateral_survival"])
            if "40" in r["by_horizon"]:
                useful_40.append(r["by_horizon"]["40"]["useful_local_control"])

        return {
            "n": len(sub_rows),
            "grip_at_k": {str(k): float(np.mean(v)) for k, v in g_k.items() if v},
            "grip_mean_34": float(np.mean(g_mean_34)),
            "grip_response_magnitude_0_20": float(np.mean(g_mag)),
            "first_pos_grip_frac_within_34": float(len(t_pos) / len(sub_rows)),
            "first_pos_grip_median_k": float(np.median(t_pos)) if t_pos else None,
            "first_strong_brake_frac_within_34": float(len(t_brake) / len(sub_rows)),
            "first_strong_brake_median_k": float(np.median(t_brake)) if t_brake else None,
            "persistent_neg_grip_signature_frac": float(np.mean(persist_neg029)),
            "fn_tot_at_k": {str(k): float(np.mean(v)) for k, v in fn_k.items() if v},
            "v_along_mm_s_at_k": {str(k): float(np.mean(v)) for k, v in va_k.items() if v},
            "dz_mm_at_k": {str(k): float(np.mean(v)) for k, v in dz_k.items() if v},
            "overshoot_past_entry_target_mean_mm": float(np.mean(over_tgt)),
            "overshoot_past_zero_mean_mm": float(np.mean(over_zero)),
            "overshoot_past_zero_frac": float(np.mean([x > 0.5 for x in over_zero])),
            "bilateral_survival_H34": float(np.mean(bil_34)) if bil_34 else None,
            "useful_local_control_H34": float(np.mean(useful_34)) if useful_34 else None,
            "useful_local_control_H40_extended": float(np.mean(useful_40)) if useful_40 else None,
        }

    for arm in arms_order:
        ar = [r for r in brk_rows if r["arm"] == arm]
        summary[arm] = _summarize(ar)
        if arm in ARM_SPECS:
            per_seed[arm] = {str(sd): _summarize([r for r in ar if r["seed"] == sd]) for sd in SEEDS}
            per_donor[arm] = {d: _summarize([r for r in ar if r["donor_id"] == d]) for d in sorted({r["donor_id"] for r in ar})}

    return {
        "provenance": {
            "condition": "contact_brake_regrip_entry",
            "expert_duration_steps": 34,
            "entry_dz_mm_range": [7.979, 8.004],
            "note": "Oracle freezes dz near ~8.0mm and builds fn_tot to ~14N; decreasing |dz| below 8.0mm is overshoot, NOT braking success.",
        },
        "by_arm": summary,
        "by_arm_seed": per_seed,
        "by_arm_donor": per_donor,
    }


def _analyze_slip_dualloop(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """E4 — Slip-DualLoop deep diagnostic on slip_dualloop_entry."""
    slip_rows = [r for r in all_rows if r["condition"] == "slip_dualloop_entry"]
    arms_order = ("RawOracle", "M111Oracle", *ARM_SPECS.keys())
    summary: dict[str, Any] = {}
    per_seed: dict[str, Any] = {}
    per_donor: dict[str, Any] = {}

    def _summarize(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub_rows:
            return {"n": 0}
        va_means, va_inward, va_err_rms = [], [], []
        hold_like_frac = []
        fn_means, fn_vars, fn_peaks, fn_osc_step, fn_osc_p95 = [], [], [], [], []
        dz_prog_80, dz_prog_160, reached_tol = [], [], []
        flickers, first_loss = [], []
        useful_40, useful_80, useful_160 = [], [], []

        for r in sub_rows:
            tr = r["trace"]
            rem = min(r["submode_remaining"], len(tr["grip"]))
            # Analyze within true slip segment up to min(160, rem)
            w = min(160, rem)
            fn = np.array(tr["fn"][: w + 1], float)
            va = np.array(tr["va"][: w + 1], float)
            dz = np.array(tr["dz"][: w + 1], float)
            grip = np.array(tr["grip"][:w], float)
            bil = np.array(tr["bil"][: w + 1], bool)
            va_means.append(float(np.mean(va)))
            va_inward.append(float(np.mean(va < -0.3)))
            va_err_rms.append(float(np.sqrt(np.mean((va + 1.0) ** 2))))
            hold_like = np.logical_or(grip > 0.20, np.logical_and(np.abs(va[:w]) < 0.4, fn[:w] > 12.0))
            hold_like_frac.append(float(np.mean(hold_like)))
            fn_means.append(float(np.mean(fn)))
            fn_vars.append(float(np.var(fn)))
            fn_peaks.append(float(np.max(fn)))
            fn_osc_step.append(float(np.mean(np.abs(np.diff(fn)))) if len(fn) > 1 else 0.0)
            fn_osc_p95.append(float(np.percentile(fn, 95) - np.percentile(fn, 5)))
            reached_tol.append(bool(np.any(np.abs(dz) <= r["slip_axis_tol_mm"])))
            if "80" in r["by_horizon"]:
                dz_prog_80.append(r["by_horizon"]["80"]["dz_reduction_mm"])
                useful_80.append(r["by_horizon"]["80"]["useful_local_control"])
            if "40" in r["by_horizon"]:
                useful_40.append(r["by_horizon"]["40"]["useful_local_control"])
            if "160" in r["by_horizon"]:
                dz_prog_160.append(r["by_horizon"]["160"]["dz_reduction_mm"])
                useful_160.append(r["by_horizon"]["160"]["useful_local_control"])
            flk = int(np.sum(bil[1:] != bil[:-1]))
            flickers.append(float(flk / max(w, 1) * 100.0))
            if np.any(~bil):
                first_loss.append(int(np.where(~bil)[0][0]))

        return {
            "n": len(sub_rows),
            "v_along_mean_mm_s": float(np.mean(va_means)),
            "v_along_target_mm_s": -1.0,
            "v_along_rms_err_mm_s": float(np.mean(va_err_rms)),
            "inward_slip_step_frac": float(np.mean(va_inward)),
            "hold_like_behavior_frac": float(np.mean(hold_like_frac)),
            "fn_mean": float(np.mean(fn_means)),
            "fn_var": float(np.mean(fn_vars)),
            "fn_peak_mean": float(np.mean(fn_peaks)),
            "fn_peak_max": float(np.max(fn_peaks)),
            "fn_oscillation_step_amp_N": float(np.mean(fn_osc_step)),
            "fn_oscillation_p95_p05_N": float(np.mean(fn_osc_p95)),
            "dz_reduction_H80_mm": float(np.mean(dz_prog_80)) if dz_prog_80 else None,
            "dz_reduction_H160_mm": float(np.mean(dz_prog_160)) if dz_prog_160 else None,
            "reached_axis_tol_frac": float(np.mean(reached_tol)),
            "contact_flicker_per_100": float(np.mean(flickers)),
            "contact_loss_frac": float(len(first_loss) / len(sub_rows)),
            "first_contact_loss_median": float(np.median(first_loss)) if first_loss else None,
            "useful_local_control_H40": float(np.mean(useful_40)) if useful_40 else None,
            "useful_local_control_H80": float(np.mean(useful_80)) if useful_80 else None,
            "useful_local_control_H160": float(np.mean(useful_160)) if useful_160 else None,
        }

    for arm in arms_order:
        ar = [r for r in slip_rows if r["arm"] == arm]
        summary[arm] = _summarize(ar)
        if arm in ARM_SPECS:
            per_seed[arm] = {str(sd): _summarize([r for r in ar if r["seed"] == sd]) for sd in SEEDS}
            per_donor[arm] = {d: _summarize([r for r in ar if r["donor_id"] == d]) for d in sorted({r["donor_id"] for r in ar})}

    return {"by_arm": summary, "by_arm_seed": per_seed, "by_arm_donor": per_donor}


def _analyze_return_down(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """E5 — return_DOWN diagnostics across entry, late, and near_exit restarts."""
    conds = ("return_DOWN_entry", "return_DOWN_late", "return_DOWN_near_exit")
    arms_order = ("RawOracle", "M111Oracle", *ARM_SPECS.keys())
    raw_by_rid = {
        r["restart_id"]: r
        for r in all_rows
        if r["arm"] == "RawOracle" and r["condition"] in conds
    }

    def _summarize(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub_rows:
            return {"n": 0}
        al_at = {k: [] for k in (0, 10, 20, 40, 80, 160)}
        ang_red_end = []
        w_cos_0_10 = []
        rev_k = []
        rebound_deg = []
        fail_term_rot = []
        bil_end = []
        useful_end = []
        classes = {
            "correct_motion_and_settle": 0,
            "correct_initial_then_drift_or_reversal": 0,
            "incorrect_motion_from_first_step": 0,
            "failure_to_terminate_rotation": 0,
        }

        for r in sub_rows:
            tr = r["trace"]
            al = np.array(tr["al"], float)
            bil = np.array(tr["bil"], bool)
            w_arr = np.column_stack([tr["wx"], tr["wy"], tr["wz"]])
            raw_r = raw_by_rid[r["restart_id"]]
            raw_w = np.column_stack([raw_r["trace"]["wx"], raw_r["trace"]["wy"], raw_r["trace"]["wz"]])
            raw_al = np.array(raw_r["trace"]["al"], float)
            h_max = min(len(al) - 1, len(raw_al) - 1)
            for k in al_at:
                if k < len(al):
                    al_at[k].append(float(al[k]))
            ang_red_end.append(float(al[h_max] - al[0]))

            # Cosine similarity of angular velocity over active initial rotation steps
            m0 = min(10, len(w_arr), len(raw_w))
            dots = []
            for k in range(m0):
                n1 = float(np.linalg.norm(w_arr[k]))
                n2 = float(np.linalg.norm(raw_w[k]))
                if n2 > 0.01:
                    dots.append(float(np.dot(w_arr[k], raw_w[k]) / max(n1 * n2, 1e-8)))
            if dots:
                w_cos_0_10.append(float(np.mean(dots)))

            # First reversal: running max of alpha_up minus current >= 2.0 deg
            peak = al[0]
            first_rev = None
            max_reb = 0.0
            for k in range(1, h_max + 1):
                if al[k] > peak:
                    peak = al[k]
                drop = float(peak - al[k])
                if drop > max_reb:
                    max_reb = drop
                if first_rev is None and drop >= 2.0:
                    first_rev = k
            if first_rev is not None:
                rev_k.append(first_rev)
            rebound_deg.append(max_reb)

            # Failure to terminate rotation: reaches alpha_up >= 172 deg, yet keeps spinning ||w|| > 0.03 or rebounds >= 3 deg
            reached_down_idx = [k for k in range(h_max + 1) if al[k] >= 172.0]
            ftr = False
            if reached_down_idx:
                kd = reached_down_idx[0]
                if kd < len(w_arr):
                    post_w = np.linalg.norm(w_arr[kd:h_max], axis=1)
                    if (len(post_w) > 3 and float(np.mean(post_w[2:])) > 0.04) or (peak - float(al[h_max]) >= 3.0):
                        ftr = True
            fail_term_rot.append(ftr)

            # Classify behavioral failure mode (mutually exclusive)
            init_ok = (al[min(20, h_max)] - al[0]) >= 3.0 or (raw_al[min(20, h_max)] - raw_al[0] < 3.0 and (not dots or float(np.mean(dots)) > 0.3))
            h_str = str(min(160, h_max))
            if h_str not in r["by_horizon"]:
                h_str = str(max(int(x) for x in r["by_horizon"]))
            uc = r["by_horizon"][h_str]["useful_local_control"]
            bil_end.append(r["by_horizon"][h_str]["strict_bilateral_survival"])
            useful_end.append(uc)

            if ftr and not uc:
                classes["failure_to_terminate_rotation"] += 1
            elif uc and (first_rev is None or max_reb < 3.0):
                classes["correct_motion_and_settle"] += 1
            elif not init_ok:
                classes["incorrect_motion_from_first_step"] += 1
            else:
                classes["correct_initial_then_drift_or_reversal"] += 1

        n = len(sub_rows)
        return {
            "n": n,
            "alpha_up_trajectory_mean_deg": {str(k): float(np.mean(v)) for k, v in al_at.items() if v},
            "angular_progress_toward_180_mean_deg": float(np.mean(ang_red_end)),
            "init_w_direction_cosine": float(np.mean(w_cos_0_10)) if w_cos_0_10 else None,
            "reversal_frac": float(len(rev_k) / n),
            "first_reversal_median_k": float(np.median(rev_k)) if rev_k else None,
            "rebound_from_peak_mean_deg": float(np.mean(rebound_deg)),
            "failure_to_terminate_rotation_frac": float(np.mean(fail_term_rot)),
            "strict_bilateral_survival": float(np.mean(bil_end)),
            "useful_local_control_rate": float(np.mean(useful_end)),
            "behavior_classification_counts": classes,
            "behavior_classification_fracs": {k: float(v / n) for k, v in classes.items()},
        }

    out: dict[str, Any] = {"by_condition": {}, "overall_return_DOWN": {}, "by_arm_seed": {}, "by_arm_donor": {}}
    for cond in conds:
        out["by_condition"][cond] = {}
        for arm in arms_order:
            out["by_condition"][cond][arm] = _summarize([r for r in all_rows if r["condition"] == cond and r["arm"] == arm])

    for arm in arms_order:
        ar = [r for r in all_rows if r["condition"] in conds and r["arm"] == arm]
        out["overall_return_DOWN"][arm] = _summarize(ar)
        if arm in ARM_SPECS:
            out["by_arm_seed"][arm] = {str(sd): _summarize([r for r in ar if r["seed"] == sd]) for sd in SEEDS}
            out["by_arm_donor"][arm] = {d: _summarize([r for r in ar if r["donor_id"] == d]) for d in sorted({r["donor_id"] for r in ar})}
    return out


def aggregate_part_e() -> None:
    ref_blob = read_json(OUT_SHARDS / "rollouts_ref.json")
    all_rows: list[dict[str, Any]] = list(ref_blob["rollouts"])
    all_guard: list[dict[str, Any]] = list(ref_blob["e2_guard"])
    all_priv: list[dict[str, Any]] = []
    wall_secs = {"ref": ref_blob["wall_sec"]}

    for sd in SEEDS:
        sb = read_json(OUT_SHARDS / f"rollouts_seed_{sd}.json")
        all_rows.extend(sb["rollouts"])
        all_guard.extend(sb["e2_guard"])
        all_priv.extend(sb.get("e2_privileged_schedule", []))
        wall_secs[f"seed_{sd}"] = sb["wall_sec"]

    # Normalize hold-submode stillness check (vr <= 0.05 m/s) consistently from trace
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

    balanced_rows = [r for r in all_rows if not r["data_limited"]]
    nudge_rows = [r for r in all_rows if r["data_limited"]]
    arms_order = ("RawOracle", "M111Oracle", *ARM_SPECS.keys())
    conds_bal = sorted({r["condition"] for r in balanced_rows})

    by_arm_cond: dict[str, Any] = {}
    by_arm_seed: dict[str, Any] = {}
    by_arm_donor: dict[str, Any] = {}
    macro_critical: dict[str, Any] = {}
    strict_vs_stress: dict[str, Any] = {}

    for arm in arms_order:
        ar = [r for r in balanced_rows if r["arm"] == arm]
        by_arm_cond[arm] = {}
        for cond in conds_bal:
            cr = [r for r in ar if r["condition"] == cond]
            rem0 = cr[0]["submode_remaining"] if cr else 160
            hs = sorted({int(h) for r in cr for h in r["by_horizon"].keys()})
            by_arm_cond[arm][cond] = {str(h): _agg_horizon(cr, str(h)) for h in hs}

        # Macro-averaged critical submodes (each critical condition weighted equally!)
        macro_critical[arm] = {}
        for h_str in ("10", "20", "40", "80", "160"):
            per_c = [
                by_arm_cond[arm][c][h_str]
                for c in CRITICAL_CONDITIONS
                if h_str in by_arm_cond[arm][c] and by_arm_cond[arm][c][h_str]["n"] > 0
            ]
            if per_c:
                macro_critical[arm][h_str] = {
                    "n_critical_conditions": len(per_c),
                    "macro_useful_local_control": float(np.mean([x["useful_local_control_rate"] for x in per_c])),
                    "macro_strict_bilateral_survival": float(np.mean([x["strict_bilateral_survival"] for x in per_c])),
                    "macro_irreversible_failure": float(np.mean([x["irreversible_failure_rate"] for x in per_c])),
                    "macro_phys_wrong_direction": float(np.mean([x["phys_wrong_direction_rate"] for x in per_c])),
                }

        # Strict within-submode (exact submode boundary or max <= rem) vs extended stress
        strict_items = []
        for c in conds_bal:
            sub_hs = [int(h) for h in by_arm_cond[arm][c] if by_arm_cond[arm][c][h]["strict_within_submode_frac"] >= 0.99]
            if sub_hs:
                best_h = str(max(sub_hs))
                strict_items.append((c, best_h, by_arm_cond[arm][c][best_h]))
        strict_vs_stress[arm] = {
            "strict_within_submode_by_cond": {c: {"H": int(h), **m} for c, h, m in strict_items},
            "strict_within_macro_useful": float(np.mean([m["useful_local_control_rate"] for _, _, m in strict_items])) if strict_items else None,
            "strict_within_critical_macro_useful": float(
                np.mean([m["useful_local_control_rate"] for c, _, m in strict_items if c in CRITICAL_CONDITIONS])
            ) if strict_items else None,
            "extended_H160_macro_useful": float(
                np.mean([by_arm_cond[arm][c]["160"]["useful_local_control_rate"] for c in conds_bal if "160" in by_arm_cond[arm][c]])
            ),
            "extended_H160_critical_macro_useful": macro_critical[arm].get("160", {}).get("macro_useful_local_control"),
        }

        if arm in ARM_SPECS:
            by_arm_seed[arm] = {}
            for sd in SEEDS:
                sr = [r for r in ar if r["seed"] == sd]
                by_arm_seed[arm][str(sd)] = {}
                for h_str in ("10", "20", "40", "80", "160"):
                    vals = [_agg_horizon([r for r in sr if r["condition"] == c], h_str) for c in CRITICAL_CONDITIONS]
                    vals = [v for v in vals if v["n"] > 0]
                    by_arm_seed[arm][str(sd)][h_str] = {
                        "macro_critical_useful": float(np.mean([v["useful_local_control_rate"] for v in vals])),
                        "macro_critical_bilateral": float(np.mean([v["strict_bilateral_survival"] for v in vals])),
                    }
            by_arm_donor[arm] = {}
            for d in sorted({r["donor_id"] for r in ar}):
                dr = [r for r in ar if r["donor_id"] == d]
                by_arm_donor[arm][d] = {}
                for h_str in ("10", "20", "40", "80", "160"):
                    vals = [_agg_horizon([r for r in dr if r["condition"] == c], h_str) for c in CRITICAL_CONDITIONS]
                    vals = [v for v in vals if v["n"] > 0]
                    by_arm_donor[arm][d][h_str] = {
                        "macro_critical_useful": float(np.mean([v["useful_local_control_rate"] for v in vals])),
                        "macro_critical_bilateral": float(np.mean([v["strict_bilateral_survival"] for v in vals])),
                    }

    # Summarize E2 guard-triggered transition
    e2_summary: dict[str, Any] = {}
    for arm in arms_order:
        gr = [g for g in all_guard if g["arm"] == arm]
        if not gr:
            continue
        trig = [g for g in gr if g["guard_triggered"]]
        post_bil = []
        post_grip_k0, post_grip_k5, post_grip_k20, post_over = [], [], [], []
        for g in trig:
            tk = g["trigger_step_k"]
            tr = g["trace"]
            post_bil.append(all(tr["bil"][tk:]))
            if tk < len(tr["grip"]):
                post_grip_k0.append(tr["grip"][tk])
            if tk + 5 < len(tr["grip"]):
                post_grip_k5.append(tr["grip"][tk + 5])
            if tk + 20 < len(tr["grip"]):
                post_grip_k20.append(tr["grip"][tk + 20])
            dz_tk = tr["dz"][tk]
            post_over.append(max(0.0, dz_tk - min(tr["dz"][tk:])))
        e2_summary[arm] = {
            "n": len(gr),
            "guard_triggered_frac": float(len(trig) / len(gr)),
            "trigger_step_median_k": float(np.median([g["trigger_step_k"] for g in trig])) if trig else None,
            "post_trigger_bilateral_frac": float(np.mean(post_bil)) if post_bil else None,
            "post_trigger_grip_k0": float(np.mean(post_grip_k0)) if post_grip_k0 else None,
            "post_trigger_grip_k5": float(np.mean(post_grip_k5)) if post_grip_k5 else None,
            "post_trigger_grip_k20": float(np.mean(post_grip_k20)) if post_grip_k20 else None,
            "post_trigger_overshoot_mm": float(np.mean(post_over)) if post_over else None,
        }

    # Summarize E2 privileged schedule diagnostic
    priv_summary: dict[str, Any] = {}
    for cond in ("pre_slip_hold_entry", "contact_brake_regrip_entry"):
        priv_summary[cond] = {}
        for arm in ("ArmB_SubmodeCond", "ArmD_SubmodeObsOnly"):
            pr = [p for p in all_priv if p["condition"] == cond and p["arm"] == arm]
            priv_summary[cond][arm] = {h: _agg_horizon(pr, h) for h in ("20", "40", "80")}

    nudge_summary = {
        arm: {h: _agg_horizon([r for r in nudge_rows if r["arm"] == arm], h) for h in ("10", "20", "33", "40")}
        for arm in arms_order
    }

    local_metrics = {
        "provenance": {
            "precision_dtype": "fp32",
            "checkpoint_budget": "upd_1600_primary",
            "handoff_masked": True,
            "oracle_fsm_advanced": False,
            "seeds": list(SEEDS),
            "n_balanced_restarts_per_arm_seed": 88,
            "n_val_episodes": 8,
            "n_val_donors": 5,
            "wall_sec_workers": wall_secs,
        },
        "e2_guard_audit": {
            "slip_dualloop_to_contact_brake_regrip": {
                "production_guard": "evaluate_slip_goal in axial_sliding.py:823-839 & residuals.py:133-137",
                "rule": "abs(dz_mm) <= clip(sqrt(max(12^2 - dx0^2 - dy0^2, 0)), 3.0, 8.0) (=8.0mm on all 8 val eps)",
                "physically_measurable_from_obs": True,
                "autonomous_guard_valid": True,
            },
            "non_autonomous_transitions": {
                "pre_slip_hold -> slip_dualloop": "Fixed 10-step (0.20s) timer; no physical guard exists -> evaluated entry & exit separately.",
                "contact_brake_regrip -> exit_hold": "Fixed 34-step (0.70s) timer -> evaluated entry & exit separately.",
                "exit_hold -> return_DOWN": "Fixed 24-step (or 12-step post-nudge) timer -> evaluated entry & exit separately.",
                "return_DOWN -> exit_settle": "Requires up_axis_w / up_sign planner completion & alpha_up >= 172 deg -> evaluated entry/late/exit separately.",
            },
        },
        "macro_critical_submodes": macro_critical,
        "strict_within_vs_extended_stress": strict_vs_stress,
        "by_arm_condition": by_arm_cond,
        "by_arm_seed": by_arm_seed,
        "by_arm_donor": by_arm_donor,
        "e2_guard_triggered_slip_to_brake": e2_summary,
        "e2_privileged_future_schedule_diagnostic_non_autonomous": priv_summary,
        "data_limited_slip_nudge_1donor_1ep": nudge_summary,
    }

    write_json(OUT / "LOCAL_CLOSED_LOOP_METRICS.json", local_metrics)
    write_json(OUT / "BRAKE_REGRIP_ANALYSIS.json", _analyze_brake_regrip(balanced_rows))
    write_json(OUT / "SLIP_DUALLOOP_ANALYSIS.json", _analyze_slip_dualloop(balanced_rows))
    write_json(OUT / "RETURN_DOWN_ANALYSIS.json", _analyze_return_down(balanced_rows))
    print(f"[agg] wrote Part E deliverables ({len(balanced_rows)} balanced rollouts)")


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
