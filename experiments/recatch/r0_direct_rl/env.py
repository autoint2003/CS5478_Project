"""Part A/E/G — Direct continuous recatch env (no Catch FSM / CatchParams)."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from experiments.precision.c0_standalone_recatch.metrics import hold_survival
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.precision.c2_stabilize_sac.analytic import AnalyticMemory, AnalyticParams, analytic_action, choose_axial
from experiments.recatch.r0_direct_rl.obs import OBS_DIM, build_obs
from experiments.recatch.r0_direct_rl.paths import (
    CONTROL_HZ,
    DT_POL,
    LIFT_TARGET_Z,
    LOST_FLICKER_STEPS,
    MAX_EPISODE_STEPS,
    N_SUB,
    STABLE_HOLD_S,
    STABLE_VREL,
    STABLE_WREL,
)
from experiments.recatch.r0_direct_rl.reward import (
    EVT_LIFT,
    EVT_SURVIVAL,
    potential,
    step_reward,
)
from training.recovery_execution import restore_ballistic

ACT_DIM = 7


class DirectRecatchEnv:
    """Policy owns full recovery until stable; then nominal analytic lift+hold."""

    def __init__(
        self,
        sim,
        *,
        n_sub: int = N_SUB,
        max_steps: int | None = None,
        run_survival: bool = False,
        short_hold_proxy: bool = True,
    ):
        self.sim = sim
        self.n_sub = int(n_sub)
        self.dt_pol = 0.002 * self.n_sub
        self.max_steps = int(max_steps or max(1, int(4.0 / self.dt_pol)))
        self.run_survival = bool(run_survival)
        self.short_hold_proxy = bool(short_hold_proxy)
        self.obs_dim = OBS_DIM
        self.act_dim = ACT_DIM
        self._reset_episode_state()

    def _reset_episode_state(self):
        self.prev_a = np.zeros(7, np.float32)
        self.t0 = 0.0
        self.t_ep = 0.0
        self.steps = 0
        self.start_bilateral = False
        self.had_detach = False
        self.contact_free_run = 0.0
        self.first_contact = False
        self.effective_bil = False
        self.airborne_recatch = False
        self.stable = False
        self.bil_run_s = 0.0
        self.lost_run_s = 0.0
        self.t_first_contact = None
        self.t_effective_bil = None
        self.t_stable = None
        self.v_rel_at_contact = None
        self.retention_no_detach = False
        self.lift_success = False
        self.survival_12s = False
        self.drop_stage = None
        self.prev_phi = 0.0
        self.open_while_bil_streak = 0
        self.action_trace: list[np.ndarray] = []
        self.opening_trace: list[float] = []

    def _ctrl_state(self) -> dict:
        return {
            "bil_run_s": self.bil_run_s,
            "lost_run_s": self.lost_run_s,
            "t_ep": self.t_ep,
            "had_detach": float(self.had_detach),
            "had_effective_bil": float(self.effective_bil),
            "stable": float(self.stable),
        }

    def observe(self) -> np.ndarray:
        return build_obs(self.sim, self.prev_a, ctrl_state=self._ctrl_state())

    def restore_entry(self, entry: dict):
        restore_ballistic(self.sim, entry["snap"])
        restore_drop(self.sim, None)
        arm(self.sim)

    def reset(self, entry: dict, *, seed: int | None = None):
        del seed
        self._reset_episode_state()
        self.entry = entry
        self.restore_entry(entry)
        self.t0 = float(self.sim.data.time)
        pb = pad_bilateral(self.sim)
        self.start_bilateral = bool(pb["bilateral"])
        # Impact-start with bilateral: retention path until detach
        if self.start_bilateral and not entry.get("force_detached", False):
            self.had_detach = False
        else:
            # Genuine-detach curriculum starts already contact-free
            if not pb["any_pad"]:
                self.had_detach = True
        self.prev_phi = potential(self.sim)
        obs = self.observe()
        info = {
            "level": entry.get("level"),
            "ic_id": entry.get("ic_id"),
            "synthetic": bool(entry.get("synthetic", False)),
            "start_bilateral": self.start_bilateral,
        }
        return obs, info

    def _update_events(self, a: np.ndarray) -> dict[str, bool]:
        events = {
            "airborne_recatch": False,
            "stable_recatch": False,
            "lift_success": False,
            "survival_12s": False,
            "drop": False,
        }
        pb = pad_bilateral(self.sim)
        k = sample_kin(sim := self.sim)
        del sim
        v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
        w_rel = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))

        if not pb["any_pad"]:
            self.contact_free_run += self.dt_pol
            if self.contact_free_run + 1e-12 >= self.dt_pol:
                if self.start_bilateral or pb:
                    self.had_detach = True
            self.bil_run_s = 0.0
            self.lost_run_s += self.dt_pol
        else:
            self.contact_free_run = 0.0
            if not self.first_contact:
                self.first_contact = True
                self.t_first_contact = self.t_ep
                self.v_rel_at_contact = v_rel
            self.lost_run_s = 0.0

        if pb["bilateral"]:
            if not self.effective_bil:
                # Effective bilateral only counts as airborne recatch AFTER detach
                self.effective_bil = True
                self.t_effective_bil = self.t_ep
                if self.had_detach and not self.airborne_recatch:
                    self.airborne_recatch = True
                    events["airborne_recatch"] = True
                elif self.start_bilateral and not self.had_detach:
                    self.retention_no_detach = True
            self.bil_run_s += self.dt_pol
            if (
                self.airborne_recatch
                and v_rel <= STABLE_VREL
                and w_rel <= STABLE_WREL
                and self.bil_run_s + 1e-9 >= STABLE_HOLD_S
                and not self.stable
            ):
                self.stable = True
                self.t_stable = self.t_ep
                events["stable_recatch"] = True
            # anti-hacking: open while bilateral
            if float(a[6]) < -0.2:
                self.open_while_bil_streak += 1
            else:
                self.open_while_bil_streak = 0
        else:
            self.bil_run_s = 0.0
            # release after effective bil without stable
            if self.effective_bil and self.had_detach and not self.stable and self.lost_run_s >= self.dt_pol:
                pass  # handled via punish flag in step

        return events

    def _nominal_continuation(self) -> dict[str, Any]:
        """Physical analytic lift + hold from live state (not a heuristic label).

        Nominal continuation always runs at 50 Hz (n_sub=10) to match frozen C2 analytic A.
        """
        out = {"lift_success": False, "survival_12s": False, "drop_stage": None, "cont_steps": 0, "cont_wall_s": 0.0}
        import time
        t0 = time.perf_counter()
        n_sub_nom = 10
        dt_nom = 0.02
        mem = AnalyticMemory(s_axial=choose_axial(self.sim))
        mem.lift_mode = True
        mem.stable = True
        if pad_bilateral(self.sim)["bilateral"]:
            mem.t_since_bil = STABLE_HOLD_S
            mem.bil_run_s = STABLE_HOLD_S
        params = AnalyticParams()
        max_lift = int(6.0 / dt_nom)
        lost = 0
        for _ in range(max_lift):
            if latched(self.sim):
                out["drop_stage"] = "lift"
                break
            pb = pad_bilateral(self.sim)
            lost = 0 if pb["bilateral"] else lost + 1
            a = analytic_action(self.sim, mem, params)
            step_legal_nsub(self.sim, a, n_sub_nom)
            out["cont_steps"] += 1
            if float(sample_kin(self.sim)["obj_z"]) >= LIFT_TARGET_Z - 0.02 and pad_bilateral(self.sim)["bilateral"]:
                out["lift_success"] = True
                break
            if lost >= 8 and not pad_bilateral(self.sim)["any_pad"]:
                out["drop_stage"] = "lift"
                break
        if out["lift_success"] and pad_bilateral(self.sim)["bilateral"] and not latched(self.sim):
            if self.run_survival:
                hs = hold_survival(self.sim)
                out["survival_12s"] = bool(hs["survived_12s"])
                if not out["survival_12s"] and hs.get("reason") == "DROP":
                    out["drop_stage"] = "hold"
            elif self.short_hold_proxy:
                ok = True
                for _ in range(25):  # 0.5 s @ 50 Hz
                    step_legal_nsub(self.sim, hold_action(1.0), n_sub_nom)
                    out["cont_steps"] += 1
                    if latched(self.sim) or not pad_bilateral(self.sim)["bilateral"]:
                        ok = False
                        out["drop_stage"] = "hold"
                        break
                out["survival_12s"] = False
                out["hold_proxy_ok"] = ok
        out["cont_wall_s"] = time.perf_counter() - t0
        return out

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, np.float32).reshape(7), -1.0, 1.0)
        step_legal_nsub(self.sim, a, self.n_sub)
        self.steps += 1
        self.t_ep = float(self.sim.data.time) - self.t0
        self.action_trace.append(a.copy())
        self.opening_trace.append(float(sample_kin(self.sim)["opening"]))

        events = self._update_events(a)
        info: dict[str, Any] = {
            "punish_release": False,
            "punish_flicker_open": self.open_while_bil_streak >= int(0.1 / self.dt_pol),
        }
        # Release after airborne without stable
        if (
            self.airborne_recatch
            and not self.stable
            and self.lost_run_s >= LOST_FLICKER_STEPS * self.dt_pol
            and not pad_bilateral(self.sim)["any_pad"]
        ):
            info["punish_release"] = True

        terminated = False
        truncated = False
        if latched(self.sim):
            events["drop"] = True
            terminated = True
            self.drop_stage = "before_recatch" if not self.airborne_recatch else (
                "stabilize" if not self.stable else "lift"
            )
            info["term"] = "DROP"
        elif self.airborne_recatch and not self.stable and self.lost_run_s >= LOST_FLICKER_STEPS * self.dt_pol:
            if not pad_bilateral(self.sim)["any_pad"]:
                terminated = True
                self.drop_stage = "stabilize"
                info["term"] = "LOST_AFTER_RECATCH"
                info["punish_release"] = True

        r = step_reward(
            self.sim, prev_phi=self.prev_phi, prev_a=self.prev_a, a=a, events=events, info=info,
        )
        self.prev_phi = info.get("phi", potential(self.sim))
        self.prev_a = a

        # Handoff on stable
        if self.stable and not terminated:
            cont = self._nominal_continuation()
            info["continuation"] = {
                "cont_steps": cont["cont_steps"],
                "cont_wall_s": cont["cont_wall_s"],
                "hold_proxy_ok": cont.get("hold_proxy_ok"),
            }
            if cont["lift_success"] and not self.lift_success:
                self.lift_success = True
                events["lift_success"] = True
                r += EVT_LIFT
            if cont.get("survival_12s") and not self.survival_12s:
                self.survival_12s = True
                events["survival_12s"] = True
                r += EVT_SURVIVAL
            if cont.get("drop_stage"):
                self.drop_stage = cont["drop_stage"]
            terminated = True
            info["term"] = "STABLE_HANDOFF"

        if self.steps >= self.max_steps and not terminated:
            truncated = True
            info["term"] = "TIMEOUT"

        obs = self.observe()
        info.update({
            "airborne_recatch": self.airborne_recatch,
            "stable_recatch": self.stable,
            "lift_success": self.lift_success,
            "survival_12s": self.survival_12s,
            "retention_no_detach": self.retention_no_detach,
            "had_detach": self.had_detach,
            "drop_stage": self.drop_stage,
            "t_first_contact": self.t_first_contact,
            "t_effective_bil": self.t_effective_bil,
            "t_stable": self.t_stable,
            "v_rel_at_contact": self.v_rel_at_contact,
            "control_hz": CONTROL_HZ if self.n_sub == N_SUB else 1.0 / self.dt_pol,
            "events": {k: v for k, v in events.items() if v},
        })
        return obs, float(r), bool(terminated), bool(truncated), info
