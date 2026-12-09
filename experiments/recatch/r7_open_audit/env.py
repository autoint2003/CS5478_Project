"""R7 interception env: finger legalization + selectable grip map + physical capture gate."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import jaw_state
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral, sample_kin
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from evaluation.success_criteria import contact_summary
from experiments.recatch.r0_direct_rl.obs import OBS_DIM, build_obs
from experiments.recatch.r6_intercept.analytic import run_analytic_from_live
from experiments.recatch.r6_intercept.contracts import capture_geometry_ok, strict_detach_ok
from experiments.recatch.r6_intercept.paths import CAPTURE_CONFIRM_S, CONTROL_HZ, N_SUB
from experiments.recatch.r6_intercept.reward import potential, step_reward
from experiments.recatch.r6_intercept.snap import restore_r6_snap
from experiments.recatch.r7_open_audit.finger_fix import project_fingers_legal
from experiments.recatch.r7_open_audit.step import step_legal_nsub_r7

ACT_DIM = 7
MAX_EPISODE_S = 3.0


def physical_closing_ok(sim, a: np.ndarray, *, prev_opening: float | None) -> bool:
    """Capture requires physical closure evidence, not only normalized grip action."""
    js = jaw_state(sim)
    opening = float(js["opening_m"])
    ctrl7 = float(sim.data.ctrl[7]) if sim.data.ctrl.size > 7 else 0.0
    act_f = float(sim.data.actuator_force[7]) if sim.data.actuator_force.size > 7 else 0.0
    # Closing command in both legacy and balanced maps: a_grip >= 0
    if float(a[6]) < 0.0:
        return False
    # Physical: closing force OR aperture shrinking OR already tight on object
    shrinking = prev_opening is not None and opening < float(prev_opening) - 5e-5
    closing_force = ctrl7 < -0.5 or act_f < -0.5
    tight = opening <= max(float(js["need_clear"]) * 1.05, 0.012)
    return bool(shrinking or closing_force or tight)


class InterceptEnvR7:
    """Strict detach → SAC (R7 map) → physical capture gate → frozen C2."""

    def __init__(
        self,
        sim,
        *,
        n_sub: int = N_SUB,
        max_steps: int | None = None,
        analytic_kind: str = "c2",
        train_mode: bool = True,
        run_survival: bool = False,
        grip_map: str = "symmetric18",
        tau_open: float = 18.0,
        legalize_fingers: bool = True,
    ):
        self.sim = sim
        self.n_sub = int(n_sub)
        self.dt_pol = 0.002 * self.n_sub
        self.max_steps = int(max_steps or max(1, int(MAX_EPISODE_S / self.dt_pol)))
        self.analytic_kind = str(analytic_kind)
        self.train_mode = bool(train_mode)
        self.run_survival = bool(run_survival)
        self.grip_map = str(grip_map)
        self.tau_open = float(tau_open)
        self.legalize_fingers = bool(legalize_fingers)
        self.obs_dim = OBS_DIM
        self.act_dim = ACT_DIM
        self._reset_episode_state()

    def _reset_episode_state(self):
        self.prev_a = np.zeros(7, np.float32)
        self.t0 = 0.0
        self.t_ep = 0.0
        self.steps = 0
        self.had_detach = True
        self.contact_free_run = 0.0
        self.first_contact = False
        self.bilateral_contact = False
        self.capture = False
        self.stable = False
        self.lift_success = False
        self.survival_12s = False
        self.recoverable = False
        self.bil_run_s = 0.0
        self.lost_run_s = 0.0
        self.t_first_contact = None
        self.t_bilateral = None
        self.t_capture = None
        self.v_rel_at_contact = None
        self.drop_stage = None
        self.prev_phi = 0.0
        self.action_trace: list[np.ndarray] = []
        self.opening_trace: list[float] = []
        self.failure_stage = None
        self._finger_proj_info = None
        self._prev_opening = None

    def _ctrl_state(self) -> dict:
        return {
            "bil_run_s": self.bil_run_s,
            "lost_run_s": self.lost_run_s,
            "t_ep": self.t_ep,
            "had_detach": 1.0,
            "had_effective_bil": float(self.bilateral_contact),
            "stable": float(self.stable),
        }

    def observe(self) -> np.ndarray:
        return build_obs(self.sim, self.prev_a, ctrl_state=self._ctrl_state())

    def restore_entry(self, entry: dict):
        snap = entry["snap"]
        restore_r6_snap(self.sim, snap)
        restore_drop(self.sim, None)
        arm(self.sim)
        if self.legalize_fingers:
            self._finger_proj_info = project_fingers_legal(self.sim, clear_close_latch=True)
        else:
            self._finger_proj_info = None

    def reset(self, entry: dict, *, seed: int | None = None):
        del seed
        self._reset_episode_state()
        self.entry = entry
        self.restore_entry(entry)
        self.t0 = float(self.sim.data.time)
        pb = pad_bilateral(self.sim)
        cs_housing = int(contact_summary(self.sim).get("housing", 0) or 0)
        k = sample_kin(self.sim)
        self._prev_opening = float(k["opening"])
        ok, reason = strict_detach_ok(
            bilateral=bool(pb["bilateral"]),
            any_pad=bool(pb["any_pad"]),
            housing=cs_housing,
            obj_z=float(k["obj_z"]),
            v_obj=k["v_obj"],
            force_detached=True,
        )
        if not ok:
            self.failure_stage = f"bad_reset:{reason}"
            self.had_detach = False
        else:
            self.had_detach = True
            self.contact_free_run = self.dt_pol
        self.prev_phi = potential(self.sim)
        info = {
            "ic_id": entry.get("ic_id"),
            "donor": entry.get("donor") or entry.get("ic_id"),
            "level": entry.get("level"),
            "synthetic": bool(entry.get("synthetic", False)),
            "detach_ok": ok,
            "detach_reason": reason,
            "source": entry.get("source"),
            "finger_proj": self._finger_proj_info,
            "grip_map": self.grip_map,
        }
        return self.observe(), info

    def _capture_gate(self, a: np.ndarray) -> bool:
        pb = pad_bilateral(self.sim)
        js = jaw_state(self.sim)
        if not self.had_detach:
            return False
        if not pb["bilateral"]:
            self.bil_run_s = 0.0
            return False
        self.bil_run_s += self.dt_pol
        if not physical_closing_ok(self.sim, a, prev_opening=self._prev_opening):
            return False
        if not capture_geometry_ok(
            lat=float(js["lateral_offset"]),
            ax=float(js["axial_from_pinch"]),
            bilateral=True,
        ):
            return False
        return self.bil_run_s + 1e-12 >= CAPTURE_CONFIRM_S

    def step(self, action: np.ndarray):
        if self.failure_stage and str(self.failure_stage).startswith("bad_reset"):
            info = self._info(events={"drop": True}, term="BAD_RESET")
            return self.observe(), -8.0, True, False, info

        a = np.clip(np.asarray(action, np.float32).reshape(7), -1.0, 1.0)
        step_legal_nsub_r7(
            self.sim, a, self.n_sub, grip_map=self.grip_map, tau_open=self.tau_open,
        )
        self.steps += 1
        self.t_ep = float(self.sim.data.time) - self.t0
        self.action_trace.append(a.copy())
        opening = float(sample_kin(self.sim)["opening"])
        self.opening_trace.append(opening)

        pb = pad_bilateral(self.sim)
        k = sample_kin(self.sim)
        v_rel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
        events = {
            "capture": False,
            "recoverable": False,
            "survival_12s": False,
            "drop": False,
        }
        info: dict[str, Any] = {
            "punish_empty_close": bool(float(a[6]) > 0.5 and not pb["any_pad"]),
        }

        if pb["any_pad"] and not self.first_contact:
            self.first_contact = True
            self.t_first_contact = self.t_ep
            self.v_rel_at_contact = v_rel
        if pb["bilateral"] and not self.bilateral_contact:
            self.bilateral_contact = True
            self.t_bilateral = self.t_ep
        if not pb["any_pad"]:
            self.lost_run_s += self.dt_pol
            self.bil_run_s = 0.0
        else:
            self.lost_run_s = 0.0

        terminated = False
        truncated = False
        if latched(self.sim):
            events["drop"] = True
            terminated = True
            self.drop_stage = "before_capture"
            self.failure_stage = "failed_interception"
            info["term"] = "DROP"
        elif self._capture_gate(a):
            self.capture = True
            self.t_capture = self.t_ep
            events["capture"] = True
            cont = run_analytic_from_live(
                self.sim,
                kind=self.analytic_kind,
                run_survival=self.run_survival and not self.train_mode,
                max_stab_s=2.0,
                n_sub=10,
            )
            self.stable = bool(cont.get("stable"))
            self.lift_success = bool(cont.get("lift_success"))
            self.survival_12s = bool(cont.get("survival_12s"))
            self.recoverable = bool(self.stable or self.lift_success)
            if self.recoverable:
                events["recoverable"] = True
            if self.survival_12s:
                events["survival_12s"] = True
            if cont.get("contact_loss") and not self.recoverable:
                self.failure_stage = "failed_stabilization"
            elif self.stable and not self.lift_success:
                self.failure_stage = "failed_lift_or_hold"
            info["term"] = "CAPTURE_HANDOFF"
            info["analytic"] = {
                "kind": cont.get("kind"),
                "stable": self.stable,
                "lift": self.lift_success,
                "survival": self.survival_12s,
                "contact_loss": cont.get("contact_loss"),
                "steps": cont.get("steps"),
            }
            terminated = True
        elif self.steps >= self.max_steps:
            truncated = True
            self.failure_stage = "failed_interception"
            info["term"] = "TIMEOUT"

        r = step_reward(
            self.sim, prev_phi=self.prev_phi, prev_a=self.prev_a, a=a, events=events, info=info,
        )
        self.prev_phi = info.get("phi", potential(self.sim))
        self.prev_a = a
        self._prev_opening = opening
        info.update(self._info(events=events, term=info.get("term")))
        return self.observe(), float(r), bool(terminated), bool(truncated), info

    def _info(self, *, events: dict, term=None) -> dict:
        return {
            "first_contact": self.first_contact,
            "bilateral_contact": self.bilateral_contact,
            "capture": self.capture,
            "stable_recatch": self.stable,
            "lift_success": self.lift_success,
            "survival_12s": self.survival_12s,
            "recoverable": self.recoverable,
            "had_detach": self.had_detach,
            "drop_stage": self.drop_stage,
            "failure_stage": self.failure_stage,
            "t_first_contact": self.t_first_contact,
            "t_bilateral": self.t_bilateral,
            "t_capture": self.t_capture,
            "v_rel_at_contact": self.v_rel_at_contact,
            "control_hz": CONTROL_HZ if self.n_sub == N_SUB else 1.0 / self.dt_pol,
            "airborne_recatch": self.capture,
            "events": {k: v for k, v in events.items() if v},
            "term": term,
            "grip_map": self.grip_map,
        }
