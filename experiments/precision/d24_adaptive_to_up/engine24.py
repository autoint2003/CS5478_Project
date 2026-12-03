"""D24 engine: the D23 live-composition engine plus Oracle-assisted mixing of the neural adaptive to_UP rotation command.

Only the three rotation channels a[3:6] of *adaptive to_UP* rows that the frozen D21 network already controls are
modified (after the D23 provider wrote the neural proposal).  Both proposals are made from the same live state:

    a_E = production action of this step (what the unmodified production primitive computed from its own live state)
    a_N = clip(D21 network(features of the lock-step shadow))   (shadow memory advances once, on the executed grip only)

    a = a_E + lambda * (a_N - a_E)  (body-frame normalised action coordinates, then production clip to [-1, 1])

No expert state is restarted, no controller memory is advanced twice and every other channel/submode stays production.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.precision.d23_production_aligned.engine23 import Arm, Engine, arm_with_seed  # noqa: F401

UP = np.array([0.0, 0.0, 1.0])
TOL_DEG = 7.0                  # adaptive to_UP in-tolerance exit (production ang_tol)
NEAR_DEG = 3.0 * TOL_DEG       # diagnostic live partition of the cross-product branch (not a production boundary)
STAGES = ("anti", "cross_far", "cross_near", "settle")


def branch_of(x: np.ndarray, stage: str, ang_deg: float) -> str:
    """Live code branch of the production adaptive law for this row (from the 39-D shadow features only).

    settle     : production settle loop (zero rotation command)
    anti       : tilt_omega_toward antiparallel branch (c <= -0.92 or |u x t| < 0.08): axis from hand x projected off u
    cross_far / cross_near : regular cross(u, t) branch split at 3*tol (diagnostic partition of one production branch)
    """
    if stage == "settle":
        return "settle"
    u = np.asarray(x[0:3], float)
    c = float(np.clip(np.dot(u, UP), -1.0, 1.0))
    n = float(np.sqrt(max(0.0, 1.0 - c * c)))
    if c <= -0.92 or n < 0.08:
        return "anti"
    return "cross_far" if ang_deg > NEAR_DEG else "cross_near"


def mix(aN: np.ndarray, aE: np.ndarray, branch: str, d: dict) -> tuple[np.ndarray, dict]:
    """Executed rotation command (body-frame normalised) and the per-row decomposition used for audit."""
    mode = d.get("mode", "lerp")
    eN = aN - aE
    nE = float(np.linalg.norm(aE))
    dE = aE / nE if nE > 1e-9 else np.zeros(3)
    along = float(np.dot(eN, dE)) * dE
    off = eN - along
    nN = float(np.linalg.norm(aN))
    dN = aN / nN if nN > 1e-9 else np.zeros(3)
    if mode == "lerp":
        lam = float(d["lam"])
        out = aN.copy() if lam == 1.0 else aE + lam * eN
    elif mode == "stage_oracle":          # Oracle rotation in the listed live branches, neural elsewhere
        out = aE.copy() if branch in d["stages"] else aN.copy()
    elif mode == "stage_neural":          # neural rotation only in the listed live branches, Oracle elsewhere
        out = aN.copy() if branch in d["stages"] else aE.copy()
    elif mode == "dirN_magE":
        out = dN * nE
    elif mode == "dirE_magN":
        out = dE * nN
    elif mode == "alongE_offN":
        out = aE + off
    elif mode == "alongN_offE":
        out = aE + along
    else:
        raise ValueError(mode)
    return np.clip(out, -1.0, 1.0), {"nE": nE, "nN": nN}


class Engine24(Engine):
    """D23 engine + D24 rotation mixing (adaptive to_UP only)."""

    def __init__(self, env, arm: Arm, d24: dict | None = None, **kw) -> None:
        super().__init__(env, arm, **kw)
        self.d24 = d24 or {}
        um = self.d24.get("up_model")        # Part E: replace the frozen D21 adaptive to_UP network (T1 / T2)
        if um in ("t1", "t2") and self.models:
            from experiments.precision.d24_adaptive_to_up.train24 import load_t

            self.models = dict(self.models)
            self.models["to_UP"] = load_t(um, int(arm.seed))

    def _provide(self, sim, action, a_prod, ctx, rec, is_arr32):
        commit = super()._provide(sim, action, a_prod, ctx, rec, is_arr32)
        inv = self.inv_stack[-1] if self.inv_stack else None
        rec.aN = None
        rec.branch = ""
        if inv is None or inv.variant != "to_UP_adaptive" or inv.kind != "tilt":
            return commit
        x = getattr(inv, "last_x", None)
        if x is None:
            return commit
        rec.branch = branch_of(x[0], rec.stage, rec.ang)
        if rec.tag != "D21:to_UP":        # gate fallback / Oracle row: nothing to mix
            return commit
        aN = np.array(action[3:6], np.float64)          # clipped neural proposal written by the D23 provider
        aE = np.array(a_prod[3:6], np.float64)          # production action of this step
        rec.aN = aN.copy()
        if self.d24.get("mode"):
            if not is_arr32:
                raise RuntimeError("cannot edit production action in place (non-float32 ndarray)")
            new, _ = mix(aN, aE, rec.branch, self.d24)
            action[3:6] = new.astype(np.float32)
        return commit


def extras(eng: Engine24) -> dict[str, Any]:
    """Per-row neural proposal and live branch for the committed tape and every rolled-back block."""
    def pack(recs):
        aN = np.asarray([r.aN if getattr(r, "aN", None) is not None else (np.nan, np.nan, np.nan) for r in recs],
                        np.float64).reshape(-1, 3)
        br = [getattr(r, "branch", "") for r in recs]
        return aN, br

    aN, br = pack(eng.tape)
    gh = []
    for g in eng.ghost:
        a2, b2 = pack(g["recs"])
        gh.append({"aN": a2, "branch": b2})
    return {"aN": aN, "branch": br, "ghost_extra": gh}
