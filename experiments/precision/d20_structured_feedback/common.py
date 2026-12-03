"""D20 shared definitions: paths, production constants, causal feature extraction, MLP, data loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from data_generation.oracles.precision.state import (
    A0_SLIP,
    FN_INIT,
    FN_MAX,
    FN_MIN,
    FORCE_DA,
    FORCE_KP,
    SLIP_KN,
    V_SLIP,
)
from experiments.precision.d19_continuous_grip.paths import (
    D17_DATASET_DIR,
    D18_DATASET_DIR,
    MAX_SLIP_STEPS,
    ROOT,
    SEEDS,
    SLIP_SUBMODE_ID,
)

D20_CODE = ROOT / "experiments/precision/d20_structured_feedback"
D20_OUT = ROOT / "results/experiments/d20_structured_feedback"
D20_CKPT = D20_OUT / "checkpoints"
D20_TMP = D20_OUT / "_tmp"
D19_BANK = ROOT / "results/experiments/d19_continuous_grip/dataset/val_learner_query_bank.pt"
D19_RESULTS = ROOT / "results/experiments/d19_continuous_grip/d19_results.json"

# ---- production slip_dualloop constants (verified in part_a_audit) ----
KP, DA_MAX = float(FORCE_KP), float(FORCE_DA)  # 0.10, 0.12 per 20 ms step
A_MIN, A_MAX = -0.80, 1.0  # LocalSlipDualLoop ForcePController bounds (slip)
VZ_MAX_W = 0.8  # _height_hold_v_hand vmax (m/s, world)
KP_Z = 2.5  # _height_hold_v_hand kp (1/s)
V_Z_DOWN, V_Z_UP, V_XY = 3.8, 1.0, 1.0  # AIRBORNE_V3 hand-frame velocity normalisers (m/s)

MOTION_FEATS = ("obj_z_m", "z_ref_m", "e_z_mm", "g_row_x", "g_row_y", "g_row_z")
GRIP_FEATS = (
    "fn_tot", "fn_L", "fn_R", "v_along_mm_s",
    "fn_target_pre", "fn_filt_pre", "force_a_pre", "stick_pre", "slip_pre", "prev_grip",
)
D_MOT, D_GRIP = len(MOTION_FEATS), len(GRIP_FEATS)
FEAT_CLIP = 10.0  # |normalised input| clip (documented input-interface clip)


# ------------------------------------------------------------------ features
def world_up_in_hand(rp: np.ndarray) -> np.ndarray:
    """Third row of R_hand (= world-z axis expressed in the hand frame), from raw_phys only.

    Rh[:,0]=hand_x_w (rp[19:22]); Rh[:,2]=u_open_w (rp[22:25], U_OPEN_HAND=+hand_z); Rh[:,1]=z x x.
    """
    rp = np.asarray(rp, np.float64)
    x, zc = rp[..., 19:22], rp[..., 22:25]
    r0 = x[..., 2]
    r1 = zc[..., 0] * x[..., 1] - zc[..., 1] * x[..., 0]
    r2 = zc[..., 2]
    return np.stack([r0, r1, r2], axis=-1)


def motion_features(rp: np.ndarray, z_ref) -> np.ndarray:
    rp = np.asarray(rp, np.float64)
    z_ref = np.asarray(z_ref, np.float64)
    obj_z = rp[..., 0]
    row = world_up_in_hand(rp)
    return np.concatenate(
        [obj_z[..., None], z_ref[..., None], ((z_ref - obj_z) * 1e3)[..., None], row], axis=-1
    ).astype(np.float32)


def grip_features(rp: np.ndarray, pre_mem: np.ndarray, prev_grip) -> np.ndarray:
    """pre_mem = committed pre-action [fn_target, fn_filt, force_a, stick, slip]."""
    rp = np.asarray(rp, np.float64)
    pm = np.asarray(pre_mem, np.float64)
    fnL, fnR = rp[..., 2], rp[..., 3]
    cols = [fnL + fnR, fnL, fnR, rp[..., 12], pm[..., 0], pm[..., 1], pm[..., 2], pm[..., 3], pm[..., 4],
            np.asarray(prev_grip, np.float64)]
    return np.stack(cols, axis=-1).astype(np.float32)


def decode_vhand(a3: np.ndarray) -> np.ndarray:
    a3 = np.clip(np.asarray(a3, np.float64), -1.0, 1.0)
    vz = np.where(a3[..., 2] >= 0.0, a3[..., 2] * V_Z_DOWN, a3[..., 2] * V_Z_UP)
    return np.stack([a3[..., 0] * V_XY, a3[..., 1] * V_XY, vz], axis=-1)


def oracle_motion_from_feats(obj_z, z_ref, row) -> np.ndarray:
    """Analytic production height-hold re-implementation (used only to AUDIT, never as a model input)."""
    vz_w = np.clip(KP_Z * (np.asarray(z_ref, np.float64) - np.asarray(obj_z, np.float64)), -VZ_MAX_W, VZ_MAX_W)
    vh = vz_w[..., None] * np.asarray(row, np.float64)
    az = np.where(vh[..., 2] >= 0.0, vh[..., 2] / V_Z_DOWN, vh[..., 2] / V_Z_UP)
    return np.stack(
        [np.clip(vh[..., 0] / V_XY, -1, 1), np.clip(vh[..., 1] / V_XY, -1, 1), np.clip(az, -1, 1)], axis=-1
    )


def world_vz_from_action(a3: np.ndarray, row: np.ndarray) -> np.ndarray:
    """World-vertical velocity command (m/s) implied by hand-frame translation action: v_h . Rh[2,:]."""
    return np.sum(decode_vhand(a3) * np.asarray(row, np.float64), axis=-1)


# ------------------------------------------------------------------ model
class FeedbackMLP(nn.Module):
    """Linear(in,64)-SiLU-Linear(64,64)-SiLU-Linear(64,out) with training-only input/target normalisation."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, d_out)
        )
        self.register_buffer("x_mu", torch.zeros(d_in))
        self.register_buffer("x_sd", torch.ones(d_in))
        self.register_buffer("y_mu", torch.zeros(d_out))
        self.register_buffer("y_sd", torch.ones(d_out))

    def forward_norm(self, x_n: torch.Tensor) -> torch.Tensor:
        return self.net(x_n)

    def normalise_x(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.x_mu) / self.x_sd, -FEAT_CLIP, FEAT_CLIP)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Physical-unit prediction (no action limits applied)."""
        xt = torch.as_tensor(np.asarray(x, np.float32))
        y = self.net(self.normalise_x(xt)) * self.y_sd + self.y_mu
        return y.numpy().astype(np.float64)


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def save_ckpt(path: Path, model: FeedbackMLP, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "d_in": model.net[0].in_features,
                "d_out": model.net[4].out_features, "meta": meta}, path)


def load_ckpt(path: Path) -> FeedbackMLP:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FeedbackMLP(ck["d_in"], ck["d_out"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m


# ------------------------------------------------------------------ grip execution
def grip_execute(kind: str, raw_pred: float, force_a_pre: float) -> float:
    """Map network output (physical units) to the executed grip.

    inc: grip = clip(force_a_pre + clip(delta, +-DA_MAX), A_MIN, A_MAX)
    abs: grip = clip(force_a_pre + clip(pred - force_a_pre, +-DA_MAX), A_MIN, A_MAX)   (same limit, same state)
    """
    delta = float(raw_pred) if kind == "inc" else float(raw_pred) - float(force_a_pre)
    delta = float(np.clip(delta, -DA_MAX, DA_MAX))
    return float(np.clip(float(force_a_pre) + delta, A_MIN, A_MAX))


# ------------------------------------------------------------------ data
def slip_mask(ep: dict[str, Any]) -> np.ndarray:
    return np.asarray(ep["submode_ids"]) == SLIP_SUBMODE_ID


def load_clean() -> dict[str, Any]:
    return torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)


def episode_arrays(ep: dict[str, Any]) -> dict[str, np.ndarray]:
    m = slip_mask(ep)
    rp = np.asarray(ep["raw_phys"], np.float32)[m]
    zref = np.asarray(ep["raw_ref"], np.float32)[m, 1]
    pm = np.asarray(ep["legal_pre_mem"], np.float64)[m]
    ra = np.asarray(ep["raw_actions"], np.float32)[m]
    prev = np.asarray(ep["prev_actions"], np.float32)[m]
    return {"rp": rp, "z_ref": zref, "pre_mem": pm, "raw_a": ra, "prev": prev,
            "t_idx": np.flatnonzero(m), "ep_len": np.full(m.sum(), len(m)), "traj_id": ep["traj_id"],
            "donor_id": ep["donor_id"]}


def stack_split(clean: dict[str, Any], split: str) -> dict[str, np.ndarray]:
    parts = [episode_arrays(e) for e in clean["episodes"][split]]
    out = {k: np.concatenate([p[k] for p in parts], 0) for k in ("rp", "z_ref", "pre_mem", "raw_a", "prev", "t_idx")}
    out["donor_id"] = np.concatenate([[p["donor_id"]] * len(p["rp"]) for p in parts])
    out["traj_id"] = np.concatenate([[p["traj_id"]] * len(p["rp"]) for p in parts])
    return out


def build_xy(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    xm = motion_features(d["rp"], d["z_ref"])
    xg = grip_features(d["rp"], d["pre_mem"], d["prev"][:, 6])
    f_pre = d["pre_mem"][:, 2]
    return {
        "x_mot": xm, "x_grip": xg,
        "y_mot": d["raw_a"][:, 0:3].astype(np.float32),
        "y_abs": d["raw_a"][:, 6:7].astype(np.float32),
        "y_inc": (d["raw_a"][:, 6] - f_pre).astype(np.float32)[:, None],
        "force_a_pre": f_pre,
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
