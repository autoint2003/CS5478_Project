"""Build D18 clean dataset (attaching legal 5-D pre-action memory + validity flag)
and DAgger window builder for learner-state rollouts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d17_goal_conditioned_feedback.paths import SUBMODE_NAMES
from experiments.precision.d18_slip_dagger.dualloop_local import (
    LocalSlipDualLoop,
    compute_mem_norm_stats,
    normalize_legal_mem,
)
from experiments.precision.d18_slip_dagger.paths import (
    CTX,
    D17_DATASET_DIR,
    D18_DATASET_DIR,
    LEGAL_MEM_NAMES,
    SLIP_SUBMODE_ID,
    STRIDE,
)


def extract_episode_legal_pre_mem(ep: dict[str, Any]) -> np.ndarray:
    """Reconstruct exact 5-D pre-action legal DualLoop state across an episode."""
    n = len(ep["raw_actions"])
    raw_mem = np.zeros((n, 5), dtype=np.float32)
    idxs = np.where(ep["submode_ids"] == SLIP_SUBMODE_ID)[0]
    if len(idxs) == 0:
        return raw_mem
    assert np.array_equal(idxs, np.arange(idxs[0], idxs[-1] + 1)), ep["traj_id"]
    rp = ep["raw_phys"]
    bil = ep["bilateral"]
    dl = LocalSlipDualLoop()
    dl.reset_entry(float(rp[idxs[0], 2] + rp[idxs[0], 3]))
    for idx in idxs:
        raw_mem[idx] = dl.pre_memory()
        vr = (rp[idx, 10:13] / 1000.0).tolist()
        st = {
            "fn_tot": float(rp[idx, 2] + rp[idx, 3]),
            "v_rel_h": vr,
            "v_x": vr[0],
            "v_y": vr[1],
            "v_z": vr[2],
            "bilateral": bool(bil[idx]),
        }
        prop = dl.tx.propose(st)
        dl.commit_on_policy(prop)
    return raw_mem


def build_d18_clean_dataset() -> dict[str, Any]:
    D18_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    b17 = torch.load(D17_DATASET_DIR / "d17_dz_inward_ctx160.pt", weights_only=False)

    # 1. Extract legal pre-action mem per episode & fit stats strictly on train slip steps
    ep_raw_mem: dict[str, np.ndarray] = {}
    train_slip_mems = []
    for sp in ("train", "val"):
        for ep in b17["episodes"][sp]:
            rm = extract_episode_legal_pre_mem(ep)
            ep_raw_mem[ep["traj_id"]] = rm
            if sp == "train":
                mask = ep["submode_ids"] == SLIP_SUBMODE_ID
                if np.any(mask):
                    train_slip_mems.append(rm[mask])

    mem_stats = compute_mem_norm_stats(np.concatenate(train_slip_mems, axis=0))
    mem_stats["legal_mem_names"] = list(LEGAL_MEM_NAMES)
    (D18_DATASET_DIR / "mem_norm_stats.json").write_text(
        json.dumps(mem_stats, indent=2), encoding="utf-8"
    )

    # 2. Attach normalized 6-D legal mem slot to episodes & windows
    ep_mem_obs: dict[str, np.ndarray] = {}
    episodes_out: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for sp in ("train", "val"):
        for ep in b17["episodes"][sp]:
            tid = ep["traj_id"]
            is_slip = ep["submode_ids"] == SLIP_SUBMODE_ID
            mo = normalize_legal_mem(ep_raw_mem[tid], is_slip, mem_stats)
            assert np.isfinite(mo).all()
            if np.any(~is_slip):
                assert float(np.max(np.abs(mo[~is_slip]))) == 0.0
            ep_mem_obs[tid] = mo
            ep_copy = dict(ep)
            ep_copy["legal_pre_mem"] = ep_raw_mem[tid]
            ep_copy["mem_obs"] = mo
            episodes_out[sp].append(ep_copy)

    windows_out: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for sp in ("train", "val"):
        for w in b17["windows"][sp]:
            tid = w["traj_id"]
            c0 = int(w["ctx_start"])
            s1 = int(w["sup_end"])
            mo_w = ep_mem_obs[tid][c0:s1]
            assert len(mo_w) == int(w["n_window_steps"])
            w_copy = dict(w)
            w_copy["mem_obs"] = mo_w
            w_copy["is_dagger"] = False
            windows_out[sp].append(w_copy)

    out_bundle = {
        "episodes": episodes_out,
        "windows": windows_out,
        "mem_norm_stats": mem_stats,
        "submode_names": list(SUBMODE_NAMES),
    }
    torch.save(out_bundle, D18_DATASET_DIR / "d18_clean_ctx160.pt")
    print(
        f"[D18 dataset] saved d18_clean_ctx160.pt | train_w={len(windows_out['train'])} val_w={len(windows_out['val'])} "
        f"| train_slip={mem_stats['n_train_slip_steps']}",
        flush=True,
    )
    return out_bundle


def build_dagger_windows_from_rollouts(
    rollouts: list[dict[str, Any]],
    clean_ep_map: dict[str, dict[str, Any]],
    *,
    max_pos: int = CTX,
    stride: int = STRIDE,
) -> list[dict[str, Any]]:
    """Assemble CTX=160 causal training windows from valid learner rollouts.

    Prepends the true expert prefix before t_restart with loss_mask=False so the
    Transformer sees genuine pre-restart context while supervising ONLY valid
    learner-visited states (zero prefix double-counting, zero fabricated labels).
    """
    windows: list[dict[str, Any]] = []
    for r in rollouts:
        L = int(len(r["tokens"]))
        if L <= 0:
            continue
        tid = r["traj_id"]
        ep = clean_ep_map[tid]
        tr = int(r["t_restart"])

        # Keep up to (max_pos - 1) causal prefix steps before t_restart
        pref_keep = min(tr, max_pos - 1)
        p0 = tr - pref_keep

        obs = np.concatenate([ep["observations"][p0:tr], r["observations"]], axis=0).astype(np.float32)
        prev = np.concatenate([ep["prev_actions"][p0:tr], r["prev_actions"]], axis=0).astype(np.float32)
        enh = np.concatenate([ep["enh_obs"][p0:tr], r["enh_obs"]], axis=0).astype(np.float32)
        ref = np.concatenate([ep["ref_obs"][p0:tr], r["ref_obs"]], axis=0).astype(np.float32)
        mem = np.concatenate([ep["mem_obs"][p0:tr], r["mem_obs"]], axis=0).astype(np.float32)
        subs = np.concatenate([ep["submode_ids"][p0:tr], r["submode_ids"]], axis=0).astype(np.int64)
        # Prefix token/residual tensors are masked out by loss_mask=False
        toks = np.concatenate([ep["tokens"][p0:tr], r["tokens"]], axis=0).astype(np.int64)
        res = np.concatenate([ep["residuals"][p0:tr], r["residuals"]], axis=0).astype(np.float32)

        pref_len = tr - p0
        total_len = pref_len + L

        s0 = pref_len
        while s0 < total_len:
            s1 = min(s0 + stride, total_len)
            ctx_start = max(0, s1 - max_pos)
            w_len = s1 - ctx_start
            mask = np.zeros(w_len, dtype=np.bool_)
            mask[s0 - ctx_start : s1 - ctx_start] = True
            assert int(mask.sum()) == (s1 - s0)
            windows.append(
                {
                    "traj_id": tid,
                    "donor_id": ep["donor_id"],
                    "family": ep["family"],
                    "split": "train",
                    "condition": r["condition"],
                    "round_id": int(r["round_id"]),
                    "ctx_start": int(ctx_start),
                    "sup_start": int(s0),
                    "sup_end": int(s1),
                    "observations": obs[ctx_start:s1],
                    "prev_actions": prev[ctx_start:s1],
                    "enh_obs": enh[ctx_start:s1],
                    "ref_obs": ref[ctx_start:s1],
                    "mem_obs": mem[ctx_start:s1],
                    "tokens": toks[ctx_start:s1],
                    "residuals": res[ctx_start:s1],
                    "submode_ids": subs[ctx_start:s1],
                    "loss_mask": mask,
                    "n_window_steps": int(w_len),
                    "n_supervised_steps": int(s1 - s0),
                    "is_dagger": True,
                }
            )
            s0 = s1
    return windows


if __name__ == "__main__":
    build_d18_clean_dataset()
