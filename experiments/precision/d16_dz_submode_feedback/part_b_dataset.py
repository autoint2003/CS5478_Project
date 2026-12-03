"""Part B — Controlled CORRECT_DZ_INWARD submode dataset construction & DATASET_MANIFEST.json.

Reuses clean committed CORRECT_DZ_INWARD steps from D15:
  - Train: 37 episodes, 23 donors, 65,446 motion steps (798 CTX=160 windows)
  - Val:   8 episodes,  5 donors, 14,412 motion steps (176 CTX=160 windows)
  - Exact supervised timestep equivalence with D15 ArmC_CORRECT_DZ_INWARD
  - Chronological observable history preserved across all internal submode boundaries
  - Pre-execution causal submode labels in {0..8} (no future obs/actions/submode leakage)
  - Global 111-token M111 codebook kept intact; zero artificial HANDOFF labels; no oversampling
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d16_dz_submode_feedback.io_util import write_json
from experiments.precision.d16_dz_submode_feedback.paths import (
    CTX,
    D15_OUT,
    D16_OUT,
    MANIFEST_045,
    RHO,
    STRIDE,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
    SUBPHASE_TO_SUBMODE,
    TARGET_SKILL,
)
from models.m111_checkpoint import HANDOFF, MOTION_K


def _make_window(
    ep_meta: dict[str, Any],
    arr: dict[str, Any],
    *,
    ctx_start: int,
    sup_start: int,
    sup_end: int,
) -> dict[str, Any]:
    assert 0 <= ctx_start <= sup_start < sup_end <= int(arr["n_dz"])
    assert (sup_end - ctx_start) <= CTX
    w_len = sup_end - ctx_start
    mask = np.zeros(w_len, dtype=np.bool_)
    mask[sup_start - ctx_start : sup_end - ctx_start] = True
    return {
        "traj_id": ep_meta["traj_id"],
        "donor_id": ep_meta["donor_id"],
        "family": ep_meta["family"],
        "split": ep_meta["split"],
        "ctx_start": int(ctx_start),
        "sup_start": int(sup_start),
        "sup_end": int(sup_end),
        "observations": arr["observations"][ctx_start:sup_end],
        "prev_actions": arr["prev_actions"][ctx_start:sup_end],
        "tokens": arr["tokens"][ctx_start:sup_end],
        "residuals": arr["residuals"][ctx_start:sup_end],
        "submode_ids": arr["submode_ids"][ctx_start:sup_end],
        "submode_names": arr["submode_names"][ctx_start:sup_end],
        "subphases": arr["subphases"][ctx_start:sup_end],
        "raw_actions": arr["raw_actions"][ctx_start:sup_end],
        "recon_actions": arr["recon_actions"][ctx_start:sup_end],
        "loss_mask": mask,
        "n_window_steps": int(w_len),
        "n_supervised_steps": int(sup_end - sup_start),
        # Stepwise physical metadata for Part D offline breakdown (never fed to models)
        "e_signed_mm": arr["e_signed_mm"][ctx_start:sup_end],
        "alpha_up_deg": arr["alpha_up_deg"][ctx_start:sup_end],
        "fn_tot": arr["fn_tot"][ctx_start:sup_end],
        "v_rel_h": arr["v_rel_h"][ctx_start:sup_end],
        "bilateral": arr["bilateral"][ctx_start:sup_end],
        "submode_entry": arr["submode_entry"][ctx_start:sup_end],
        "submode_exit": arr["submode_exit"][ctx_start:sup_end],
    }


def build_dz_windows(ep_meta: dict[str, Any], arr: dict[str, Any]) -> list[dict[str, Any]]:
    """Build exact CTX=160, STRIDE=80 causal windows matching D15 build_segment_windows."""
    n = int(arr["n_dz"])
    windows: list[dict[str, Any]] = []
    covered = np.zeros(n, dtype=np.bool_)
    if n <= CTX:
        windows.append(_make_window(ep_meta, arr, ctx_start=0, sup_start=0, sup_end=n))
        covered[:] = True
    else:
        s0 = 0
        s1 = CTX
        windows.append(_make_window(ep_meta, arr, ctx_start=0, sup_start=s0, sup_end=s1))
        covered[s0:s1] = True
        while s1 < n:
            s0 = s1
            s1 = min(s0 + STRIDE, n)
            ctx_start = max(0, s1 - CTX)
            windows.append(_make_window(ep_meta, arr, ctx_start=ctx_start, sup_start=s0, sup_end=s1))
            covered[s0:s1] = True
    assert bool(covered.all()), f"{ep_meta['traj_id']}: incomplete coverage"
    return windows


def run_part_b() -> dict[str, Any]:
    d15_ext = json.loads((D15_OUT / "episodes" / "EXTRACTION_SUMMARY.json").read_text(encoding="utf-8"))
    d15_bundle = torch.load(D15_OUT / "dataset" / "d15_windows_ctx160.pt", weights_only=False)

    windows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    episodes_data: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}

    for ep in d15_ext["episodes"]:
        sp = ep["split"]
        z = np.load(D15_OUT / ep["npz_relpath"], allow_pickle=True)
        skills = [str(s) for s in z["skills"]]
        dz_idx = [i for i, s in enumerate(skills) if s == TARGET_SKILL]
        if not dz_idx:
            continue
        assert dz_idx == list(range(dz_idx[0], dz_idx[-1] + 1))
        assert dz_idx[0] == 0, f"{ep['traj_id']}: expected CORRECT_DZ_INWARD start_step=0"
        a0, b0 = dz_idx[0], dz_idx[-1] + 1

        raw_subs = [str(s) for s in z["subphases"][a0:b0]]
        cm_names = [SUBPHASE_TO_SUBMODE[s] for s in raw_subs]
        cm_ids = np.asarray([SUBMODE_TO_ID[s] for s in cm_names], dtype=np.int64)
        n_dz = len(cm_names)

        # Verify causal prev_actions alignment
        ra = np.asarray(z["raw_actions"][a0:b0], np.float32)
        pa = np.asarray(z["prev_actions"][a0:b0], np.float32)
        assert np.allclose(pa[1:], ra[:-1], atol=1e-6), f"{ep['traj_id']}: prev!=raw break"
        assert float(np.max(np.abs(pa[0]))) < 1e-6, f"{ep['traj_id']}: prev[0]!=0"

        toks = np.asarray(z["tokens"][a0:b0], np.int64)
        assert int(toks.min()) >= 0 and int(toks.max()) < MOTION_K, "HANDOFF leaked into DZ_INWARD"

        entry = np.zeros(n_dz, dtype=np.bool_)
        exit_ = np.zeros(n_dz, dtype=np.bool_)
        entry[0] = True
        exit_[-1] = True
        for t in range(1, n_dz):
            if cm_ids[t] != cm_ids[t - 1]:
                entry[t] = True
                exit_[t - 1] = True

        obs_dz = np.asarray(z["observations"][a0:b0], np.float32)
        arr = {
            "traj_id": ep["traj_id"],
            "donor_id": ep["donor_id"],
            "family": ep["family"],
            "split": sp,
            "n_dz": n_dz,
            "observations": obs_dz,
            "prev_actions": pa,
            "tokens": toks,
            "residuals": np.asarray(z["residuals"][a0:b0], np.float32),
            "submode_ids": cm_ids,
            "submode_names": cm_names,
            "subphases": raw_subs,
            "raw_actions": ra,
            "recon_actions": np.asarray(z["recon_actions"][a0:b0], np.float32),
            "e_signed_mm": np.asarray(z["e_signed_mm"][a0:b0], np.float32),
            "alpha_up_deg": np.asarray(z["alpha_up_deg"][a0:b0], np.float32),
            "fn_tot": np.asarray(z["fn_tot"][a0:b0], np.float32),
            "v_rel_h": (obs_dz[:, 30:33] * 2.0).astype(np.float32),
            "bilateral": np.asarray(z["bilateral"][a0:b0], np.bool_),
            "submode_entry": entry,
            "submode_exit": exit_,
        }
        episodes_data[sp].append(arr)
        windows_by_split[sp].extend(build_dz_windows(ep, arr))

    # Verify bit-for-bit match against D15 ArmC_CORRECT_DZ_INWARD windows
    equiv_checks = {}
    for sp in ("train", "val"):
        d15_w = d15_bundle["skill_windows"][sp][TARGET_SKILL]
        d16_w = windows_by_split[sp]
        assert len(d15_w) == len(d16_w), f"{sp}: len mismatch {len(d15_w)} vs {len(d16_w)}"
        max_obs_diff = 0.0
        max_prev_diff = 0.0
        max_res_diff = 0.0
        n_sup = 0
        for w5, w6 in zip(d15_w, d16_w):
            assert w5["traj_id"] == w6["traj_id"]
            assert w5["sup_start"] == w6["sup_start"] and w5["sup_end"] == w6["sup_end"]
            assert np.array_equal(w5["tokens"], w6["tokens"])
            assert np.array_equal(w5["loss_mask"], w6["loss_mask"])
            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(w5["observations"] - w6["observations"]))))
            max_prev_diff = max(max_prev_diff, float(np.max(np.abs(w5["prev_actions"] - w6["prev_actions"]))))
            max_res_diff = max(max_res_diff, float(np.max(np.abs(w5["residuals"] - w6["residuals"]))))
            n_sup += int(w6["loss_mask"].sum())
        assert max_obs_diff == 0.0 and max_prev_diff == 0.0 and max_res_diff == 0.0
        equiv_checks[sp] = {
            "n_windows": len(d16_w),
            "n_supervised_steps": n_sup,
            "n_episodes": len(episodes_data[sp]),
            "n_donors": len({e["donor_id"] for e in episodes_data[sp]}),
            "exact_match_with_d15_dz_windows": True,
            "max_obs_diff": max_obs_diff,
            "max_prev_diff": max_prev_diff,
            "max_res_diff": max_res_diff,
            "handoff_targets_count": 0,
        }

    # Rare tokens (<1% of train CORRECT_DZ_INWARD steps) + D15 global rare tokens
    dz_tr_tok_hist = Counter()
    for e in episodes_data["train"]:
        for t in e["tokens"].tolist():
            dz_tr_tok_hist[int(t)] += 1
    n_dz_tr = sum(dz_tr_tok_hist.values())
    dz_rare_tokens = sorted(t for t, c in dz_tr_tok_hist.items() if c <= max(1, int(0.01 * n_dz_tr)))
    d15_global_rare = sorted(int(t) for t in d15_bundle["train_rare_tokens_global"])

    # Per-split, per-submode step/donor/token stats
    submode_stats: dict[str, dict[str, Any]] = {"train": {}, "val": {}}
    for sp in ("train", "val"):
        for cm in SUBMODE_NAMES:
            sid = SUBMODE_TO_ID[cm]
            donors = sorted({e["donor_id"] for e in episodes_data[sp] if bool((e["submode_ids"] == sid).any())})
            eps = [e["traj_id"] for e in episodes_data[sp] if bool((e["submode_ids"] == sid).any())]
            toks_cm = [
                int(t)
                for e in episodes_data[sp]
                for t, s in zip(e["tokens"].tolist(), e["submode_ids"].tolist())
                if s == sid
            ]
            th = Counter(toks_cm)
            submode_stats[sp][cm] = {
                "submode_id": sid,
                "steps": len(toks_cm),
                "donors": len(donors),
                "donor_ids": donors,
                "episodes": len(eps),
                "unique_tokens": len(th),
                "rare_dz_token_steps": sum(1 for t in toks_cm if t in dz_rare_tokens),
                "rare_d15_global_token_steps": sum(1 for t in toks_cm if t in d15_global_rare),
            }

    # Donor disjoint verification
    tr_d = sorted({e["donor_id"] for e in episodes_data["train"]})
    va_d = sorted({e["donor_id"] for e in episodes_data["val"]})
    assert not (set(tr_d) & set(va_d)), "Donor leakage!"

    cache_path = D16_OUT / "dataset" / "d16_dz_inward_ctx160.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "target_skill": TARGET_SKILL,
            "submode_names": SUBMODE_NAMES,
            "submode_to_id": SUBMODE_TO_ID,
            "subphase_to_submode": SUBPHASE_TO_SUBMODE,
            "ctx": CTX,
            "stride": STRIDE,
            "rho": RHO,
            "dz_rare_tokens_lt_1pct": dz_rare_tokens,
            "d15_global_rare_tokens": d15_global_rare,
            "windows": windows_by_split,
            "episodes": episodes_data,
        },
        cache_path,
    )

    manifest = {
        "provenance": {
            "source_extraction": "results/experiments/d15_skill_specialized_imitation/episodes/EXTRACTION_SUMMARY.json",
            "d15_windows_reference": "results/experiments/d15_skill_specialized_imitation/dataset/d15_windows_ctx160.pt",
            "source_manifest": str(MANIFEST_045).replace("\\", "/"),
            "target_skill": TARGET_SKILL,
            "rho": RHO,
            "context_length": CTX,
            "window_stride": STRIDE,
            "m111_motion_vocab": MOTION_K,
            "handoff_token": HANDOFF,
            "submode_names": list(SUBMODE_NAMES),
            "submode_to_id": SUBMODE_TO_ID,
            "subphase_to_submode": SUBPHASE_TO_SUBMODE,
            "pre_execution_causal_submode_alignment": True,
            "future_obs_actions_submodes_excluded": True,
            "artificial_handoff_at_submode_boundaries": False,
            "oversampling_applied": False,
            "global_m111_vocab_intact": True,
            "sealed_p64_accessed": False,
            "test_split_accessed": False,
        },
        "donor_splits": {
            "train_donors": tr_d,
            "val_donors": va_d,
            "n_train_donors": len(tr_d),
            "n_val_donors": len(va_d),
            "exact_donor_overlap": [],
            "preserved_d2_suffix_caveat": {"400490": ["p33_slide_quota_400490 (train)", "p34_slide_quota_400490 (val)"]},
        },
        "equivalence_and_conservation": equiv_checks,
        "rare_tokens": {
            "dz_inward_lt_1pct_threshold": max(1, int(0.01 * n_dz_tr)),
            "dz_inward_rare_tokens": dz_rare_tokens,
            "d15_global_rare_tokens": d15_global_rare,
        },
        "per_split_per_submode": submode_stats,
        "cached_dataset_path": str(cache_path).replace("\\", "/"),
    }
    write_json(D16_OUT / "DATASET_MANIFEST.json", manifest)
    print(f"[D16 Part B] Wrote {D16_OUT / 'DATASET_MANIFEST.json'} and {cache_path}", flush=True)
    for sp in ("train", "val"):
        c = equiv_checks[sp]
        print(
            f"  {sp}: eps={c['n_episodes']}, donors={c['n_donors']}, windows={c['n_windows']}, "
            f"steps={c['n_supervised_steps']}, exact_d15_match={c['exact_match_with_d15_dz_windows']}",
            flush=True,
        )
    return manifest


if __name__ == "__main__":
    run_part_b()
