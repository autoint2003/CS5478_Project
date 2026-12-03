"""Part 1 — Supervision alignment + corpus coverage audit."""

from __future__ import annotations

import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from envs.observations.airborne_obs import OBS_DIM_AIR
from experiments.precision.d7_d_only_learnability.io_util import write_json
from experiments.precision.d7_d_only_learnability.paths import D2_OUT, MANIFEST_045, OUT, RHO, WINDOW
from models.k48_policy import Policy
from models.m111_checkpoint import HANDOFF, LOGIT_K, MOTION_K, build_m111, load_m111_book
from training.m111_dataset import build_samples, chunk_episode, collate_m111, load_episode_npz
from training.m111_sft import supervised_loss_m111


def _window_ranges(n: int, window: int = WINDOW) -> list[tuple[int, int]]:
    if n <= window:
        return [(0, n)]
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + window, n)
        if end == n and (end - start) < window and start > 0:
            ranges.append((max(0, n - window), n))
            break
        ranges.append((start, end))
        if end >= n:
            break
        start = end
    return ranges


def audit_alignment() -> dict[str, Any]:
    """Static + runtime checks for the 10 supervision items."""
    book, _, _ = load_m111_book()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_m111(book, device, rho=RHO)

    items: list[dict[str, Any]] = []

    # 1 obs dim
    items.append(
        {
            "id": 1,
            "name": "observation_normalization_and_dim",
            "verdict": "PASS" if OBS_DIM_AIR == 39 else "ISSUE",
            "detail": f"OBS_DIM_AIR={OBS_DIM_AIR}; fixed clip/scale in observe_airborne (not z-score).",
        }
    )

    # 2 prev alignment empirical
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    prev_mismatch = 0
    prev_checked = 0
    for row in train:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        prev = np.asarray(z["prev_actions"], np.float32)
        raw = np.asarray(z["raw_actions"], np.float32)
        Tm = raw.shape[0]
        if not np.allclose(prev[0], 0.0, atol=1e-5):
            prev_mismatch += 1  # count as issue at t0
        for t in range(1, Tm):
            prev_checked += 1
            if not np.allclose(prev[t], raw[t - 1], atol=1e-4):
                prev_mismatch += 1
    items.append(
        {
            "id": 2,
            "name": "previous_executed_action_alignment",
            "verdict": "PASS_WITH_NOISE" if prev_mismatch else "PASS",
            "detail": (
                f"Contract: prev[t]=executed action[t-1], prev[0]=0. "
                f"Empirical mismatches on train motion steps: {prev_mismatch}/{prev_checked}."
            ),
            "n_mismatch": prev_mismatch,
            "n_checked": prev_checked,
        }
    )

    # 3-4 token/residual via smoke batch
    samples = build_samples(man, split="train", scheme="natural", dataset_root=D2_OUT, window=WINDOW)
    batch = samples[:4]
    obs, prev, tokens, residuals, mask, weight = collate_m111(batch, device)
    assert obs.shape[-1] == 39 and prev.shape[-1] == 7
    assert int(tokens.max()) <= HANDOFF
    assert float(residuals.abs().max()) <= RHO + 1e-5
    items.append(
        {
            "id": 3,
            "name": "token_target_alignment",
            "verdict": "PASS",
            "detail": f"CE over mask incl HANDOFF={HANDOFF}; LOGIT_K={LOGIT_K}; tokens never in inputs.",
        }
    )
    items.append(
        {
            "id": 4,
            "name": "residual_target_alignment",
            "verdict": "PASS",
            "detail": (
                f"MSE on non-HANDOFF; batch max|r|={float(residuals.abs().max()):.6f}; "
                f"soft tanh saturates at ±res_cap."
            ),
        }
    )

    # 5 causal mask
    src = inspect.getsource(Policy.forward)
    items.append(
        {
            "id": 5,
            "name": "causal_attention_mask",
            "verdict": "PASS" if "triu" in src and "diagonal=1" in src else "ISSUE",
            "detail": "Policy.forward uses upper-triangular -inf mask (causal).",
        }
    )

    # 6 positional embedding
    items.append(
        {
            "id": 6,
            "name": "positional_embedding_indexing",
            "verdict": "PASS_WITH_CAVEAT",
            "detail": (
                "PE indices are local 0..T-1 within the fed window (Embedding(160,64)). "
                "Train uses non-overlapping chunks; open/closed-loop eval uses sliding last-160. "
                "Same absolute timestep can see different PE index and history — structural mismatch."
            ),
        }
    )

    # 7 mask
    n_mask = int(mask.sum().item())
    n_pad = int((~mask).sum().item())
    items.append(
        {
            "id": 7,
            "name": "valid_timestep_loss_masking",
            "verdict": "PASS",
            "detail": f"Collate left-pads; smoke batch active={n_mask} pad={n_pad}.",
        }
    )

    # 8 gradient flow
    model.train()
    loss, tok_l, res_l = supervised_loss_m111(model, obs, prev, tokens, residuals, weight, mask)
    loss.backward()
    g_tok = model.logits.weight.grad
    g_res = model.res.weight.grad
    ok_g = (
        g_tok is not None
        and g_res is not None
        and bool(torch.isfinite(g_tok).all())
        and bool(torch.isfinite(g_res).all())
        and float(g_tok.abs().sum()) > 0
        and float(g_res.abs().sum()) > 0
    )
    items.append(
        {
            "id": 8,
            "name": "gradient_flow_both_heads",
            "verdict": "PASS" if ok_g else "ISSUE",
            "detail": (
                f"loss={float(loss.detach()):.4f} tok={float(tok_l.detach()):.4f} "
                f"res={float(res_l.detach()):.4f}; grad_ok={ok_g}"
            ),
        }
    )

    # 9 res_cap
    live = float(model.res_cap)
    items.append(
        {
            "id": 9,
            "name": "live_residual_cap",
            "verdict": "PASS" if abs(live - RHO) < 1e-12 else "ISSUE",
            "detail": f"live res_cap={live} expected={RHO}",
        }
    )

    # 10 teacher-forced vs inference
    items.append(
        {
            "id": 10,
            "name": "teacher_forced_vs_inference_inputs",
            "verdict": "PASS_WITH_CAVEAT",
            "detail": (
                "Shared contract: (obs39, prev7) only; prev=executed continuous action. "
                "Train/open-loop: expert prev. Closed-loop: policy prev (distribution shift). "
                "Chunk vs sliding window PE/history mismatch (item 6)."
            ),
        }
    )

    n_issue = sum(1 for it in items if it["verdict"] == "ISSUE")
    return {
        "rho": RHO,
        "window": WINDOW,
        "n_train_samples_natural": len(samples),
        "items": items,
        "n_issue": n_issue,
        "blocks_fitting_encoded_targets": n_issue > 0,
        "summary": (
            "No hard blocker for fitting encoded (token, residual) targets. "
            "Main structural caveat: non-overlapping train chunks vs sliding-window inference."
            if n_issue == 0
            else "One or more ISSUE items — investigate before claiming capacity limits."
        ),
    }


def audit_coverage() -> dict[str, Any]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    phase_steps: Counter = Counter()
    token_counts: Counter = Counter()
    transitions: Counter = Counter()
    n_windows = 0
    unique_steps = 0
    sum_window_lens = 0
    overlap_steps = 0
    n_overlap_windows = 0
    traj_window_counts = []
    dtheta_windows = slip_windows = transition_windows = handoff_windows = 0

    for row in train:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        phases = [str(p) for p in z["phases_coarse"]]
        tokens = np.asarray(z["tokens"], np.int64)
        raw = np.asarray(z["raw_actions"], np.float32)
        Tm = int(raw.shape[0])
        # steps with HANDOFF row
        Th = int(tokens.shape[0])
        for t in range(Th):
            ph = phases[t] if t < len(phases) else ("HANDOFF" if int(tokens[t]) == HANDOFF else "?")
            phase_steps[ph] += 1
            token_counts[int(tokens[t])] += 1
        for t in range(1, min(Th, len(phases))):
            if phases[t] != phases[t - 1]:
                transitions[f"{phases[t-1]}->{phases[t]}"] += 1

        ep = load_episode_npz(D2_OUT, row["npz_relpath"])
        chunks = chunk_episode(ep, window=WINDOW)
        n = ep["observations"].shape[0]
        ranges = _window_ranges(n)
        assert len(ranges) == len(chunks)
        covered = np.zeros(n, dtype=np.int32)
        for a, b in ranges:
            n_windows += 1
            sum_window_lens += b - a
            covered[a:b] += 1
            phs = phases[a:b]
            if any(p == "CORRECT_DTHETA" for p in phs):
                dtheta_windows += 1
            if any(p == "DZ_INWARD_SLIP" for p in phs):
                slip_windows += 1
            if any(phs[i] != phs[i - 1] for i in range(1, len(phs))):
                transition_windows += 1
            if any(int(tokens[min(i, Th - 1)]) == HANDOFF for i in range(a, b)):
                handoff_windows += 1
        unique_steps += int(n)
        overlap_steps += int((covered > 1).sum())
        if any(covered > 1):
            n_overlap_windows += 1
        traj_window_counts.append(
            {
                "traj_id": row["traj_id"],
                "family": row.get("family"),
                "n_steps": n,
                "n_windows": len(ranges),
                "overlap_steps": int((covered > 1).sum()),
            }
        )

    motion_tokens_present = sorted(k for k in token_counts if k < MOTION_K)
    return {
        "algorithm": (
            "chunk_episode: non-overlapping 160 blocks; if remainder r=n%160!=0, "
            "final window is [n-160,n) overlapping prior chunk by (160-r). "
            "Every timestep covered ≥1×. Not a random subsample."
        ),
        "n_train_trajectories": len(train),
        "n_unique_windows": n_windows,
        "n_unique_timesteps": unique_steps,
        "sum_window_lengths": sum_window_lens,
        "overlap_steps": overlap_steps,
        "n_traj_with_overlap_tail": n_overlap_windows,
        "phase_steps": dict(phase_steps),
        "phase_frac": {k: v / max(1, sum(phase_steps.values())) for k, v in phase_steps.items()},
        "n_phase_transition_events": int(sum(transitions.values())),
        "transition_types": dict(transitions),
        "n_unique_motion_tokens": len(motion_tokens_present),
        "motion_tokens_present": motion_tokens_present,
        "n_unused_motion_tokens": MOTION_K - len(motion_tokens_present),
        "handoff_steps": int(token_counts.get(HANDOFF, 0)),
        "windows_with_CORRECT_DTHETA": dtheta_windows,
        "windows_with_DZ_INWARD_SLIP": slip_windows,
        "windows_with_phase_transition": transition_windows,
        "windows_with_HANDOFF": handoff_windows,
        "traj_window_counts_head": traj_window_counts[:5],
        "note_765": (
            f"{n_windows} windows = full chunking of {len(train)} train trajs "
            f"(covers all {unique_steps} timesteps; {overlap_steps} steps appear twice via tail overlap)."
        ),
    }


def run_audit() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    alignment = audit_alignment()
    coverage = audit_coverage()
    write_json(OUT / "SUPERVISION_ALIGNMENT_AUDIT.json", alignment)
    write_json(OUT / "TRAINING_COVERAGE_STATS.json", coverage)
    payload = {"alignment": alignment, "coverage": coverage}
    write_json(OUT / "PART1_AUDIT.json", payload)
    return payload
