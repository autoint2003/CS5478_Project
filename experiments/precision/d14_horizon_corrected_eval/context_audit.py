"""Part C — Long-context capacity audit for D12 checkpoints."""

from __future__ import annotations

from typing import Any

import torch

from experiments.precision.d12_full_history_transformer.train import load_d12_m111
from experiments.precision.d14_horizon_corrected_eval.io_util import write_json
from experiments.precision.d14_horizon_corrected_eval.paths import (
    ARMS,
    CORRECTED_HORIZON,
    CTX_FULL,
    D12_OUT,
    OUT,
    SEEDS,
)


def audit_context_capacity() -> dict[str, Any]:
    device = torch.device("cpu")
    rows = []
    for seed in SEEDS:
        for label, max_pos in ARMS:
            ckpt = D12_OUT / "checkpoints" / f"seed_{seed}" / label / "checkpoint_best.pt"
            if not ckpt.is_file():
                rows.append({"seed": seed, "model": label, "status": "MISSING_CKPT"})
                continue
            model, _ = load_d12_m111(ckpt, device, max_pos=max_pos)
            pos_rows = int(model.pos.weight.shape[0])
            # Verify forward rejects t > max_pos
            raises = False
            try:
                t = max_pos + 1
                o = torch.zeros(t, 39)
                p = torch.zeros(t, 7)
                model(o, p)
            except RuntimeError as e:
                raises = "seq len" in str(e) or ">" in str(e)

            # Documented inference policy from D12 eval_cl.policy_step:
            # obs_in = obs_seq[-max_pos:]  → sliding window; never feeds t>max_pos
            inference_policy = {
                "policy": "sliding_window_last_max_pos",
                "source": "d12_full_history_transformer/eval_cl.py::policy_step",
                "truncates_history": True,
                "reindexes_positions": (
                    "Yes — after truncation, positions are torch.arange(t) with "
                    f"t<=max_pos={max_pos}; indices always in [0, max_pos)."
                ),
                "unseen_positional_embeddings_required": False,
                "expands_learned_pos": False,
                "extrapolation_method": None,
            }

            supports_5000_full_untruncated = pos_rows >= CORRECTED_HORIZON
            if label == "C_full" and pos_rows < CORRECTED_HORIZON:
                support = {
                    "status": "SUPPORTED_WITH_DOCUMENTED_TRUNCATION",
                    "effective_context": pos_rows,
                    "episode_horizon": CORRECTED_HORIZON,
                    "note": (
                        f"Trained max_pos={pos_rows} < {CORRECTED_HORIZON}. "
                        "D14 uses D12's sliding-window policy (last max_pos steps). "
                        "Does NOT expand embeddings or invent extrapolation."
                    ),
                }
            elif supports_5000_full_untruncated:
                support = {
                    "status": "SUPPORTED_FULL_HISTORY",
                    "effective_context": pos_rows,
                    "episode_horizon": CORRECTED_HORIZON,
                }
            else:
                support = {
                    "status": "SUPPORTED_WITH_DOCUMENTED_TRUNCATION",
                    "effective_context": pos_rows,
                    "episode_horizon": CORRECTED_HORIZON,
                    "note": (
                        f"Context arm max_pos={pos_rows}; episode runs to "
                        f"{CORRECTED_HORIZON} with sliding window (D12 eval policy)."
                    ),
                }

            rows.append(
                {
                    "seed": seed,
                    "model": label,
                    "ckpt": str(ckpt).replace("\\", "/"),
                    "trained_positional_embedding_length": pos_rows,
                    "configured_max_pos": max_pos,
                    "pos_weight_shape": list(model.pos.weight.shape),
                    "forward_raises_if_seq_gt_max_pos": raises,
                    "inference_policy": inference_policy,
                    "support_for_horizon_5000": support,
                }
            )

    out = {
        "correct_horizon": CORRECTED_HORIZON,
        "d12_c_full_cap": CTX_FULL,
        "rows": rows,
        "summary": {
            "A_ctx160": "sliding window 160 over 5000-step episode",
            "B_ctx640": "sliding window 640 over 5000-step episode",
            "C_full": (
                f"sliding window {CTX_FULL} over 5000-step episode; "
                f"full untruncated history unsupported beyond {CTX_FULL} without "
                "changing architecture (not done)"
            ),
        },
        "no_pos_embedding_expansion": True,
        "no_untrained_extrapolation": True,
    }
    write_json(OUT / "CONTEXT_CAPACITY_AUDIT.json", out)
    return out
