"""D16 model definitions for the 2x2 factorial ablation on CORRECT_DZ_INWARD.

Arm A (Baseline):            39D obs + 7D prev_actions  (87,927 params; reuses verified D15 ArmC_CORRECT_DZ_INWARD)
Arm B (SubmodeCond):         39D obs + 7D prev_actions + 64D submode_emb (88,503 params)
Arm C (ObsOnly):             39D obs + 7D zeroed prev_actions            (87,927 params)
Arm D (SubmodeObsOnly):      39D obs + 7D zeroed prev_actions + 64D submode_emb (88,503 params)

All arms share the exact 2-layer, 4-head, d=64, dim_feedforward=128, ReLU, CTX=160
causal Transformer architecture and frozen M111 codebook (111 motion + HANDOFF, rho=0.45).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d12_full_history_transformer.model import LongContextPolicy
from experiments.precision.d16_dz_submode_feedback.paths import CTX, RHO, SUBMODE_NAMES
from models.m111_checkpoint import load_m111_book
from training.skill_aware_action_vocab import ResidualBudget


class SubmodeConditionedPolicy(LongContextPolicy):
    """Arm B / D: LongContextPolicy + learned 64-D submode embedding (optional prev zeroing)."""

    def __init__(
        self,
        proto,
        res_cap: float,
        *,
        max_pos: int = CTX,
        n_submodes: int = len(SUBMODE_NAMES),
        zero_prev: bool = False,
        handoff: bool = True,
    ):
        super().__init__(proto, res_cap, max_pos=max_pos, handoff=handoff)
        self.n_submodes = int(n_submodes)
        self.zero_prev = bool(zero_prev)
        self.submode_emb = torch.nn.Embedding(self.n_submodes, 64)

    def forward(self, obs, prev, submode_ids=None, pad_mask=None):
        if submode_ids is None:
            raise RuntimeError("SubmodeConditionedPolicy requires submode_ids")
        prev_in = torch.zeros_like(prev) if self.zero_prev else prev
        x = torch.cat([obs, prev_in], dim=-1)
        t = x.shape[-2]
        if t > self.max_pos:
            raise RuntimeError(f"seq len {t} > max_pos {self.max_pos}")
        pos = self.pos(torch.arange(t, device=x.device))
        sm = self.submode_emb(submode_ids)
        h = self.in_proj(x) + pos + sm
        causal = torch.triu(torch.ones(t, t, device=x.device) * float("-inf"), diagonal=1)
        if x.dim() == 2:
            ctx = self.enc(h.unsqueeze(0), mask=causal)[0]
        else:
            ctx = self.enc(h, mask=causal, src_key_padding_mask=pad_mask)
        logits = self.logits(ctx)
        res = self.res_cap * torch.tanh(self.res(ctx))
        tok = torch.argmax(logits, dim=-1)
        motion = torch.clamp(tok, 0, self.n_motion - 1)
        act = torch.clamp(self.proto[motion] + res, -1.0, 1.0)
        if self.handoff_index is not None:
            act = torch.where(
                (tok == self.handoff_index).unsqueeze(-1), torch.zeros_like(act), act
            )
        return logits, res, act


class ObsOnlyPolicy(LongContextPolicy):
    """Arm C: LongContextPolicy with previous-action channels strictly zeroed after normalization."""

    def __init__(self, proto, res_cap: float, *, max_pos: int = CTX, handoff: bool = True):
        super().__init__(proto, res_cap, max_pos=max_pos, handoff=handoff)
        self.zero_prev = True

    def forward(self, obs, prev, pad_mask=None):
        return super().forward(obs, torch.zeros_like(prev), pad_mask=pad_mask)


def get_res_cap(rho: float = RHO) -> float:
    r = ResidualBudget.from_spec(rho).as_array()
    return float(np.max(r))


def build_d16_model(
    arm: str,
    book: np.ndarray,
    device: torch.device,
    *,
    rho: float = RHO,
    max_pos: int = CTX,
):
    res_cap = get_res_cap(rho)
    if arm == "A":
        return LongContextPolicy(book, res_cap, max_pos=max_pos, handoff=True).to(device)
    if arm == "B":
        return SubmodeConditionedPolicy(
            book, res_cap, max_pos=max_pos, n_submodes=len(SUBMODE_NAMES), zero_prev=False, handoff=True
        ).to(device)
    if arm == "C":
        return ObsOnlyPolicy(book, res_cap, max_pos=max_pos, handoff=True).to(device)
    if arm == "D":
        return SubmodeConditionedPolicy(
            book, res_cap, max_pos=max_pos, n_submodes=len(SUBMODE_NAMES), zero_prev=True, handoff=True
        ).to(device)
    raise ValueError(f"unknown D16 arm: {arm}")


def arm_uses_submode(arm: str) -> bool:
    return arm in ("B", "D")


def arm_zeros_prev(arm: str) -> bool:
    return arm in ("C", "D")


def count_params(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    submode_emb = (
        sum(p.numel() for p in model.submode_emb.parameters())
        if hasattr(model, "submode_emb")
        else 0
    )
    return {"total": int(total), "trainable": int(trainable), "submode_emb": int(submode_emb)}


def save_d16_checkpoint(
    path: Path,
    model: torch.nn.Module,
    book: np.ndarray,
    *,
    meta: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "proto": np.asarray(book, np.float32),
            "res_cap": float(model.res_cap),
            "max_pos": int(model.max_pos),
            "meta": meta,
        },
        path,
    )


def load_d16_checkpoint(
    path: Path,
    device: torch.device,
    *,
    arm_override: str | None = None,
) -> tuple[torch.nn.Module, np.ndarray, dict[str, Any]]:
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    meta = dict(blob.get("meta") or {})
    arm = arm_override if arm_override is not None else str(meta["arm"])
    book, _, _ = load_m111_book()
    model = build_d16_model(arm, book, device, rho=RHO, max_pos=int(blob.get("max_pos", CTX)))
    model.load_state_dict(blob["model"], strict=True)
    if abs(float(model.res_cap) - RHO) > 1e-6:
        raise RuntimeError(f"unexpected res_cap {model.res_cap}")
    model.eval()
    return model, book, meta
