"""D17 model architectures for the 4-arm factorial comparison.

  Arm A: Reused exact D16 ArmB_SubmodeCond (39D obs + 7D prev + 64D submode_emb, 88,503 params)
  Arm B: Arm A + Category 1 enhanced physical obs (31D), Category 2 refs zero-masked (91,703 params)
  Arm C: Arm A + Category 2 latched control refs (19D), Category 1 obs zero-masked (91,703 params)
  Arm D: Arm A + Category 1 (31D) + Category 2 (19D) (91,703 params)

All new arms B/C/D share the EXACT SAME 96-D fixed-size input slot layout:
  [obs (39D), prev (7D), enh_obs (31D), ref_obs (19D)] -> Linear(96, 64)
with strict slot masking for inactive groups, identical 2-layer 4-head d=64 ff=128
causal Transformer architecture, CTX=160, and frozen global M111 codebook (rho=0.45).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from experiments.precision.d16_dz_submode_feedback.d16_models import (
    get_res_cap,
    load_d16_checkpoint,
)
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_OBS_BASE,
    D_PHYS,
    D_PREV,
    D_REF,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CTX,
    RHO,
    SUBMODE_NAMES,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, MOTION_K, load_m111_book

D_TOTAL_SLOTS = D_OBS_BASE + D_PREV + D_PHYS + D_REF  # 39 + 7 + 31 + 19 = 96

ARM_FEATURE_MASK = {
    "A": (False, False),
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}


class GoalConditionedD17Policy(nn.Module):
    """Unified 96-D fixed-slot causal Transformer for D17 Arms B, C, and D."""

    def __init__(
        self,
        proto: np.ndarray,
        res_cap: float,
        *,
        use_phys: bool,
        use_ref: bool,
        max_pos: int = CTX,
        n_submodes: int = len(SUBMODE_NAMES),
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        handoff: bool = True,
    ):
        super().__init__()
        self.register_buffer("proto", torch.as_tensor(proto, dtype=torch.float32))
        self.res_cap = float(res_cap)
        self.use_phys = bool(use_phys)
        self.use_ref = bool(use_ref)
        self.max_pos = int(max_pos)
        self.n_submodes = int(n_submodes)
        self.n_motion = int(MOTION_K)
        self.handoff_index = int(HANDOFF) if handoff else None

        self.in_proj = nn.Linear(D_TOTAL_SLOTS, d_model)
        self.pos = nn.Embedding(self.max_pos, d_model)
        self.submode_emb = nn.Embedding(self.n_submodes, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="relu",
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.logits = nn.Linear(d_model, LOGIT_K if handoff else MOTION_K)
        self.res = nn.Linear(d_model, 7)

    def pack_inputs(
        self,
        obs: torch.Tensor,
        prev: torch.Tensor,
        enh_obs: torch.Tensor | None = None,
        ref_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        phys_in = (
            enh_obs
            if (self.use_phys and enh_obs is not None)
            else torch.zeros(*obs.shape[:-1], D_PHYS, dtype=obs.dtype, device=obs.device)
        )
        ref_in = (
            ref_obs
            if (self.use_ref and ref_obs is not None)
            else torch.zeros(*obs.shape[:-1], D_REF, dtype=obs.dtype, device=obs.device)
        )
        return torch.cat([obs, prev, phys_in, ref_in], dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        prev: torch.Tensor,
        submode_ids: torch.Tensor,
        enh_obs: torch.Tensor | None = None,
        ref_obs: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ):
        x = self.pack_inputs(obs, prev, enh_obs=enh_obs, ref_obs=ref_obs)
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


def build_d17_model(
    arm: str,
    book: np.ndarray,
    device: torch.device,
    *,
    rho: float = RHO,
    max_pos: int = CTX,
) -> nn.Module:
    if arm == "A":
        from experiments.precision.d16_dz_submode_feedback.d16_models import build_d16_model

        return build_d16_model("B", book, device, rho=rho, max_pos=max_pos)
    use_phys, use_ref = ARM_FEATURE_MASK[arm]
    return GoalConditionedD17Policy(
        book,
        get_res_cap(rho),
        use_phys=use_phys,
        use_ref=use_ref,
        max_pos=max_pos,
        n_submodes=len(SUBMODE_NAMES),
        handoff=True,
    ).to(device)


def count_d17_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    in_proj = sum(p.numel() for p in model.in_proj.parameters())
    return {"total": int(total), "trainable": int(trainable), "in_proj": int(in_proj)}


def save_d17_checkpoint(
    path: Path,
    model: nn.Module,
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


def load_d17_checkpoint(
    path: Path,
    device: torch.device,
    *,
    arm_override: str | None = None,
) -> tuple[nn.Module, np.ndarray, dict[str, Any]]:
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    meta = dict(blob.get("meta") or {})
    arm = arm_override if arm_override is not None else str(meta["arm"])
    if arm == "A":
        return load_d16_checkpoint(path, device, arm_override="B")
    book, _, _ = load_m111_book()
    model = build_d17_model(arm, book, device, rho=RHO, max_pos=int(blob.get("max_pos", CTX)))
    model.load_state_dict(blob["model"], strict=True)
    model.eval()
    return model, book, meta
