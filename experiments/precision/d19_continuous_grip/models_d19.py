"""D19 102-D causal Transformer policy (no explicit memory): M111 vs Continuous Grip a[6].

All four arms share the exact same 102-D input layout (mem_slot=0 strictly masked),
2-layer / 4-head / d=64 / ff=128 Transformer backbone, CTX=160, explicit submode
conditioning, and frozen M111 codebook (rho=0.45) for a[0:6] (and a[6] on Arms A/C).
Arms B and D replace a[6] decoding with a direct linear continuous grip regression
head trained against raw expert grip targets and clipped to legal bounds [-1, 1].
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from experiments.precision.d16_dz_submode_feedback.d16_models import get_res_cap
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_OBS_BASE,
    D_PHYS,
    D_PREV,
    D_REF,
)
from experiments.precision.d18_slip_dagger.paths import D_MEM_SLOT
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D19_ARM_USE_CONT,
    RHO,
    SUBMODE_NAMES,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, MOTION_K, load_m111_book

D_TOTAL_SLOTS_D19 = D_OBS_BASE + D_PREV + D_PHYS + D_REF + D_MEM_SLOT  # 39+7+31+19+6 = 102


class D19SlipPolicy(nn.Module):
    """Unified backbone for D19 Arms A/B (M111) and C/D (M111 a[0:6] + Continuous a[6])."""

    def __init__(
        self,
        proto: np.ndarray,
        res_cap: float,
        *,
        use_cont_grip: bool,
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
        self.register_buffer(
            "_causal_mask_full",
            torch.triu(torch.full((int(max_pos), int(max_pos)), float("-inf")), diagonal=1),
            persistent=False,
        )
        self.res_cap = float(res_cap)
        self.use_cont_grip = bool(use_cont_grip)
        self.max_pos = int(max_pos)
        self.n_submodes = int(n_submodes)
        self.n_motion = int(MOTION_K)
        self.handoff_index = int(HANDOFF) if handoff else None

        self.in_proj = nn.Linear(D_TOTAL_SLOTS_D19, d_model)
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
        self.grip_head = nn.Linear(d_model, 1) if self.use_cont_grip else None

    def pack_inputs(
        self,
        obs: torch.Tensor,
        prev: torch.Tensor,
        enh_obs: torch.Tensor,
        ref_obs: torch.Tensor,
    ) -> torch.Tensor:
        # Strict zero-mask on explicit dynamic-memory slot for all D19 arms
        mem_zero = torch.zeros(*obs.shape[:-1], D_MEM_SLOT, dtype=obs.dtype, device=obs.device)
        return torch.cat([obs, prev, enh_obs, ref_obs, mem_zero], dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        prev: torch.Tensor,
        submode_ids: torch.Tensor,
        enh_obs: torch.Tensor,
        ref_obs: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        x = self.pack_inputs(obs, prev, enh_obs, ref_obs)
        t = x.shape[-2]
        if t > self.max_pos:
            raise RuntimeError(f"seq len {t} > max_pos {self.max_pos}")
        pos = self.pos.weight[:t]
        sm = self.submode_emb(submode_ids)
        h = self.in_proj(x) + pos + sm
        causal = self._causal_mask_full[:t, :t]
        if x.dim() == 2:
            ctx = self.enc(h.unsqueeze(0), mask=causal)[0]
        else:
            ctx = self.enc(h, mask=causal, src_key_padding_mask=pad_mask)
        logits = self.logits(ctx)
        res = self.res_cap * torch.tanh(self.res(ctx))
        tok = torch.argmax(logits, dim=-1)
        motion = torch.clamp(tok, 0, self.n_motion - 1)
        act_m111 = torch.clamp(self.proto[motion] + res, -1.0, 1.0)
        if self.grip_head is not None:
            grip_raw = self.grip_head(ctx).squeeze(-1)
            grip_clipped = torch.clamp(grip_raw, -1.0, 1.0)
            act = torch.cat([act_m111[..., :6], grip_clipped.unsqueeze(-1)], dim=-1)
        else:
            grip_raw = None
            act = act_m111
        if self.handoff_index is not None:
            is_ho = (tok == self.handoff_index).unsqueeze(-1)
            act = torch.where(is_ho, torch.zeros_like(act), act)
        return {
            "logits": logits,
            "res": res,
            "grip_raw": grip_raw,
            "act": act,
            "act_m111": act_m111,
        }


def build_d19_model(
    arm: str,
    book: np.ndarray,
    device: torch.device,
    *,
    rho: float = RHO,
    max_pos: int = CTX,
) -> D19SlipPolicy:
    return D19SlipPolicy(
        book,
        get_res_cap(rho),
        use_cont_grip=D19_ARM_USE_CONT[arm],
        max_pos=max_pos,
        n_submodes=len(SUBMODE_NAMES),
        handoff=True,
    ).to(device)


def count_d19_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    grip_head = sum(p.numel() for p in model.grip_head.parameters()) if model.grip_head is not None else 0
    return {"total": int(total), "trainable": int(trainable), "grip_head": int(grip_head)}


def save_d19_checkpoint(
    path: Path,
    model: D19SlipPolicy,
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
            "use_cont_grip": bool(model.use_cont_grip),
            "meta": meta,
        },
        path,
    )


def load_d19_checkpoint(
    path: Path,
    device: torch.device,
    *,
    arm_override: str | None = None,
) -> tuple[D19SlipPolicy, np.ndarray, dict[str, Any]]:
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    meta = dict(blob.get("meta") or {})
    if arm_override is not None:
        use_cont = D19_ARM_USE_CONT[arm_override]
    else:
        use_cont = bool(blob.get("use_cont_grip", False))
    book, _, _ = load_m111_book()
    model = D19SlipPolicy(
        book,
        get_res_cap(float(meta.get("rho", RHO))),
        use_cont_grip=use_cont,
        max_pos=int(blob.get("max_pos", CTX)),
        n_submodes=len(SUBMODE_NAMES),
        handoff=True,
    ).to(device)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()
    return model, np.asarray(book, np.float32), meta


class D19ClosedLoopPolicy:
    """Strict fp32 causal CTX=160 sliding-window policy for D19 Arms A/B/C/D."""

    def __init__(
        self,
        model: D19SlipPolicy,
        book: np.ndarray,
        device: torch.device,
        *,
        max_pos: int = CTX,
    ):
        self.model = model.float().eval()
        self.book = np.asarray(book, np.float32)
        self.device = device
        self.max_pos = int(max_pos)
        self.x_buf: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.sub_buf: deque[int] = deque(maxlen=self.max_pos)

    def _pack_row(
        self,
        obs_np: np.ndarray,
        prev_np: np.ndarray,
        enh_np: np.ndarray,
        ref_np: np.ndarray,
    ) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(obs_np, np.float32),
                np.asarray(prev_np, np.float32),
                np.asarray(enh_np, np.float32),
                np.asarray(ref_np, np.float32),
                np.zeros(D_MEM_SLOT, dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)

    def prefill(
        self,
        obs_hist: np.ndarray,
        prev_hist: np.ndarray,
        enh_hist: np.ndarray,
        ref_hist: np.ndarray,
        sub_hist: np.ndarray,
    ) -> None:
        self.x_buf.clear()
        self.sub_buf.clear()
        n = len(obs_hist)
        start = max(0, n - (self.max_pos - 1))
        for i in range(start, n):
            self.x_buf.append(self._pack_row(obs_hist[i], prev_hist[i], enh_hist[i], ref_hist[i]))
            self.sub_buf.append(int(sub_hist[i]))

    def step(
        self,
        obs_np: np.ndarray,
        prev_np: np.ndarray,
        enh_np: np.ndarray,
        ref_np: np.ndarray,
        submode_id: int,
    ) -> dict[str, Any]:
        self.x_buf.append(self._pack_row(obs_np, prev_np, enh_np, ref_np))
        self.sub_buf.append(int(submode_id))

        x = torch.as_tensor(np.stack(self.x_buf), dtype=torch.float32, device=self.device)
        s = torch.as_tensor(list(self.sub_buf), dtype=torch.long, device=self.device)
        t = x.shape[0]
        with torch.inference_mode():
            h = self.model.in_proj(x) + self.model.pos.weight[:t] + self.model.submode_emb(s)
            causal = self.model._causal_mask_full[:t, :t]
            ctx = self.model.enc(h.unsqueeze(0), mask=causal)[0]
            logits = self.model.logits(ctx)
            resid = self.model.res_cap * torch.tanh(self.model.res(ctx))
            grip_raw = (
                float(self.model.grip_head(ctx[-1]).item())
                if self.model.grip_head is not None
                else None
            )

        lg = logits[-1].float().clone()
        lg[HANDOFF] = float("-inf")
        tok = int(torch.argmax(lg).item())
        res = resid[-1].float().detach().cpu().numpy().astype(np.float32)
        act_m111 = np.clip(self.book[tok] + res, -1.0, 1.0).astype(np.float32)
        if grip_raw is not None:
            act = act_m111.copy()
            act[6] = float(np.clip(grip_raw, -1.0, 1.0))
        else:
            act = act_m111
        return {
            "tok": tok,
            "res": res,
            "grip_raw": grip_raw,
            "act_m111": act_m111,
            "act": act,
        }
