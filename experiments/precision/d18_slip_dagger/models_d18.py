"""D18 unified 102-D causal Transformer policy for Arms A, B, C, and D.

All four arms share the exact same 102-D fixed-size input layout:
  [obs (39D), prev (7D), enh_obs (31D), ref_obs (19D), legal_mem_slot (6D)] -> Linear(102, 64)
with strict masking of legal_mem_slot to 0 for Arms A & B (and outside slip_dualloop
for Arms C & D), identical 2-layer / 4-head / d=64 / ff=128 causal Transformer,
CTX=160, explicit submode conditioning, and frozen M111 codebook (rho=0.45).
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
from experiments.precision.d18_slip_dagger.paths import (
    CTX,
    D_MEM_SLOT,
    RHO,
    SUBMODE_NAMES,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, MOTION_K, load_m111_book

D_TOTAL_SLOTS_D18 = D_OBS_BASE + D_PREV + D_PHYS + D_REF + D_MEM_SLOT  # 39+7+31+19+6 = 102

D18_ARM_USE_MEM = {
    "A": False,  # SFT, no explicit dynamic memory
    "B": False,  # Local DAgger, no explicit dynamic memory
    "C": True,   # SFT, legal pre-action dynamic memory
    "D": True,   # Local DAgger, legal pre-action dynamic memory
}

D18_ARM_LABELS = {
    "A": "ArmA_SFT_NoMem",
    "B": "ArmB_DAgger_NoMem",
    "C": "ArmC_SFT_LegalMem",
    "D": "ArmD_DAgger_LegalMem",
}


class D18SlipPolicy(nn.Module):
    """Unified 102-D fixed-slot causal Transformer for D18 Arms A, B, C, and D."""

    def __init__(
        self,
        proto: np.ndarray,
        res_cap: float,
        *,
        use_mem: bool,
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
        self.use_mem = bool(use_mem)
        self.max_pos = int(max_pos)
        self.n_submodes = int(n_submodes)
        self.n_motion = int(MOTION_K)
        self.handoff_index = int(HANDOFF) if handoff else None

        self.in_proj = nn.Linear(D_TOTAL_SLOTS_D18, d_model)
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
        enh_obs: torch.Tensor,
        ref_obs: torch.Tensor,
        mem_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_mem and mem_obs is not None:
            mem_in = mem_obs
        else:
            mem_in = torch.zeros(*obs.shape[:-1], D_MEM_SLOT, dtype=obs.dtype, device=obs.device)
        return torch.cat([obs, prev, enh_obs, ref_obs, mem_in], dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        prev: torch.Tensor,
        submode_ids: torch.Tensor,
        enh_obs: torch.Tensor,
        ref_obs: torch.Tensor,
        mem_obs: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ):
        x = self.pack_inputs(obs, prev, enh_obs, ref_obs, mem_obs=mem_obs)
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
        act = torch.clamp(self.proto[motion] + res, -1.0, 1.0)
        if self.handoff_index is not None:
            act = torch.where(
                (tok == self.handoff_index).unsqueeze(-1), torch.zeros_like(act), act
            )
        return logits, res, act


def build_d18_model(
    arm: str,
    book: np.ndarray,
    device: torch.device,
    *,
    rho: float = RHO,
    max_pos: int = CTX,
) -> D18SlipPolicy:
    return D18SlipPolicy(
        book,
        get_res_cap(rho),
        use_mem=D18_ARM_USE_MEM[arm],
        max_pos=max_pos,
        n_submodes=len(SUBMODE_NAMES),
        handoff=True,
    ).to(device)


def count_d18_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    in_proj = sum(p.numel() for p in model.in_proj.parameters())
    return {"total": int(total), "trainable": int(trainable), "in_proj": int(in_proj)}


def save_d18_checkpoint(
    path: Path,
    model: D18SlipPolicy,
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
            "use_mem": bool(model.use_mem),
            "meta": meta,
        },
        path,
    )


def load_d18_checkpoint(
    path: Path,
    device: torch.device,
    *,
    arm_override: str | None = None,
) -> tuple[D18SlipPolicy, np.ndarray, dict[str, Any]]:
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    meta = dict(blob.get("meta") or {})
    arm = arm_override if arm_override is not None else str(meta["arm"])
    book, _, _ = load_m111_book()
    model = build_d18_model(
        arm,
        book,
        device,
        rho=float(meta.get("rho", RHO)),
        max_pos=int(blob.get("max_pos", CTX)),
    )
    model.load_state_dict(blob["model"], strict=True)
    model.eval()
    return model, book, meta


class D18ClosedLoopPolicy:
    """Strict fp32 causal CTX=160 sliding-window policy for D18 Arms A/B/C/D."""

    def __init__(
        self,
        model: D18SlipPolicy,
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
        mem_np: np.ndarray,
    ) -> np.ndarray:
        if self.model.use_mem:
            m = np.asarray(mem_np, np.float32)
        else:
            m = np.zeros(D_MEM_SLOT, dtype=np.float32)
        return np.concatenate(
            [
                np.asarray(obs_np, np.float32),
                np.asarray(prev_np, np.float32),
                np.asarray(enh_np, np.float32),
                np.asarray(ref_np, np.float32),
                m,
            ],
            axis=-1,
        ).astype(np.float32)

    def prefill(
        self,
        obs_hist: np.ndarray,
        prev_hist: np.ndarray,
        enh_hist: np.ndarray,
        ref_hist: np.ndarray,
        mem_hist: np.ndarray,
        sub_hist: np.ndarray,
    ) -> None:
        self.x_buf.clear()
        self.sub_buf.clear()
        n = len(obs_hist)
        start = max(0, n - (self.max_pos - 1))
        for i in range(start, n):
            self.x_buf.append(
                self._pack_row(obs_hist[i], prev_hist[i], enh_hist[i], ref_hist[i], mem_hist[i])
            )
            self.sub_buf.append(int(sub_hist[i]))

    def step(
        self,
        obs_np: np.ndarray,
        prev_np: np.ndarray,
        enh_np: np.ndarray,
        ref_np: np.ndarray,
        mem_np: np.ndarray,
        submode_id: int,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        self.x_buf.append(self._pack_row(obs_np, prev_np, enh_np, ref_np, mem_np))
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

        lg = logits[-1].float().clone()
        lg[HANDOFF] = float("-inf")
        tok = int(torch.argmax(lg).item())
        res = resid[-1].float().detach().cpu().numpy().astype(np.float32)
        act = np.clip(self.book[tok] + res, -1.0, 1.0).astype(np.float32)
        return tok, res, act
