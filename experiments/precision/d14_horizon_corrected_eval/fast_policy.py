"""Faster causal forward for D12 LongContextPolicy — same weights, same logits.

Caches subsequent masks and uses inference_mode + optional AMP.
Does not change architecture or checkpoint contents.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch


_BIG_MASK: dict[str, torch.Tensor] = {}


def _causal_mask(t: int, device, max_t: int) -> torch.Tensor:
    """Single max_t×max_t causal mask; [:t,:t] slice is exactly the t×t causal mask."""
    key = str(device)
    m = _BIG_MASK.get(key)
    if m is None or m.shape[0] < max_t:
        m = torch.nn.Transformer.generate_square_subsequent_mask(max_t, device=device)
        _BIG_MASK[key] = m
    return m[:t, :t]


def fast_forward(model, obs: torch.Tensor, prev: torch.Tensor):
    """obs/prev: [T, D] on model device. Returns logits[T,K], res[T,7]."""
    x = torch.cat([obs, prev], dim=-1)
    t = x.shape[-2]
    if t > model.max_pos:
        raise RuntimeError(f"seq len {t} > max_pos {model.max_pos}")
    h = model.in_proj(x) + model.pos(torch.arange(t, device=x.device))
    mask = _causal_mask(t, x.device, int(model.max_pos)).contiguous()
    try:
        ctx = model.enc(h.unsqueeze(0), mask=mask, is_causal=True)[0]
    except TypeError:
        ctx = model.enc(h.unsqueeze(0), mask=mask)[0]
    logits = model.logits(ctx)
    res = model.res_cap * torch.tanh(model.res(ctx))
    return logits, res


class RingPolicy:
    """Keep only last max_pos obs/prev; AMP on CUDA."""

    def __init__(self, model, device, *, max_pos: int, use_amp: bool = True):
        self.model = model
        self.device = device
        self.max_pos = int(max_pos)
        self.use_amp = bool(use_amp) and str(device).startswith("cuda")
        self.obs: deque[np.ndarray] = deque(maxlen=self.max_pos)
        self.prev: deque[np.ndarray] = deque(maxlen=self.max_pos)

    def reset(self) -> None:
        self.obs.clear()
        self.prev.clear()

    def step(self, obs_np: np.ndarray, prev_np: np.ndarray) -> tuple[int, np.ndarray]:
        self.obs.append(np.asarray(obs_np, np.float32))
        self.prev.append(np.asarray(prev_np, np.float32))
        o = torch.as_tensor(np.stack(self.obs), device=self.device)
        p = torch.as_tensor(np.stack(self.prev), device=self.device)
        with torch.inference_mode():
            if self.use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits, resid = fast_forward(self.model, o, p)
            else:
                logits, resid = fast_forward(self.model, o, p)
        tok = int(torch.argmax(logits[-1].float()).item())
        r = resid[-1].float().detach().cpu().numpy().astype(np.float32)
        return tok, r
