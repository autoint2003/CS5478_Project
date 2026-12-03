"""D12 causal M111 policy with configurable positional length.

Architecture otherwise matches production M111/K48 Policy:
2 layers, 4 heads, d=64, 112-way logits, residual head.
Only pos Embedding size changes with context (documented param delta).
"""

from __future__ import annotations

import numpy as np
import torch


class LongContextPolicy(torch.nn.Module):
    def __init__(self, proto, res_cap, *, max_pos: int, handoff: bool = True):
        super().__init__()
        motion = np.asarray(proto, np.float32)
        self.register_buffer("proto", torch.tensor(motion))
        self.n_motion = int(motion.shape[0])
        self.handoff_index = self.n_motion if handoff else None
        self.max_pos = int(max_pos)
        d = 64
        self.in_proj = torch.nn.Linear(39 + 7, d)
        self.pos = torch.nn.Embedding(self.max_pos, d)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True,
            activation="relu",
        )
        self.enc = torch.nn.TransformerEncoder(layer, num_layers=2)
        self.logits = torch.nn.Linear(d, self.n_motion + (1 if handoff else 0))
        self.res = torch.nn.Linear(d, 7)
        torch.nn.init.zeros_(self.res.weight)
        torch.nn.init.zeros_(self.res.bias)
        self.res_cap = float(res_cap)

    def forward(self, obs, prev, pad_mask=None):
        x = torch.cat([obs, prev], dim=-1)
        t = x.shape[-2]
        if t > self.max_pos:
            raise RuntimeError(f"seq len {t} > max_pos {self.max_pos}")
        h = self.in_proj(x) + self.pos(torch.arange(t, device=x.device))
        causal = torch.triu(torch.ones(t, t, device=x.device) * float("-inf"), diagonal=1)
        if x.dim() == 2:
            ctx = self.enc(h.unsqueeze(0), mask=causal)[0]
        else:
            # gradient checkpointing for long sequences
            if t >= 1024 and self.training:
                def _run(h_in, mask, pmask):
                    return self.enc(h_in, mask=mask, src_key_padding_mask=pmask)

                ctx = torch.utils.checkpoint.checkpoint(
                    _run, h, causal, pad_mask, use_reentrant=False
                )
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


def build_long_m111(book: np.ndarray, device, *, rho: float, max_pos: int):
    from training.skill_aware_action_vocab import ResidualBudget

    r = ResidualBudget.from_spec(rho).as_array()
    res_cap = float(np.max(r))
    return LongContextPolicy(book, res_cap, max_pos=max_pos, handoff=True).to(device)


def pos_param_count(max_pos: int, d: int = 64) -> int:
    return int(max_pos) * d
