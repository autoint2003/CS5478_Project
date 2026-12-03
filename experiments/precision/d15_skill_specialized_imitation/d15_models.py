"""D15 model definitions: Arm A (Flat), Arm B (Skill-Conditioned), Arm C (Independent Specialists).

All arms share the exact 2-layer, 4-head, d=64, dim_feedforward=128, ReLU, CTX=160
causal Transformer architecture and frozen M111 codebook at rho=0.45.
No hidden FSM state is passed to any arm; Arm B receives only current skill_id in {0, 1, 2}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d12_full_history_transformer.model import LongContextPolicy
from experiments.precision.d15_skill_specialized_imitation.paths import CTX, RHO, SKILL_NAMES
from models.m111_checkpoint import load_m111_book
from training.skill_aware_action_vocab import ResidualBudget


class SkillConditionedPolicy(LongContextPolicy):
    """Arm B: LongContextPolicy + learned 64-D skill embedding added to input tokens."""

    def __init__(
        self,
        proto,
        res_cap: float,
        *,
        max_pos: int = CTX,
        n_skills: int = len(SKILL_NAMES),
        handoff: bool = True,
    ):
        super().__init__(proto, res_cap, max_pos=max_pos, handoff=handoff)
        self.n_skills = int(n_skills)
        self.skill_emb = torch.nn.Embedding(self.n_skills, 64)

    def forward(self, obs, prev, skill_ids=None, pad_mask=None):
        if skill_ids is None:
            raise RuntimeError("Arm B SkillConditionedPolicy requires skill_ids")
        x = torch.cat([obs, prev], dim=-1)
        t = x.shape[-2]
        if t > self.max_pos:
            raise RuntimeError(f"seq len {t} > max_pos {self.max_pos}")
        pos = self.pos(torch.arange(t, device=x.device))
        sk = self.skill_emb(skill_ids)
        h = self.in_proj(x) + pos + sk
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


def get_res_cap(rho: float = RHO) -> float:
    r = ResidualBudget.from_spec(rho).as_array()
    return float(np.max(r))


def build_arm_model(
    arm: str,
    book: np.ndarray,
    device: torch.device,
    *,
    rho: float = RHO,
    max_pos: int = CTX,
):
    res_cap = get_res_cap(rho)
    if arm in ("A", "C"):
        return LongContextPolicy(book, res_cap, max_pos=max_pos, handoff=True).to(device)
    if arm == "B":
        return SkillConditionedPolicy(
            book, res_cap, max_pos=max_pos, n_skills=len(SKILL_NAMES), handoff=True
        ).to(device)
    raise ValueError(f"unknown arm: {arm}")


def count_params(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    skill_emb = (
        sum(p.numel() for p in model.skill_emb.parameters())
        if hasattr(model, "skill_emb")
        else 0
    )
    return {"total": int(total), "trainable": int(trainable), "skill_emb": int(skill_emb)}


def save_d15_checkpoint(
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


def load_d15_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, np.ndarray, dict[str, Any]]:
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    meta = dict(blob.get("meta") or {})
    arm = str(meta["arm"])
    book, _, _ = load_m111_book()
    model = build_arm_model(arm, book, device, rho=RHO, max_pos=int(blob.get("max_pos", CTX)))
    model.load_state_dict(blob["model"], strict=True)
    if abs(float(model.res_cap) - RHO) > 1e-6:
        raise RuntimeError(f"unexpected res_cap {model.res_cap}")
    model.eval()
    return model, book, meta
