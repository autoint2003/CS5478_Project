"""Part E — Compact outcome model Q_theta(obs, candidate)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUTCOMES = ("airborne_recatch", "stable_recatch", "lift_success", "survival_12s")


class OutcomeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden=(256, 256, 128)):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, len(OUTCOMES))

    def forward(self, x):
        return self.head(self.body(x))  # logits


@dataclass
class Norm:
    mean: np.ndarray
    std: np.ndarray

    def __call__(self, x):
        return ((x - self.mean) / (self.std + 1e-6)).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}

    @staticmethod
    def fit(x: np.ndarray) -> "Norm":
        return Norm(mean=x.mean(0), std=x.std(0).clip(1e-6))

    @staticmethod
    def load(d) -> "Norm":
        return Norm(mean=np.asarray(d["mean"]), std=np.asarray(d["std"]))


class OutcomeModel:
    def __init__(self, in_dim: int, device: str = "cpu"):
        self.device = torch.device(device)
        self.net = OutcomeMLP(in_dim).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.norm: Norm | None = None

    def set_norm(self, norm: Norm):
        self.norm = norm

    def predict_proba(self, obs: np.ndarray) -> np.ndarray:
        x = self.norm(obs) if self.norm is not None else obs
        with torch.no_grad():
            logits = self.net(torch.as_tensor(x, dtype=torch.float32, device=self.device))
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            return torch.sigmoid(logits).cpu().numpy()

    def update_batch(self, x: np.ndarray, y: np.ndarray) -> float:
        self.net.train()
        xn = self.norm(x) if self.norm is not None else x
        xt = torch.as_tensor(xn, dtype=torch.float32, device=self.device)
        yt = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        logits = self.net(xt)
        loss = F.binary_cross_entropy_with_logits(logits, yt)
        # soft monotonicity: encourage nested probs order via pairwise hinge on sigmoid
        p = torch.sigmoid(logits)
        mono = (
            F.relu(p[:, 1] - p[:, 0]).mean()
            + F.relu(p[:, 2] - p[:, 1]).mean()
            + F.relu(p[:, 3] - p[:, 2]).mean()
        )
        loss = loss + 0.05 * mono
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.item())

    def save(self, path):
        in_dim = next(self.net.parameters()).shape[1]
        torch.save({
            "net": self.net.state_dict(),
            "norm": None if self.norm is None else self.norm.state_dict(),
            "in_dim": int(in_dim),
        }, path)

    def load(self, path):
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(blob["net"])
        if blob.get("norm"):
            self.norm = Norm.load(blob["norm"])
