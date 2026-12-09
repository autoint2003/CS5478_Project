"""Standard SAC (twin Q, auto entropy) — residual continuous control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=(256, 256)):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        layers = []
        d = obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.mu = nn.Linear(d, act_dim)
        self.log_std = nn.Linear(d, act_dim)

    def forward(self, obs):
        h = self.body(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample(self, obs):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        dist = Normal(mu, std)
        x = dist.rsample()
        a = torch.tanh(x)
        # tanh correction
        logp = dist.log_prob(x) - torch.log(1 - a.pow(2) + 1e-6)
        logp = logp.sum(-1, keepdim=True)
        return a, logp, torch.tanh(mu)


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.q1 = MLP(obs_dim + act_dim, 1, hidden)
        self.q2 = MLP(obs_dim + act_dim, 1, hidden)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


@dataclass
class SACConfig:
    obs_dim: int = 48
    act_dim: int = 7
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    actor_lr: float | None = None  # default → lr
    critic_lr: float | None = None  # default → lr
    batch_size: int = 256
    buffer_size: int = 200_000
    start_steps: int = 1_000
    updates_per_step: int = 1
    target_entropy: float | None = None  # default -act_dim
    freeze_obs_norm: bool = False
    anchor_coef: float = 0.0  # optional consistency vs frozen actor on anchor batch


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.nobs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros((size, act_dim), np.float32)
        self.rew = np.zeros((size, 1), np.float32)
        self.done = np.zeros((size, 1), np.float32)
        self.size = size
        self.ptr = 0
        self.n = 0

    def add(self, o, a, r, no, d):
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.nobs[self.ptr] = no
        self.done[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch, rng: np.random.Generator):
        idx = rng.integers(0, self.n, size=batch)
        return (
            self.obs[idx], self.act[idx], self.rew[idx], self.nobs[idx], self.done[idx],
        )


class RunningNorm:
    def __init__(self, dim):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64).reshape(-1, x.shape[-1])
        for row in x:
            self.count += 1
            delta = row - self.mean
            self.mean += delta / self.count
            self.var += delta * (row - self.mean)

    def __call__(self, x, update=False):
        if update:
            self.update(x)
        std = np.sqrt(self.var / self.count) + 1e-6
        return ((x - self.mean) / std).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d):
        self.mean = np.asarray(d["mean"], np.float64)
        self.var = np.asarray(d["var"], np.float64)
        self.count = float(d["count"])


class SACAgent:
    def __init__(self, cfg: SACConfig, device: str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.actor = Actor(cfg.obs_dim, cfg.act_dim).to(self.device)
        self.critic = Critic(cfg.obs_dim, cfg.act_dim).to(self.device)
        self.critic_t = Critic(cfg.obs_dim, cfg.act_dim).to(self.device)
        self.critic_t.load_state_dict(self.critic.state_dict())
        alr = float(cfg.actor_lr if cfg.actor_lr is not None else cfg.lr)
        clr = float(cfg.critic_lr if cfg.critic_lr is not None else cfg.lr)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=alr)
        self.q_opt = torch.optim.Adam(self.critic.parameters(), lr=clr)
        te = -float(cfg.act_dim) if cfg.target_entropy is None else float(cfg.target_entropy)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)
        self.target_entropy = te
        self.buf = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.buffer_size)
        self.obs_norm = RunningNorm(cfg.obs_dim)
        self.rng = np.random.default_rng(0)
        self.train_steps = 0
        self.env_steps = 0
        self.freeze_obs_norm = bool(cfg.freeze_obs_norm)
        self.anchor_actor = None  # optional frozen actor for consistency
        self.anchor_obs = None  # (N, obs_dim) raw obs for anchor

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, obs, *, deterministic=False, update_norm=False):
        do_update = bool(update_norm) and not self.freeze_obs_norm
        o = self.obs_norm(obs, update=do_update)
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            if deterministic:
                mu, _ = self.actor.forward(t)
                a = torch.tanh(mu)
            else:
                a, _, _ = self.actor.sample(t)
        return a.cpu().numpy()[0].astype(np.float32)

    def update(self) -> dict[str, float]:
        if self.buf.n < self.cfg.batch_size:
            return {}
        o, a, r, no, d = self.buf.sample(self.cfg.batch_size, self.rng)
        o = self.obs_norm(o)
        no = self.obs_norm(no)
        o_t = torch.as_tensor(o, device=self.device)
        a_t = torch.as_tensor(a, device=self.device)
        r_t = torch.as_tensor(r, device=self.device)
        no_t = torch.as_tensor(no, device=self.device)
        d_t = torch.as_tensor(d, device=self.device)

        with torch.no_grad():
            na, logp, _ = self.actor.sample(no_t)
            q1t, q2t = self.critic_t(no_t, na)
            qt = torch.min(q1t, q2t) - self.alpha.detach() * logp
            backup = r_t + self.cfg.gamma * (1.0 - d_t) * qt

        q1, q2 = self.critic(o_t, a_t)
        td1 = (q1 - backup).detach()
        td2 = (q2 - backup).detach()
        q_loss = F.mse_loss(q1, backup) + F.mse_loss(q2, backup)
        self.q_opt.zero_grad()
        q_loss.backward()
        q_grad = float(torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1e9).item())
        self.q_opt.step()

        na, logp, _ = self.actor.sample(o_t)
        q1p, q2p = self.critic(o_t, na)
        qpi = torch.min(q1p, q2p)
        pi_loss = (self.alpha.detach() * logp - qpi).mean()
        anchor_loss_v = 0.0
        if self.cfg.anchor_coef > 0 and self.anchor_actor is not None and self.anchor_obs is not None:
            idx = self.rng.integers(0, len(self.anchor_obs), size=min(64, len(self.anchor_obs)))
            ao = self.obs_norm(self.anchor_obs[idx])
            ao_t = torch.as_tensor(ao, device=self.device)
            mu, _ = self.actor.forward(ao_t)
            with torch.no_grad():
                mu_ref, _ = self.anchor_actor.forward(ao_t)
            anchor_term = F.mse_loss(torch.tanh(mu), torch.tanh(mu_ref))
            pi_loss = pi_loss + float(self.cfg.anchor_coef) * anchor_term
            anchor_loss_v = float(anchor_term.item())
        self.pi_opt.zero_grad()
        pi_loss.backward()
        pi_grad = float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1e9).item())
        self.pi_opt.step()

        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.data.mul_(1 - self.cfg.tau)
                pt.data.add_(self.cfg.tau * p.data)

        self.train_steps += 1
        return {
            "q_loss": float(q_loss.item()),
            "pi_loss": float(pi_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(torch.min(q1, q2).mean().item()),
            "q_std": float(torch.min(q1, q2).std().item()),
            "td_abs_mean": float(0.5 * (td1.abs().mean() + td2.abs().mean()).item()),
            "pi_grad_norm": pi_grad,
            "q_grad_norm": q_grad,
            "anchor_loss": anchor_loss_v,
            "buffer_n": int(self.buf.n),
        }

    def save(self, path, *, full: bool = False, include_replay: bool = False):
        blob = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_t": self.critic_t.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "obs_norm": self.obs_norm.state_dict(),
            "cfg": self.cfg.__dict__,
            "train_steps": int(self.train_steps),
            "env_steps": int(self.env_steps),
            "freeze_obs_norm": bool(self.freeze_obs_norm),
            "rng_state": self.rng.bit_generator.state,
        }
        if full:
            blob["pi_opt"] = self.pi_opt.state_dict()
            blob["q_opt"] = self.q_opt.state_dict()
            blob["alpha_opt"] = self.alpha_opt.state_dict()
        if include_replay:
            n = int(self.buf.n)
            blob["replay"] = {
                "obs": self.buf.obs[:n].copy(),
                "nobs": self.buf.nobs[:n].copy(),
                "act": self.buf.act[:n].copy(),
                "rew": self.buf.rew[:n].copy(),
                "done": self.buf.done[:n].copy(),
                "ptr": int(self.buf.ptr),
                "n": n,
                "size": int(self.buf.size),
            }
        torch.save(blob, path)

    def load(self, path, *, load_optim: bool = True, load_replay: bool = True):
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(blob["actor"])
        self.critic.load_state_dict(blob["critic"])
        self.critic_t.load_state_dict(blob["critic_t"])
        self.log_alpha = blob["log_alpha"].to(self.device).clone().detach().requires_grad_(True)
        alr = float(self.cfg.actor_lr if self.cfg.actor_lr is not None else self.cfg.lr)
        clr = float(self.cfg.critic_lr if self.cfg.critic_lr is not None else self.cfg.lr)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=alr)
        self.q_opt = torch.optim.Adam(self.critic.parameters(), lr=clr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.cfg.lr)
        self.obs_norm.load_state_dict(blob["obs_norm"])
        if load_optim and blob.get("pi_opt") is not None:
            self.pi_opt.load_state_dict(blob["pi_opt"])
            self.q_opt.load_state_dict(blob["q_opt"])
            self.alpha_opt.load_state_dict(blob["alpha_opt"])
        if load_replay and blob.get("replay") is not None:
            rp = blob["replay"]
            n = int(rp["n"])
            self.buf = ReplayBuffer(self.cfg.obs_dim, self.cfg.act_dim, int(rp.get("size", self.cfg.buffer_size)))
            self.buf.obs[:n] = rp["obs"]
            self.buf.nobs[:n] = rp["nobs"]
            self.buf.act[:n] = rp["act"]
            self.buf.rew[:n] = rp["rew"]
            self.buf.done[:n] = rp["done"]
            self.buf.ptr = int(rp.get("ptr", n % self.buf.size))
            self.buf.n = n
        self.train_steps = int(blob.get("train_steps") or 0)
        self.env_steps = int(blob.get("env_steps") or 0)
        if "freeze_obs_norm" in blob:
            self.freeze_obs_norm = bool(blob["freeze_obs_norm"])
        if blob.get("rng_state") is not None:
            try:
                self.rng.bit_generator.state = blob["rng_state"]
            except Exception:
                pass
        return blob

    def load_replay_arrays(self, obs, act, rew, nobs, done):
        n = len(obs)
        size = max(self.cfg.buffer_size, n)
        self.buf = ReplayBuffer(self.cfg.obs_dim, self.cfg.act_dim, size)
        self.buf.obs[:n] = np.asarray(obs, np.float32)
        self.buf.act[:n] = np.asarray(act, np.float32)
        self.buf.rew[:n] = np.asarray(rew, np.float32).reshape(-1, 1)
        self.buf.nobs[:n] = np.asarray(nobs, np.float32)
        self.buf.done[:n] = np.asarray(done, np.float32).reshape(-1, 1)
        self.buf.n = n
        self.buf.ptr = n % self.buf.size
