"""Frozen M111 encode/decode with optional diagnostic residual-radius override.

Prototypes remain fixed. Changing rho here is a counterfactual encoder budget,
not a change to the trained actor or on-disk codebook.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.paths import (
    M111_META,
    M111_PROTOS,
    RHO_BASELINE,
)
from models.m111_checkpoint import MOTION_K, decode_m111_action, load_m111_book
from training.skill_aware_action_vocab import (
    ACT_DIMS,
    DEFAULT_WEIGHTS,
    ResidualBudget,
    oracle_reconstruct,
)


@dataclass
class M111Codec:
    book: np.ndarray
    rho: np.ndarray
    weights: np.ndarray
    meta_path: str
    cand_id: str | None
    rho_label: float

    @classmethod
    def load(cls, rho: float | None = None) -> "M111Codec":
        book, rho_spec, cb = load_m111_book(M111_META)
        rho_arr = ResidualBudget.from_spec(rho_spec).as_array().astype(np.float64)
        if book.shape != (MOTION_K, 7):
            raise RuntimeError(f"unexpected M111 book {book.shape}")
        disk = np.load(M111_PROTOS)
        if disk.shape != book.shape or not np.allclose(disk, book):
            raise RuntimeError("M111 prototypes.npy disagrees with load_m111_book")
        if not np.allclose(rho_arr, RHO_BASELINE):
            raise RuntimeError(f"frozen meta rho expected {RHO_BASELINE}, got {rho_arr}")
        use = float(RHO_BASELINE if rho is None else rho)
        return cls(
            book=np.asarray(book, np.float32),
            rho=np.full(7, use, dtype=np.float32),
            weights=np.asarray(DEFAULT_WEIGHTS, np.float64),
            meta_path=str(M111_META).replace("\\", "/"),
            cand_id=str((cb.meta or {}).get("cand_id") or ""),
            rho_label=use,
        )

    def with_rho(self, rho: float) -> "M111Codec":
        return M111Codec(
            book=self.book,
            rho=np.full(7, float(rho), dtype=np.float32),
            weights=self.weights,
            meta_path=self.meta_path,
            cand_id=self.cand_id,
            rho_label=float(rho),
        )

    def encode_decode(self, action: np.ndarray) -> dict:
        a = np.asarray(action, np.float32).reshape(7)
        recon, info = oracle_reconstruct(self.book, a, self.rho, w=self.weights)
        err = recon - a
        beyond = np.maximum(np.abs(info["raw_residual"]) - self.rho, 0.0)
        return {
            "token": int(info["token"]),
            "residual": np.asarray(info["residual"], np.float32),
            "raw_residual": np.asarray(info["raw_residual"], np.float32),
            "recon": np.asarray(recon, np.float32),
            "err": err.astype(np.float32),
            "abs_err": np.abs(err).astype(np.float32),
            "linf": float(np.max(np.abs(err))),
            "wlinf": float(info["recon_wlinf"]),
            "l2": float(np.linalg.norm(err)),
            "outside_all_balls": bool(np.any(beyond > 1e-8)),
            "saturated_dims": list(info["saturated_dims"]),
            "beyond": beyond.astype(np.float32),
        }

    def decode(self, token: int, residual: np.ndarray) -> np.ndarray:
        return decode_m111_action(self.book, int(token), residual, rho=self.rho)


def dim_names() -> tuple[str, ...]:
    return tuple(ACT_DIMS)
