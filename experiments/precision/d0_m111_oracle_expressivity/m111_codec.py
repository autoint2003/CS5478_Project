"""Frozen M111 encode/decode. Never regenerates the codebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.precision.d0_m111_oracle_expressivity.paths import M111_META, M111_PROTOS, RHO
from models.m111_checkpoint import MOTION_K, decode_m111_action, load_m111_book
from training.skill_aware_action_vocab import (
    ACT_DIMS,
    DEFAULT_WEIGHTS,
    ResidualBudget,
    nearest_proto,
    oracle_reconstruct,
)


@dataclass
class M111Codec:
    book: np.ndarray
    rho: np.ndarray
    weights: np.ndarray
    meta_path: str
    cand_id: str | None

    @classmethod
    def load(cls) -> "M111Codec":
        book, rho, cb = load_m111_book(M111_META)
        rho_arr = ResidualBudget.from_spec(rho).as_array().astype(np.float64)
        if book.shape != (MOTION_K, 7):
            raise RuntimeError(f"unexpected M111 book {book.shape}")
        # Integrity: on-disk npy matches meta path
        disk = np.load(M111_PROTOS)
        if disk.shape != book.shape or not np.allclose(disk, book):
            raise RuntimeError("M111 prototypes.npy disagrees with load_m111_book")
        if float(np.max(np.abs(rho_arr - RHO))) > 1e-12:
            # Allow vector rho; require all entries equal RHO for this lineage.
            if not np.allclose(rho_arr, RHO):
                raise RuntimeError(f"expected rho={RHO}, got {rho_arr.tolist()}")
        return cls(
            book=np.asarray(book, np.float32),
            rho=rho_arr.astype(np.float32),
            weights=np.asarray(DEFAULT_WEIGHTS, np.float64),
            meta_path=str(M111_META).replace("\\", "/"),
            cand_id=str((cb.meta or {}).get("cand_id") or ""),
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

    def any_ball_contains(self, action: np.ndarray) -> bool:
        """True iff some prototype covers action under per-dim residual budget."""
        a = np.asarray(action, np.float64).reshape(7)
        return bool(np.any(np.all(np.abs(self.book.astype(np.float64) - a) <= self.rho + 1e-8, axis=1)))


def dim_names() -> tuple[str, ...]:
    return tuple(ACT_DIMS)
