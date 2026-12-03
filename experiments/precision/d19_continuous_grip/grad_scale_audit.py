"""Training-only gradient-scale audit used to justify the fixed W_GRIP (no validation data, no success metrics).

For a fixed set of clean TRAIN minibatches, measures the L2 norm of the gradient of each loss term w.r.t. the shared
trunk parameters (in_proj, pos, submode_emb, encoder) for Arm-B-style model at (i) random init and (ii) the Stage-0
(1600-update) checkpoint. Results are merged into d19_results.json["part_c"]["grad_scale_audit"].
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d19_continuous_grip.models_d19 import build_d19_model, load_d19_checkpoint
from experiments.precision.d19_continuous_grip.part_c_train import (
    BATCH,
    W_GRIP,
    collate_d19_windows,
)
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D18_DATASET_DIR,
    D19_ARM_LABELS,
    D19_CKPT_DIR,
    D19_OUT,
    RHO,
)
from models.m111_checkpoint import HANDOFF, load_m111_book

N_BATCHES = 24
AUDIT_SEED = 20


def _trunk_params(model):
    names = ("in_proj", "pos", "submode_emb", "enc")
    return [p for n, p in model.named_parameters() if n.split(".")[0] in names]


def _gnorm(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((g ** 2).sum() for g in gs if g is not None)))


def _audit(model, batches, device):
    model.train()
    params = _trunk_params(model)
    acc = {"ce": [], "res_a0_5_mse": [], "grip_mse_w1": []}
    for b in batches:
        obs, prev, enh, ref, tokens, residuals, raw_a6, sub, mask = collate_d19_windows(b, device)
        out = model(obs, prev, sub, enh, ref)
        motion = mask & (tokens != HANDOFF)
        ce = F.cross_entropy(out["logits"][mask], tokens[mask])
        res = ((out["res"][motion, :6] - residuals[motion, :6]) ** 2).mean()
        grip = ((out["grip_raw"][motion] - raw_a6[motion]) ** 2).mean()
        acc["ce"].append(_gnorm(ce, params))
        acc["res_a0_5_mse"].append(_gnorm(res, params))
        acc["grip_mse_w1"].append(_gnorm(grip, params))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main() -> None:
    device = torch.device("cpu")
    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    train_w = clean_b["windows"]["train"]
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)

    rng = np.random.default_rng(AUDIT_SEED)
    batches = [[train_w[int(i)] for i in rng.integers(0, len(train_w), BATCH)] for _ in range(N_BATCHES)]

    torch.manual_seed(AUDIT_SEED)
    m_init = build_d19_model("B", book, device, rho=RHO, max_pos=CTX)
    out = {"n_batches": N_BATCHES, "batch": BATCH, "seed": AUDIT_SEED, "data": "clean TRAIN windows only"}
    out["init"] = _audit(m_init, batches, device)

    ck = D19_CKPT_DIR / f"seed_{AUDIT_SEED}" / f"{D19_ARM_LABELS['B']}_stage0_upd1600.pt"
    m_mid, _, _ = load_d19_checkpoint(ck, device=device, arm_override="B")
    out["stage0_upd1600"] = _audit(m_mid, batches, device)

    for k in ("init", "stage0_upd1600"):
        out[k]["grip_over_ce_at_w1"] = out[k]["grip_mse_w1"] / out[k]["ce"]
        out[k]["grip_over_ce_at_w_grip"] = W_GRIP * out[k]["grip_mse_w1"] / out[k]["ce"]
        out[k]["res_over_ce"] = out[k]["res_a0_5_mse"] / out[k]["ce"]
    out["w_grip"] = W_GRIP

    res_p = D19_OUT / "d19_results.json"
    blob = json.loads(res_p.read_text(encoding="utf-8"))
    blob["part_c"]["grad_scale_audit"] = out
    res_p.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
