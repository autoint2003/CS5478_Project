"""Part C — D17 Four-Arm Factorial Training & D16 Arm B Reuse Verification.

Arm A: Exact D16 ArmB_SubmodeCond checkpoints (reused, 88,503 params)
Arm B: Arm A + Category 1 enhanced physical observations (91,703 params)
Arm C: Arm A + Category 2 causally latched control references (91,703 params)
Arm D: Arm A + Category 1 + Category 2 (91,703 params)

Matched training hyperparams:
  - CORRECT_DZ_INWARD clean data only (798 train / 176 val CTX=160 windows)
  - Adam lr=3e-4, batch=8, 1600 optimizer updates, seeds 20/21/22
  - Frozen M111 codebook rho=0.45, original token CE + residual MSE loss
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d17_goal_conditioned_feedback.d17_models import (
    build_d17_model,
    count_d17_params,
    load_d17_checkpoint,
    save_d17_checkpoint,
)
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_OBS_BASE,
    D_PHYS,
    D_PREV,
    D_REF,
)
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CKPT_DIR,
    CTX,
    D16_OUT,
    D17_OUT,
    DATASET_DIR,
    RHO,
    SEEDS,
    SUBMODE_NAMES,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, load_m111_book

LR = 3e-4
BATCH = 8
MAX_UPDATES = 1600
SNAPSHOT_UPDATES = (800, 1600)

ARM_LABELS = {
    "A": "ArmA_BaselineD16",
    "B": "ArmB_EnhPhys",
    "C": "ArmC_LatchedRef",
    "D": "ArmD_PhysAndRef",
}


def collate_d17_windows(samples: list[dict[str, Any]], device: torch.device, max_pos: int = CTX):
    length = max(int(s["n_window_steps"]) for s in samples)
    if length > max_pos:
        raise RuntimeError(f"window length {length} > max_pos {max_pos}")
    b = len(samples)
    obs = torch.zeros(b, length, D_OBS_BASE, dtype=torch.float32, device=device)
    prev = torch.zeros(b, length, D_PREV, dtype=torch.float32, device=device)
    enh = torch.zeros(b, length, D_PHYS, dtype=torch.float32, device=device)
    ref = torch.zeros(b, length, D_REF, dtype=torch.float32, device=device)
    tokens = torch.zeros(b, length, dtype=torch.long, device=device)
    residuals = torch.zeros(b, length, 7, dtype=torch.float32, device=device)
    submode_ids = torch.zeros(b, length, dtype=torch.long, device=device)
    mask = torch.zeros(b, length, dtype=torch.bool, device=device)
    for i, s in enumerate(samples):
        n = int(s["n_window_steps"])
        obs[i, :n] = torch.as_tensor(s["observations"], dtype=torch.float32, device=device)
        prev[i, :n] = torch.as_tensor(s["prev_actions"], dtype=torch.float32, device=device)
        enh[i, :n] = torch.as_tensor(s["enh_obs"], dtype=torch.float32, device=device)
        ref[i, :n] = torch.as_tensor(s["ref_obs"], dtype=torch.float32, device=device)
        tokens[i, :n] = torch.as_tensor(s["tokens"], dtype=torch.long, device=device)
        residuals[i, :n] = torch.as_tensor(s["residuals"], dtype=torch.float32, device=device)
        submode_ids[i, :n] = torch.as_tensor(s["submode_ids"], dtype=torch.long, device=device)
        mask[i, :n] = torch.as_tensor(np.asarray(s["loss_mask"], np.bool_), dtype=torch.bool, device=device)
    return obs, prev, enh, ref, tokens, residuals, submode_ids, mask


def forward_d17_arm(model, arm: str, obs, prev, enh, ref, submode_ids):
    if arm == "A":
        return model(obs, prev, submode_ids=submode_ids)
    return model(obs, prev, submode_ids=submode_ids, enh_obs=enh, ref_obs=ref)


def compute_loss(model, arm: str, obs, prev, enh, ref, tokens, residuals, submode_ids, mask):
    logits, pred_res, _ = forward_d17_arm(model, arm, obs, prev, enh, ref, submode_ids)
    if logits.shape[-1] != LOGIT_K:
        raise RuntimeError(f"unexpected logit dim {logits.shape[-1]}")
    active = mask
    tok_loss = F.cross_entropy(logits[active], tokens[active])
    motion = active & (tokens != HANDOFF)
    if bool(motion.any()):
        res_loss = ((pred_res[motion] - residuals[motion]) ** 2).mean()
    else:
        res_loss = pred_res.new_zeros(())
    loss = tok_loss + res_loss
    return loss, float(tok_loss.detach()), float(res_loss.detach()), int(active.sum().item())


@torch.no_grad()
def eval_val_curve(
    model,
    arm: str,
    val_samples: list[dict[str, Any]],
    device: torch.device,
    batch: int = 8,
) -> dict[str, Any]:
    model.eval()
    tot_ce = 0.0
    tot_res = 0.0
    tot_active = 0
    tot_motion = 0
    correct_motion = 0
    per_submode = {sm: [0, 0] for sm in SUBMODE_NAMES}

    for start in range(0, len(val_samples), batch):
        chunk = val_samples[start : start + batch]
        obs, prev, enh, ref, tokens, residuals, submode_ids, mask = collate_d17_windows(chunk, device, max_pos=CTX)
        logits, pred_res, _ = forward_d17_arm(model, arm, obs, prev, enh, ref, submode_ids)

        active = mask
        n_act = int(active.sum().item())
        if n_act > 0:
            tot_ce += float(F.cross_entropy(logits[active], tokens[active], reduction="sum").item())
            tot_active += n_act

        motion = active & (tokens != HANDOFF)
        n_mot = int(motion.sum().item())
        if n_mot > 0:
            tot_res += float(((pred_res[motion] - residuals[motion]) ** 2).mean(dim=-1).sum().item())
            lg = logits.clone()
            lg[..., HANDOFF] = float("-inf")
            pred_tok = torch.argmax(lg, dim=-1)
            t_true = tokens[motion]
            t_pred = pred_tok[motion]
            sm_m = submode_ids[motion]
            correct_motion += int((t_pred == t_true).sum().item())
            tot_motion += n_mot
            for sid, sm_name in enumerate(SUBMODE_NAMES):
                sel = sm_m == sid
                if bool(sel.any()):
                    per_submode[sm_name][0] += int((t_pred[sel] == t_true[sel]).sum().item())
                    per_submode[sm_name][1] += int(sel.sum().item())

    return {
        "val_ce": float(tot_ce / max(1, tot_active)),
        "val_resid_mse": float(tot_res / max(1, tot_motion)),
        "val_motion_acc_masked": float(correct_motion / max(1, tot_motion)),
        "n_val_motion_steps": int(tot_motion),
        "per_submode_acc_masked": {
            sm: float(v[0] / v[1]) if v[1] > 0 else None for sm, v in per_submode.items()
        },
    }


def verify_and_collect_arm_a(
    val_samples: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    d16_manifest = json.loads((D16_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    runs = []
    for seed in SEEDS:
        d16_run = next(r for r in d16_manifest["runs"] if r["arm"] == "B" and int(r["seed"]) == seed)
        ckpt_1600 = Path(d16_run["snapshots"]["1600"])
        ckpt_0800 = Path(d16_run["snapshots"]["800"])
        assert ckpt_1600.is_file() and ckpt_0800.is_file()

        model, _book, _meta = load_d17_checkpoint(ckpt_1600, device, arm_override="A")
        pcounts = count_d17_params(model)
        val_1600 = eval_val_curve(model, "A", val_samples, device)
        assert abs(val_1600["val_motion_acc_masked"] - float(d16_run["final_eval"]["val_motion_acc_masked"])) < 1e-4
        del model

        model8, _book, _meta = load_d17_checkpoint(ckpt_0800, device, arm_override="A")
        val_0800 = eval_val_curve(model8, "A", val_samples, device)
        del model8

        runs.append(
            {
                "arm": "A",
                "label": ARM_LABELS["A"],
                "reused_from_d16": True,
                "d16_source_label": "ArmB_SubmodeCond",
                "seed": seed,
                "n_params": pcounts,
                "snapshots": {
                    "800": str(ckpt_0800).replace("\\", "/"),
                    "1600": str(ckpt_1600).replace("\\", "/"),
                },
                "upd_0800_eval": {**val_0800, "update": 800},
                "final_eval": {**val_1600, "update": 1600},
            }
        )
        print(
            f"  [Arm A verified reuse seed={seed}] params={pcounts['total']} "
            f"upd=1600 acc={val_1600['val_motion_acc_masked']:.4f} ce={val_1600['val_ce']:.4f}",
            flush=True,
        )
    return runs


def train_single_run(
    *,
    arm: str,
    label: str,
    seed: int,
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
    max_updates: int = MAX_UPDATES,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = build_d17_model(arm, book, device, rho=RHO, max_pos=CTX)
    pcounts = count_d17_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)

    ckpt_dir = CKPT_DIR / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    n_train = len(train_samples)
    order = rng.permutation(n_train)
    cursor = 0
    supervised_tokens = 0
    snapshots: dict[str, str] = {}
    evals: dict[int, dict[str, Any]] = {}
    t0 = time.time()

    for upd in range(1, max_updates + 1):
        model.train()
        batch_samples = []
        for _ in range(BATCH):
            if cursor >= n_train:
                order = rng.permutation(n_train)
                cursor = 0
            batch_samples.append(train_samples[int(order[cursor])])
            cursor += 1

        obs, prev, enh, ref, tokens, residuals, submode_ids, mask = collate_d17_windows(
            batch_samples, device, max_pos=CTX
        )
        opt.zero_grad(set_to_none=True)
        loss, _ce, _res, n_sup = compute_loss(
            model, arm, obs, prev, enh, ref, tokens, residuals, submode_ids, mask
        )
        loss.backward()
        opt.step()
        supervised_tokens += n_sup

        if upd in SNAPSHOT_UPDATES:
            val_m = eval_val_curve(model, arm, val_samples, device, batch=8)
            evals[upd] = {**val_m, "update": upd}
            ckpt_p = ckpt_dir / f"{label}_upd_{upd:04d}.pt"
            save_d17_checkpoint(
                ckpt_p,
                model,
                book,
                meta={
                    "experiment": "D17",
                    "arm": arm,
                    "label": label,
                    "seed": seed,
                    "update": upd,
                    "lr": LR,
                    "batch": BATCH,
                    "ctx": CTX,
                    "rho": RHO,
                    "d_phys": D_PHYS,
                    "d_ref": D_REF,
                    "n_params": pcounts,
                    "val_motion_acc_masked": val_m["val_motion_acc_masked"],
                    "val_ce": val_m["val_ce"],
                },
            )
            snapshots[str(upd)] = str(ckpt_p).replace("\\", "/")
            if upd in (800, 1600):
                print(
                    f"  [{label} seed={seed}] upd={upd:4d} acc={val_m['val_motion_acc_masked']:.4f} "
                    f"ce={val_m['val_ce']:.4f} res={val_m['val_resid_mse']:.5f}",
                    flush=True,
                )

    return {
        "arm": arm,
        "label": label,
        "reused_from_d16": False,
        "seed": seed,
        "n_params": pcounts,
        "n_train_windows": n_train,
        "n_val_windows": len(val_samples),
        "max_updates": max_updates,
        "supervised_tokens_total": int(supervised_tokens),
        "elapsed_sec": float(time.time() - t0),
        "snapshots": snapshots,
        "upd_0800_eval": evals[800],
        "final_eval": evals[1600],
    }


def run_part_c(arms: tuple[str, ...] = ("A", "B", "C", "D")) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Part C] training on device={device}", flush=True)
    bundle = torch.load(DATASET_DIR / "d17_dz_inward_ctx160.pt", weights_only=False)
    train_samples = bundle["windows"]["train"]
    val_samples = bundle["windows"]["val"]
    book, _, _ = load_m111_book()

    runs: list[dict[str, Any]] = []
    if "A" in arms:
        runs.extend(verify_and_collect_arm_a(val_samples, device))

    for arm in ("B", "C", "D"):
        if arm not in arms:
            continue
        for seed in SEEDS:
            runs.append(
                train_single_run(
                    arm=arm,
                    label=ARM_LABELS[arm],
                    seed=seed,
                    train_samples=train_samples,
                    val_samples=val_samples,
                    book=book,
                    device=device,
                )
            )

    manifest = {
        "experiment": "D17",
        "ctx": CTX,
        "rho": RHO,
        "lr": LR,
        "batch": BATCH,
        "max_updates": MAX_UPDATES,
        "seeds": list(SEEDS),
        "arm_labels": ARM_LABELS,
        "runs": runs,
    }
    D17_OUT.mkdir(parents=True, exist_ok=True)
    (D17_OUT / "CHECKPOINT_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_part_c()
