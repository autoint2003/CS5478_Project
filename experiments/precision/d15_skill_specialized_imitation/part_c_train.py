"""Part C — Train Arms A (Flat), B (Skill-Conditioned), and C (Independent Specialists).

Matched across seeds (20, 21, 22), Adam lr=3e-4, batch=8, CTX=160, rho=0.45,
2-layer 4-head d=64 causal Transformer, exact per-active-token CE + MSE loss.

Saves snapshots at updates (200, 400, 800, 1600) so we can evaluate both:
  1. Matched optimizer budget (800 = D12 budget; 1600 = 2x converged budget)
  2. Specialist-specific convergence dynamics on smaller skills without val leakage.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d15_skill_specialized_imitation.io_util import write_json
from experiments.precision.d15_skill_specialized_imitation.d15_models import (
    build_arm_model,
    count_params,
    save_d15_checkpoint,
)
from experiments.precision.d15_skill_specialized_imitation.paths import (
    CTX,
    OUT,
    RHO,
    SEEDS,
    SKILL_NAMES,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, load_m111_book

LR = 3e-4
BATCH = 8
MAX_UPDATES = 1600
SNAPSHOT_UPDATES = (200, 400, 800, 1600)
LOG_UPDATES = (50, 100, 200, 400, 600, 800, 1000, 1200, 1400, 1600)


def collate_windows(samples: list[dict[str, Any]], device: torch.device, max_pos: int = CTX):
    length = max(int(s["n_window_steps"]) for s in samples)
    if length > max_pos:
        raise RuntimeError(f"window length {length} > max_pos {max_pos}")
    b = len(samples)
    obs = torch.zeros(b, length, 39, dtype=torch.float32, device=device)
    prev = torch.zeros(b, length, 7, dtype=torch.float32, device=device)
    tokens = torch.zeros(b, length, dtype=torch.long, device=device)
    residuals = torch.zeros(b, length, 7, dtype=torch.float32, device=device)
    skill_ids = torch.zeros(b, length, dtype=torch.long, device=device)
    mask = torch.zeros(b, length, dtype=torch.bool, device=device)
    for i, s in enumerate(samples):
        n = int(s["n_window_steps"])
        obs[i, :n] = torch.as_tensor(s["observations"], dtype=torch.float32, device=device)
        prev[i, :n] = torch.as_tensor(s["prev_actions"], dtype=torch.float32, device=device)
        tokens[i, :n] = torch.as_tensor(s["tokens"], dtype=torch.long, device=device)
        residuals[i, :n] = torch.as_tensor(s["residuals"], dtype=torch.float32, device=device)
        skill_ids[i, :n] = torch.as_tensor(s["skill_ids"], dtype=torch.long, device=device)
        mask[i, :n] = torch.as_tensor(np.asarray(s["loss_mask"], np.bool_), dtype=torch.bool, device=device)
    return obs, prev, tokens, residuals, skill_ids, mask


def compute_loss(model, arm: str, obs, prev, tokens, residuals, skill_ids, mask):
    if arm == "B":
        logits, pred_res, _ = model(obs, prev, skill_ids=skill_ids)
    else:
        logits, pred_res, _ = model(obs, prev)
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
    correct_motion_masked = 0
    per_skill = {sk: [0, 0] for sk in SKILL_NAMES}  # [correct, total] on motion steps (HANDOFF masked)

    for start in range(0, len(val_samples), batch):
        chunk = val_samples[start : start + batch]
        obs, prev, tokens, residuals, skill_ids, mask = collate_windows(chunk, device, max_pos=CTX)
        if arm == "B":
            logits, pred_res, _ = model(obs, prev, skill_ids=skill_ids)
        else:
            logits, pred_res, _ = model(obs, prev)

        active = mask
        n_act = int(active.sum().item())
        if n_act > 0:
            tot_ce += float(F.cross_entropy(logits[active], tokens[active], reduction="sum").item())
            tot_active += n_act

        motion = active & (tokens != HANDOFF)
        n_mot = int(motion.sum().item())
        if n_mot > 0:
            tot_res += float(((pred_res[motion] - residuals[motion]) ** 2).mean(dim=-1).sum().item())
            logits_m = logits.clone()
            logits_m[..., HANDOFF] = float("-inf")
            pred_tok = torch.argmax(logits_m, dim=-1)
            t_true = tokens[motion]
            t_pred = pred_tok[motion]
            sk_m = skill_ids[motion]
            correct_motion_masked += int((t_pred == t_true).sum().item())
            tot_motion += n_mot
            for sid, sk_name in enumerate(SKILL_NAMES):
                sel = sk_m == sid
                if bool(sel.any()):
                    per_skill[sk_name][0] += int((t_pred[sel] == t_true[sel]).sum().item())
                    per_skill[sk_name][1] += int(sel.sum().item())

    return {
        "val_ce": float(tot_ce / max(1, tot_active)),
        "val_resid_mse": float(tot_res / max(1, tot_motion)),
        "val_motion_acc_masked": float(correct_motion_masked / max(1, tot_motion)),
        "n_val_motion_steps": int(tot_motion),
        "per_skill_motion_acc_masked": {
            sk: float(v[0] / v[1]) if v[1] > 0 else None for sk, v in per_skill.items()
        },
    }


def train_single_run(
    *,
    arm: str,
    label: str,
    skill_target: str | None,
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

    model = build_arm_model(arm, book, device, rho=RHO, max_pos=CTX)
    pcounts = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)

    ckpt_dir = OUT / "checkpoints" / f"seed_{seed}" / label
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pre-build shuffled infinite batch stream cleanly epoch by epoch
    n_train = len(train_samples)
    order = rng.permutation(n_train)
    cursor = 0
    epochs_done = 0

    n_updates = 0
    supervised_tokens = 0
    supervised_motion_tokens = 0
    running_loss = 0.0
    running_tok = 0.0
    running_res = 0.0
    running_steps = 0
    history = []
    snapshots: dict[str, str] = {}
    t0 = time.time()

    while n_updates < max_updates:
        model.train()
        if cursor + BATCH <= n_train:
            idxs = order[cursor : cursor + BATCH]
            cursor += BATCH
        else:
            tail = order[cursor:]
            epochs_done += 1
            order = rng.permutation(n_train)
            need = BATCH - len(tail)
            # Handle tiny train sets cleanly even if n_train < BATCH (though min n_train here is 32)
            head = order[:need]
            idxs = np.concatenate([tail, head])
            cursor = need

        chunk = [train_samples[int(i)] for i in idxs]
        obs, prev, tokens, residuals, skill_ids, mask = collate_windows(chunk, device, max_pos=CTX)

        opt.zero_grad(set_to_none=True)
        loss, tok_l, res_l, n_act = compute_loss(model, arm, obs, prev, tokens, residuals, skill_ids, mask)
        loss.backward()
        opt.step()

        if abs(float(model.res_cap) - RHO) > 1e-6:
            raise RuntimeError(f"res_cap drifted: {model.res_cap}")

        n_updates += 1
        supervised_tokens += n_act
        supervised_motion_tokens += int((mask & (tokens != HANDOFF)).sum().item())
        running_loss += float(loss.detach())
        running_tok += tok_l
        running_res += res_l
        running_steps += 1

        if n_updates in LOG_UPDATES or n_updates in SNAPSHOT_UPDATES:
            val_m = eval_val_curve(model, arm, val_samples, device, batch=8)
            row = {
                "update": n_updates,
                "epochs_approx": float(n_updates * BATCH / n_train),
                "supervised_tokens": supervised_tokens,
                "train_loss_recent": running_loss / max(1, running_steps),
                "train_ce_recent": running_tok / max(1, running_steps),
                "train_res_mse_recent": running_res / max(1, running_steps),
                **val_m,
            }
            history.append(row)
            running_loss = running_tok = running_res = 0.0
            running_steps = 0
            print(
                f"  [seed={seed}] {label:<26} upd={n_updates:4d} "
                f"tr_loss={row['train_loss_recent']:.4f} val_ce={row['val_ce']:.4f} "
                f"val_acc={row['val_motion_acc_masked']:.4f} val_res={row['val_resid_mse']:.5f}",
                flush=True,
            )

        if n_updates in SNAPSHOT_UPDATES:
            snap_path = ckpt_dir / f"checkpoint_upd_{n_updates:04d}.pt"
            meta = {
                "arm": arm,
                "label": label,
                "skill_target": skill_target,
                "seed": seed,
                "update": n_updates,
                "epochs_approx": float(n_updates * BATCH / n_train),
                "supervised_tokens": supervised_tokens,
                "supervised_motion_tokens": supervised_motion_tokens,
                "n_params": pcounts,
                "rho": RHO,
                "ctx": CTX,
                "lr": LR,
                "batch": BATCH,
            }
            save_d15_checkpoint(snap_path, model, book, meta=meta)
            snapshots[str(n_updates)] = str(snap_path).replace("\\", "/")

    elapsed = time.time() - t0
    summary = {
        "arm": arm,
        "label": label,
        "skill_target": skill_target,
        "seed": seed,
        "n_params": pcounts,
        "n_train_windows": n_train,
        "n_val_windows": len(val_samples),
        "max_updates": max_updates,
        "epochs_approx": float(max_updates * BATCH / n_train),
        "supervised_tokens_total": supervised_tokens,
        "supervised_motion_tokens_total": supervised_motion_tokens,
        "elapsed_sec": elapsed,
        "device": str(device),
        "snapshots": snapshots,
        "history": history,
    }
    write_json(ckpt_dir / "train_summary.json", summary)
    return summary


def run_part_c() -> dict[str, Any]:
    bundle = torch.load(OUT / "dataset" / "d15_windows_ctx160.pt", weights_only=False)
    assert int(bundle["ctx"]) == CTX and abs(float(bundle["rho"]) - RHO) < 1e-9

    full_tr = bundle["full_windows"]["train"]
    full_va = bundle["full_windows"]["val"]
    sk_tr = bundle["skill_windows"]["train"]
    sk_va = bundle["skill_windows"]["val"]

    book, _, _ = load_m111_book()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Verify parameter counts once up front
    m_a = build_arm_model("A", book, device)
    m_b = build_arm_model("B", book, device)
    m_c = build_arm_model("C", book, device)
    pc_a = count_params(m_a)
    pc_b = count_params(m_b)
    pc_c = count_params(m_c)
    del m_a, m_b, m_c

    training_configs = {
        "architecture": {
            "context_length": CTX,
            "layers": 2,
            "attention_heads": 4,
            "hidden_dim": 64,
            "dim_feedforward": 128,
            "activation": "relu",
            "dropout": 0.0,
            "m111_motion_vocab": 111,
            "handoff_logit": 111,
            "rho": RHO,
            "from_scratch": True,
        },
        "optimizer": {
            "name": "Adam",
            "lr": LR,
            "batch_size": BATCH,
            "loss": "per_active_token_CE + per_active_motion_token_MSE",
            "max_updates": MAX_UPDATES,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "seeds": list(SEEDS),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "parameter_counts": {
            "ArmA_Flat": pc_a,
            "ArmB_SkillCond": pc_b,
            "ArmB_delta_over_ArmA": pc_b["total"] - pc_a["total"],
            "ArmC_per_specialist": pc_c,
            "ArmC_3_specialists_ensemble_total": pc_c["total"] * len(SKILL_NAMES),
            "ArmC_ensemble_ratio_over_ArmA": float((pc_c["total"] * len(SKILL_NAMES)) / pc_a["total"]),
        },
        "dataset_exposure_at_1600_updates": {
            "ArmA_Flat": {
                "n_train_windows": len(full_tr),
                "n_train_steps": sum(w["n_supervised_steps"] for w in full_tr),
                "approx_epochs_at_800": float(800 * BATCH / len(full_tr)),
                "approx_epochs_at_1600": float(1600 * BATCH / len(full_tr)),
            },
            "ArmB_SkillCond": {
                "n_train_windows": len(full_tr),
                "n_train_steps": sum(w["n_supervised_steps"] for w in full_tr),
                "approx_epochs_at_800": float(800 * BATCH / len(full_tr)),
                "approx_epochs_at_1600": float(1600 * BATCH / len(full_tr)),
            },
            **{
                f"ArmC_{sk}": {
                    "n_train_windows": len(sk_tr[sk]),
                    "n_train_steps": sum(w["n_supervised_steps"] for w in sk_tr[sk]),
                    "approx_epochs_at_200": float(200 * BATCH / len(sk_tr[sk])),
                    "approx_epochs_at_400": float(400 * BATCH / len(sk_tr[sk])),
                    "approx_epochs_at_800": float(800 * BATCH / len(sk_tr[sk])),
                    "approx_epochs_at_1600": float(1600 * BATCH / len(sk_tr[sk])),
                }
                for sk in SKILL_NAMES
            },
        },
    }
    write_json(OUT / "TRAINING_CONFIGS.json", training_configs)

    run_specs = [
        ("A", "ArmA_Flat", None, full_tr, full_va),
        ("B", "ArmB_SkillCond", None, full_tr, full_va),
        ("C", "ArmC_CORRECT_DZ_INWARD", "CORRECT_DZ_INWARD", sk_tr["CORRECT_DZ_INWARD"], sk_va["CORRECT_DZ_INWARD"]),
        ("C", "ArmC_CORRECT_DTHETA", "CORRECT_DTHETA", sk_tr["CORRECT_DTHETA"], sk_va["CORRECT_DTHETA"]),
        ("C", "ArmC_FINAL_DOWN_AND_SETTLE", "FINAL_DOWN_AND_SETTLE", sk_tr["FINAL_DOWN_AND_SETTLE"], sk_va["FINAL_DOWN_AND_SETTLE"]),
    ]

    all_runs: list[dict[str, Any]] = []
    t_all = time.time()
    for seed in SEEDS:
        print(f"=== [D15 Part C] Training seed={seed} ===", flush=True)
        for arm, label, sk, tr_s, va_s in run_specs:
            res = train_single_run(
                arm=arm,
                label=label,
                skill_target=sk,
                seed=seed,
                train_samples=tr_s,
                val_samples=va_s,
                book=book,
                device=device,
                max_updates=MAX_UPDATES,
            )
            all_runs.append(res)

    manifest = {
        "total_wall_sec": time.time() - t_all,
        "n_runs": len(all_runs),
        "seeds": list(SEEDS),
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "parameter_counts": training_configs["parameter_counts"],
        "runs": [
            {
                "seed": r["seed"],
                "arm": r["arm"],
                "label": r["label"],
                "skill_target": r["skill_target"],
                "n_params": r["n_params"],
                "max_updates": r["max_updates"],
                "epochs_approx": r["epochs_approx"],
                "supervised_tokens_total": r["supervised_tokens_total"],
                "supervised_motion_tokens_total": r["supervised_motion_tokens_total"],
                "elapsed_sec": r["elapsed_sec"],
                "snapshots": r["snapshots"],
                "final_eval": r["history"][-1] if r["history"] else None,
                "upd_0800_eval": next((h for h in r["history"] if h["update"] == 800), None),
                "upd_0400_eval": next((h for h in r["history"] if h["update"] == 400), None),
                "upd_0200_eval": next((h for h in r["history"] if h["update"] == 200), None),
            }
            for r in all_runs
        ],
    }
    write_json(OUT / "CHECKPOINT_MANIFEST.json", manifest)
    print(f"[D15 Part C] Finished {len(all_runs)} runs in {manifest['total_wall_sec']:.1f}s", flush=True)
    return manifest


if __name__ == "__main__":
    run_part_c()
