"""Part C — Four-Arm Factorial Training & D15 Arm A Checkpoint Verification.

Arms:
  A: Baseline DZ_INWARD specialist (39D obs + 7D prev_actions) -> verified reuse of D15 ArmC_CORRECT_DZ_INWARD
  B: Submode-conditioned specialist (39D obs + 7D prev_actions + submode_emb)
  C: Observation-only specialist (39D obs + 7D zeroed prev_actions)
  D: Submode-conditioned observation-only specialist (39D obs + 7D zeroed prev_actions + submode_emb)

Matched across seeds (20, 21, 22), Adam lr=3e-4, batch=8, CTX=160, rho=0.45,
2-layer 4-head d=64 causal Transformer, snapshots at 200/400/800/1600 updates (1600 primary).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d16_dz_submode_feedback.d16_models import (
    arm_uses_submode,
    arm_zeros_prev,
    build_d16_model,
    count_params,
    load_d16_checkpoint,
    save_d16_checkpoint,
)
from experiments.precision.d16_dz_submode_feedback.io_util import write_json
from experiments.precision.d16_dz_submode_feedback.paths import (
    CTX,
    D15_OUT,
    D16_OUT,
    RHO,
    SEEDS,
    SUBMODE_NAMES,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, load_m111_book

LR = 3e-4
BATCH = 8
MAX_UPDATES = 1600
SNAPSHOT_UPDATES = (200, 400, 800, 1600)
LOG_UPDATES = (50, 100, 200, 400, 600, 800, 1000, 1200, 1400, 1600)

ARM_LABELS = {
    "A": "ArmA_Baseline",
    "B": "ArmB_SubmodeCond",
    "C": "ArmC_ObsOnly",
    "D": "ArmD_SubmodeObsOnly",
}


def collate_windows(samples: list[dict[str, Any]], device: torch.device, max_pos: int = CTX):
    length = max(int(s["n_window_steps"]) for s in samples)
    if length > max_pos:
        raise RuntimeError(f"window length {length} > max_pos {max_pos}")
    b = len(samples)
    obs = torch.zeros(b, length, 39, dtype=torch.float32, device=device)
    prev = torch.zeros(b, length, 7, dtype=torch.float32, device=device)
    tokens = torch.zeros(b, length, dtype=torch.long, device=device)
    residuals = torch.zeros(b, length, 7, dtype=torch.float32, device=device)
    submode_ids = torch.zeros(b, length, dtype=torch.long, device=device)
    mask = torch.zeros(b, length, dtype=torch.bool, device=device)
    for i, s in enumerate(samples):
        n = int(s["n_window_steps"])
        obs[i, :n] = torch.as_tensor(s["observations"], dtype=torch.float32, device=device)
        prev[i, :n] = torch.as_tensor(s["prev_actions"], dtype=torch.float32, device=device)
        tokens[i, :n] = torch.as_tensor(s["tokens"], dtype=torch.long, device=device)
        residuals[i, :n] = torch.as_tensor(s["residuals"], dtype=torch.float32, device=device)
        submode_ids[i, :n] = torch.as_tensor(s["submode_ids"], dtype=torch.long, device=device)
        mask[i, :n] = torch.as_tensor(np.asarray(s["loss_mask"], np.bool_), dtype=torch.bool, device=device)
    return obs, prev, tokens, residuals, submode_ids, mask


def forward_arm(model, arm: str, obs, prev, submode_ids):
    prev_in = torch.zeros_like(prev) if arm_zeros_prev(arm) else prev
    if arm_uses_submode(arm):
        return model(obs, prev_in, submode_ids=submode_ids)
    return model(obs, prev_in)


def compute_loss(model, arm: str, obs, prev, tokens, residuals, submode_ids, mask):
    logits, pred_res, _ = forward_arm(model, arm, obs, prev, submode_ids)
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
    per_submode = {sm: [0, 0] for sm in SUBMODE_NAMES}

    for start in range(0, len(val_samples), batch):
        chunk = val_samples[start : start + batch]
        obs, prev, tokens, residuals, submode_ids, mask = collate_windows(chunk, device, max_pos=CTX)
        logits, pred_res, _ = forward_arm(model, arm, obs, prev, submode_ids)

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
            sm_m = submode_ids[motion]
            correct_motion_masked += int((t_pred == t_true).sum().item())
            tot_motion += n_mot
            for sid, sm_name in enumerate(SUBMODE_NAMES):
                sel = sm_m == sid
                if bool(sel.any()):
                    per_submode[sm_name][0] += int((t_pred[sel] == t_true[sel]).sum().item())
                    per_submode[sm_name][1] += int(sel.sum().item())

    return {
        "val_ce": float(tot_ce / max(1, tot_active)),
        "val_resid_mse": float(tot_res / max(1, tot_motion)),
        "val_motion_acc_masked": float(correct_motion_masked / max(1, tot_motion)),
        "n_val_motion_steps": int(tot_motion),
        "per_submode_acc_masked": {
            sm: float(v[0] / v[1]) if v[1] > 0 else None for sm, v in per_submode.items()
        },
    }


def verify_and_collect_arm_a(
    val_samples: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Verify D15 ArmC_CORRECT_DZ_INWARD checkpoints match D16 Arm A protocol & val metrics exactly."""
    runs = []
    for seed in SEEDS:
        d15_dir = D15_OUT / "checkpoints" / f"seed_{seed}" / "ArmC_CORRECT_DZ_INWARD"
        d15_sum = json.loads((d15_dir / "train_summary.json").read_text(encoding="utf-8"))
        assert int(d15_sum["n_train_windows"]) == 798
        assert int(d15_sum["n_val_windows"]) == 176
        assert int(d15_sum["max_updates"]) == MAX_UPDATES
        assert int(d15_sum["n_params"]["total"]) == 87927

        snapshots: dict[str, str] = {}
        evals_by_upd: dict[int, dict[str, Any]] = {}
        for upd in SNAPSHOT_UPDATES:
            ckpt_p = d15_dir / f"checkpoint_upd_{upd:04d}.pt"
            assert ckpt_p.is_file(), f"Missing D15 checkpoint: {ckpt_p}"
            model, _book, meta = load_d16_checkpoint(ckpt_p, device, arm_override="A")
            assert abs(float(meta["lr"]) - LR) < 1e-9
            assert int(meta["batch"]) == BATCH
            assert abs(float(meta["rho"]) - RHO) < 1e-9
            assert int(meta["ctx"]) == CTX
            val_m = eval_val_curve(model, "A", val_samples, device, batch=8)
            d15_h = next(h for h in d15_sum["history"] if int(h["update"]) == upd)
            assert abs(val_m["val_motion_acc_masked"] - float(d15_h["val_motion_acc_masked"])) < 1e-5, (
                f"Arm A seed={seed} upd={upd} acc mismatch: {val_m['val_motion_acc_masked']} vs {d15_h['val_motion_acc_masked']}"
            )
            assert abs(val_m["val_ce"] - float(d15_h["val_ce"])) < 1e-4
            snapshots[str(upd)] = str(ckpt_p).replace("\\", "/")
            evals_by_upd[upd] = {**val_m, "update": upd, "epochs_approx": float(d15_h["epochs_approx"])}
            del model

        runs.append(
            {
                "arm": "A",
                "label": ARM_LABELS["A"],
                "reused_from_d15": True,
                "d15_source_label": "ArmC_CORRECT_DZ_INWARD",
                "seed": seed,
                "n_params": d15_sum["n_params"],
                "n_train_windows": d15_sum["n_train_windows"],
                "n_val_windows": d15_sum["n_val_windows"],
                "max_updates": d15_sum["max_updates"],
                "epochs_approx": d15_sum["epochs_approx"],
                "supervised_tokens_total": d15_sum["supervised_tokens_total"],
                "supervised_motion_tokens_total": d15_sum["supervised_motion_tokens_total"],
                "elapsed_sec": float(d15_sum["elapsed_sec"]),
                "snapshots": snapshots,
                "final_eval": evals_by_upd[1600],
                "upd_0800_eval": evals_by_upd[800],
                "upd_0400_eval": evals_by_upd[400],
                "upd_0200_eval": evals_by_upd[200],
            }
        )
        print(
            f"  [Arm A verified reuse seed={seed}] upd=1600 acc={evals_by_upd[1600]['val_motion_acc_masked']:.4f} "
            f"val_ce={evals_by_upd[1600]['val_ce']:.4f} val_res={evals_by_upd[1600]['val_resid_mse']:.5f}",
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

    model = build_d16_model(arm, book, device, rho=RHO, max_pos=CTX)
    pcounts = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)

    ckpt_dir = D16_OUT / "checkpoints" / f"seed_{seed}" / label
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    n_train = len(train_samples)
    order = rng.permutation(n_train)
    cursor = 0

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
            order = rng.permutation(n_train)
            need = BATCH - len(tail)
            head = order[:need]
            idxs = np.concatenate([tail, head])
            cursor = need

        chunk = [train_samples[int(i)] for i in idxs]
        obs, prev, tokens, residuals, submode_ids, mask = collate_windows(chunk, device, max_pos=CTX)

        opt.zero_grad(set_to_none=True)
        loss, tok_l, res_l, n_act = compute_loss(model, arm, obs, prev, tokens, residuals, submode_ids, mask)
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
                f"  [seed={seed}] {label:<22} upd={n_updates:4d} "
                f"tr_loss={row['train_loss_recent']:.4f} val_ce={row['val_ce']:.4f} "
                f"val_acc={row['val_motion_acc_masked']:.4f} val_res={row['val_resid_mse']:.5f}",
                flush=True,
            )

        if n_updates in SNAPSHOT_UPDATES:
            snap_path = ckpt_dir / f"checkpoint_upd_{n_updates:04d}.pt"
            meta = {
                "arm": arm,
                "label": label,
                "seed": seed,
                "update": n_updates,
                "epochs_approx": float(n_updates * BATCH / n_train),
                "supervised_tokens": supervised_tokens,
                "supervised_motion_tokens": supervised_motion_tokens,
                "n_params": pcounts,
                "uses_submode": arm_uses_submode(arm),
                "zeros_prev_actions": arm_zeros_prev(arm),
                "rho": RHO,
                "ctx": CTX,
                "lr": LR,
                "batch": BATCH,
            }
            save_d16_checkpoint(snap_path, model, book, meta=meta)
            snapshots[str(n_updates)] = str(snap_path).replace("\\", "/")

    elapsed = time.time() - t0
    summary = {
        "arm": arm,
        "label": label,
        "reused_from_d15": False,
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
        "final_eval": history[-1],
        "upd_0800_eval": next(h for h in history if h["update"] == 800),
        "upd_0400_eval": next(h for h in history if h["update"] == 400),
        "upd_0200_eval": next(h for h in history if h["update"] == 200),
    }
    write_json(ckpt_dir / "train_summary.json", summary)
    return summary


def run_part_c() -> dict[str, Any]:
    bundle = torch.load(D16_OUT / "dataset" / "d16_dz_inward_ctx160.pt", weights_only=False)
    assert int(bundle["ctx"]) == CTX and abs(float(bundle["rho"]) - RHO) < 1e-9
    tr_s = bundle["windows"]["train"]
    va_s = bundle["windows"]["val"]

    book, _, _ = load_m111_book()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pcounts_by_arm = {}
    for arm in ("A", "B", "C", "D"):
        m = build_d16_model(arm, book, device)
        pcounts_by_arm[ARM_LABELS[arm]] = count_params(m)
        del m

    n_tr_steps = sum(w["n_supervised_steps"] for w in tr_s)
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
            "n_submodes": len(SUBMODE_NAMES),
            "submode_names": list(SUBMODE_NAMES),
        },
        "factorial_design": {
            "ArmA_Baseline": {"uses_submode": False, "zeros_prev_actions": False, "reused_from_d15": "ArmC_CORRECT_DZ_INWARD"},
            "ArmB_SubmodeCond": {"uses_submode": True, "zeros_prev_actions": False, "reused_from_d15": False},
            "ArmC_ObsOnly": {"uses_submode": False, "zeros_prev_actions": True, "reused_from_d15": False},
            "ArmD_SubmodeObsOnly": {"uses_submode": True, "zeros_prev_actions": True, "reused_from_d15": False},
        },
        "optimizer": {
            "name": "Adam",
            "lr": LR,
            "batch_size": BATCH,
            "loss": "per_active_token_CE + per_active_motion_token_MSE",
            "max_updates": MAX_UPDATES,
            "primary_endpoint_update": 1600,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "seeds": list(SEEDS),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "parameter_counts": pcounts_by_arm,
        "dataset_exposure": {
            "n_train_windows": len(tr_s),
            "n_train_steps": n_tr_steps,
            "n_val_windows": len(va_s),
            "n_val_steps": sum(w["n_supervised_steps"] for w in va_s),
            "approx_epochs_at_800": float(800 * BATCH / len(tr_s)),
            "approx_epochs_at_1600": float(1600 * BATCH / len(tr_s)),
        },
    }
    write_json(D16_OUT / "TRAINING_CONFIGS.json", training_configs)

    print("=== [D16 Part C] Verifying Arm A reuse from D15 ArmC_CORRECT_DZ_INWARD ===", flush=True)
    all_runs = verify_and_collect_arm_a(va_s, device)

    t_all = time.time()
    for seed in SEEDS:
        print(f"=== [D16 Part C] Training Arms B/C/D seed={seed} ===", flush=True)
        for arm in ("B", "C", "D"):
            res = train_single_run(
                arm=arm,
                label=ARM_LABELS[arm],
                seed=seed,
                train_samples=tr_s,
                val_samples=va_s,
                book=book,
                device=device,
                max_updates=MAX_UPDATES,
            )
            all_runs.append(res)

    manifest = {
        "total_new_training_wall_sec": time.time() - t_all,
        "n_total_arm_seed_runs": len(all_runs),
        "seeds": list(SEEDS),
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "primary_endpoint_update": 1600,
        "parameter_counts": pcounts_by_arm,
        "runs": [
            {
                "seed": r["seed"],
                "arm": r["arm"],
                "label": r["label"],
                "reused_from_d15": r["reused_from_d15"],
                "n_params": r["n_params"],
                "max_updates": r["max_updates"],
                "epochs_approx": r["epochs_approx"],
                "supervised_tokens_total": r["supervised_tokens_total"],
                "supervised_motion_tokens_total": r["supervised_motion_tokens_total"],
                "elapsed_sec": r["elapsed_sec"],
                "snapshots": r["snapshots"],
                "final_eval": r["final_eval"],
                "upd_0800_eval": r["upd_0800_eval"],
                "upd_0400_eval": r["upd_0400_eval"],
                "upd_0200_eval": r["upd_0200_eval"],
            }
            for r in all_runs
        ],
    }
    write_json(D16_OUT / "CHECKPOINT_MANIFEST.json", manifest)
    print(f"[D16 Part C] Finished! New training wall time: {manifest['total_new_training_wall_sec']:.1f}s", flush=True)
    return manifest


if __name__ == "__main__":
    run_part_c()
