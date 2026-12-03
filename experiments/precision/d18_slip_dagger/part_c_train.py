"""Part C & D2 — Stage-0 SFT, D1 Pilot, and Two-Round Matched Local DAgger Training."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d18_slip_dagger.dagger_collect import (
    collect_dagger_rollout,
    load_train_slip_restart_bank,
    run_d1_collection_pilot,
    select_balanced_train_restarts,
)
from experiments.precision.d18_slip_dagger.dataset_d18 import build_dagger_windows_from_rollouts
from experiments.precision.d18_slip_dagger.models_d18 import (
    D18_ARM_LABELS,
    D18ClosedLoopPolicy,
    build_d18_model,
    count_d18_params,
    load_d18_checkpoint,
    save_d18_checkpoint,
)
from experiments.precision.d18_slip_dagger.paths import (
    CTX,
    D17_DATASET_DIR,
    D18_CKPT_DIR,
    D18_DATASET_DIR,
    D18_OUT,
    D_MEM_SLOT,
    RHO,
    SEEDS,
    SLIP_SUBMODE_ID,
    SUBMODE_NAMES,
)
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_OBS_BASE,
    D_PHYS,
    D_PREV,
    D_REF,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, load_m111_book

LR = 3e-4
BATCH = 8
STAGE0_UPDATES = 1600
ROUND_UPDATES = 400
N_DAGGER_ROLLOUTS_PER_ROUND = 25


def collate_d18_windows(samples: list[dict[str, Any]], device: torch.device, max_pos: int = CTX):
    length = max(int(s["n_window_steps"]) for s in samples)
    if length > max_pos:
        raise RuntimeError(f"window length {length} > max_pos {max_pos}")
    b = len(samples)
    obs = torch.zeros(b, length, D_OBS_BASE, dtype=torch.float32, device=device)
    prev = torch.zeros(b, length, D_PREV, dtype=torch.float32, device=device)
    enh = torch.zeros(b, length, D_PHYS, dtype=torch.float32, device=device)
    ref = torch.zeros(b, length, D_REF, dtype=torch.float32, device=device)
    mem = torch.zeros(b, length, D_MEM_SLOT, dtype=torch.float32, device=device)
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
        mem[i, :n] = torch.as_tensor(s["mem_obs"], dtype=torch.float32, device=device)
        tokens[i, :n] = torch.as_tensor(s["tokens"], dtype=torch.long, device=device)
        residuals[i, :n] = torch.as_tensor(s["residuals"], dtype=torch.float32, device=device)
        submode_ids[i, :n] = torch.as_tensor(s["submode_ids"], dtype=torch.long, device=device)
        mask[i, :n] = torch.as_tensor(np.asarray(s["loss_mask"], np.bool_), dtype=torch.bool, device=device)
    return obs, prev, enh, ref, mem, tokens, residuals, submode_ids, mask


def compute_d18_loss(model, obs, prev, enh, ref, mem, tokens, residuals, submode_ids, mask):
    logits, pred_res, _ = model(obs, prev, submode_ids, enh, ref, mem_obs=mem)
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
def eval_d18_val(model, val_samples: list[dict[str, Any]], device: torch.device, batch: int = 8) -> dict[str, Any]:
    model.eval()
    tot_ce = 0.0
    tot_res = 0.0
    tot_active = 0
    tot_motion = 0
    correct_motion = 0
    slip_ok, slip_n = 0, 0
    slip_ce_sum = 0.0

    for start in range(0, len(val_samples), batch):
        chunk = val_samples[start : start + batch]
        obs, prev, enh, ref, mem, tokens, residuals, submode_ids, mask = collate_d18_windows(chunk, device, max_pos=CTX)
        logits, pred_res, _ = model(obs, prev, submode_ids, enh, ref, mem_obs=mem)
        n_act = int(mask.sum().item())
        if n_act > 0:
            tot_ce += float(F.cross_entropy(logits[mask], tokens[mask], reduction="sum").item())
            tot_active += n_act
        motion = mask & (tokens != HANDOFF)
        n_mot = int(motion.sum().item())
        if n_mot > 0:
            tot_res += float(((pred_res[motion] - residuals[motion]) ** 2).mean(dim=-1).sum().item())
            lg = logits.clone()
            lg[..., HANDOFF] = float("-inf")
            pred_tok = torch.argmax(lg, dim=-1)
            correct_motion += int((pred_tok[motion] == tokens[motion]).sum().item())
            tot_motion += n_mot
            sl = motion & (submode_ids == SLIP_SUBMODE_ID)
            if bool(sl.any()):
                slip_ok += int((pred_tok[sl] == tokens[sl]).sum().item())
                slip_n += int(sl.sum().item())
                slip_ce_sum += float(F.cross_entropy(logits[sl], tokens[sl], reduction="sum").item())

    return {
        "val_ce": float(tot_ce / max(1, tot_active)),
        "val_resid_mse": float(tot_res / max(1, tot_motion)),
        "val_motion_acc": float(correct_motion / max(1, tot_motion)),
        "val_slip_acc": float(slip_ok / max(1, slip_n)) if slip_n > 0 else None,
        "val_slip_ce": float(slip_ce_sum / max(1, slip_n)) if slip_n > 0 else None,
    }


def _train_stage0_arm(
    *,
    arm: str,
    seed: int,
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
) -> tuple[Path, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = build_d18_model(arm, book, device, rho=RHO, max_pos=CTX)
    pcounts = count_d18_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)

    n_train = len(train_samples)
    order = rng.permutation(n_train)
    cursor = 0
    sup_toks = 0
    t0 = time.time()

    for _upd in range(1, STAGE0_UPDATES + 1):
        model.train()
        batch_s = []
        for _ in range(BATCH):
            if cursor >= n_train:
                order = rng.permutation(n_train)
                cursor = 0
            batch_s.append(train_samples[int(order[cursor])])
            cursor += 1
        obs, prev, enh, ref, mem, tokens, residuals, submode_ids, mask = collate_d18_windows(batch_s, device, max_pos=CTX)
        opt.zero_grad(set_to_none=True)
        loss, _ce, _res, n_sup = compute_d18_loss(model, obs, prev, enh, ref, mem, tokens, residuals, submode_ids, mask)
        loss.backward()
        opt.step()
        sup_toks += n_sup

    val_m = eval_d18_val(model, val_samples, device)
    ckpt_p = D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS[arm]}_stage0_upd1600.pt"
    opt_p = D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS[arm]}_stage0_opt.pt"
    save_d18_checkpoint(
        ckpt_p,
        model,
        book,
        meta={
            "experiment": "D18",
            "stage": "stage0",
            "arm": arm,
            "seed": seed,
            "updates": STAGE0_UPDATES,
            "supervised_tokens": sup_toks,
            "n_params": pcounts,
            "rho": RHO,
            "ctx": CTX,
            **val_m,
        },
    )
    torch.save(opt.state_dict(), opt_p)
    print(
        f"  [Stage0 Arm {arm} seed={seed}] upd={STAGE0_UPDATES} toks={sup_toks} "
        f"val_acc={val_m['val_motion_acc']:.4f} slip_acc={val_m['val_slip_acc']:.4f} "
        f"slip_ce={val_m['val_slip_ce']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return ckpt_p, {"updates": STAGE0_UPDATES, "supervised_tokens": sup_toks, "val": val_m, "ckpt": str(ckpt_p)}


def run_stage0_and_pilot() -> dict[str, Any]:
    t0 = time.time()
    D18_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Part C Stage0] device={device}", flush=True)
    bundle = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    train_w = bundle["windows"]["train"]
    val_w = bundle["windows"]["val"]
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)

    stage0_info: dict[str, Any] = {}
    for sd in SEEDS:
        stage0_info[str(sd)] = {}
        for arm in ("A", "C"):
            ckpt_p, info = _train_stage0_arm(
                arm=arm,
                seed=sd,
                train_samples=train_w,
                val_samples=val_w,
                book=book,
                device=device,
            )
            stage0_info[str(sd)][arm] = info

    # Build training snapshot bank & run D1 Pilot (seed 20 Arm A_0 and Arm C_0)
    ep_restarts, env, defaults = load_train_slip_restart_bank(bundle)
    pilot = run_d1_collection_pilot(
        stage0_ckpts={
            "ArmA_Stage0_NoMem": Path(stage0_info["20"]["A"]["ckpt"]),
            "ArmC_Stage0_LegalMem": Path(stage0_info["20"]["C"]["ckpt"]),
        },
        clean_bundle=bundle,
        ep_restarts=ep_restarts,
        env=env,
        defaults=defaults,
    )

    out = {
        "elapsed_sec": float(time.time() - t0),
        "stage0": stage0_info,
        "d1_pilot": pilot,
    }
    (D18_OUT / "d18_stage0_and_pilot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Stage0 + D1 Pilot COMPLETE] elapsed={out['elapsed_sec']:.1f}s", flush=True)
    return out


def run_pilot_only() -> dict[str, Any]:
    t0 = time.time()
    D18_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    val_w = bundle["windows"]["val"]
    ep_restarts, env, defaults = load_train_slip_restart_bank(bundle)
    stage0_info: dict[str, Any] = {}
    for sd in SEEDS:
        stage0_info[str(sd)] = {}
        for arm in ("A", "C"):
            ck = D18_CKPT_DIR / f"seed_{sd}" / f"{D18_ARM_LABELS[arm]}_stage0_upd1600.pt"
            mdl, _, meta = load_d18_checkpoint(ck, device=device, arm_override=arm)
            val_m = eval_d18_val(mdl, val_w, device)
            stage0_info[str(sd)][arm] = {"updates": int(meta["updates"]), "supervised_tokens": int(meta["supervised_tokens"]), "val": val_m, "ckpt": str(ck)}
    pilot = run_d1_collection_pilot(
        stage0_ckpts={
            "ArmA_Stage0_NoMem": Path(stage0_info["20"]["A"]["ckpt"]),
            "ArmC_Stage0_LegalMem": Path(stage0_info["20"]["C"]["ckpt"]),
        },
        clean_bundle=bundle,
        ep_restarts=ep_restarts,
        env=env,
        defaults=defaults,
    )
    out = {"elapsed_sec": float(time.time() - t0), "stage0": stage0_info, "d1_pilot": pilot}
    (D18_OUT / "d18_stage0_and_pilot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _finetune_round(
    *,
    arm: str,
    seed: int,
    round_id: int,
    init_ckpt: Path,
    init_opt_path: Path,
    clean_windows: list[dict[str, Any]],
    dagger_windows: list[dict[str, Any]] | None,
    val_windows: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
    n_updates: int = ROUND_UPDATES,
    target_tokens_total: int | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    model, _, prev_meta = load_d18_checkpoint(init_ckpt, device=device, arm_override=arm)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    if init_opt_path.is_file():
        opt.load_state_dict(torch.load(init_opt_path, map_location=device, weights_only=False))

    rng = np.random.default_rng(seed * 100 + round_id + (1 if arm in ("A", "C") else 2))
    n_clean = len(clean_windows)
    c_ord = rng.permutation(n_clean)
    c_cur = 0

    if dagger_windows:
        n_dag = len(dagger_windows)
        d_ord = rng.permutation(n_dag)
        d_cur = 0
    else:
        n_dag, d_ord, d_cur = 0, None, 0

    def _next_clean():
        nonlocal c_ord, c_cur
        if c_cur >= n_clean:
            c_ord = rng.permutation(n_clean)
            c_cur = 0
        s = clean_windows[int(c_ord[c_cur])]
        c_cur += 1
        return s

    def _next_dag():
        nonlocal d_ord, d_cur
        if d_cur >= n_dag:
            d_ord = rng.permutation(n_dag)
            d_cur = 0
        s = dagger_windows[int(d_ord[d_cur])]
        d_cur += 1
        return s

    round_sup_toks = 0
    dag_toks = 0
    clean_toks = 0
    for upd in range(1, n_updates + 1):
        model.train()
        if dagger_windows is not None:
            # 50% clean expert + 50% cumulative DAgger learner-state windows
            batch_s = [_next_clean() for _ in range(4)] + [_next_dag() for _ in range(4)]
        else:
            # SFT control arm: clean expert replay matching cumulative supervised token budget
            if target_tokens_total is not None:
                cum_target = (upd * target_tokens_total) / float(n_updates)
                batch_s = []
                cur_batch_toks = 0
                while len(batch_s) < 8 and (len(batch_s) < 4 or round_sup_toks + cur_batch_toks < cum_target - 40):
                    s = _next_clean()
                    batch_s.append(s)
                    cur_batch_toks += int(s["n_supervised_steps"])
            else:
                batch_s = [_next_clean() for _ in range(BATCH)]

        obs, prev, enh, ref, mem, tokens, residuals, submode_ids, mask = collate_d18_windows(batch_s, device, max_pos=CTX)
        opt.zero_grad(set_to_none=True)
        loss, _ce, _res, n_sup = compute_d18_loss(model, obs, prev, enh, ref, mem, tokens, residuals, submode_ids, mask)
        loss.backward()
        opt.step()
        round_sup_toks += n_sup
        for s in batch_s:
            if s.get("is_dagger"):
                dag_toks += int(s["n_supervised_steps"])
            else:
                clean_toks += int(s["n_supervised_steps"])

    tot_updates = int(prev_meta["updates"]) + n_updates
    tot_toks = int(prev_meta["supervised_tokens"]) + round_sup_toks
    val_m = eval_d18_val(model, val_windows, device)

    ckpt_p = D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS[arm]}_round{round_id}_upd{tot_updates}.pt"
    opt_p = D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS[arm]}_round{round_id}_opt.pt"
    save_d18_checkpoint(
        ckpt_p,
        model,
        book,
        meta={
            "experiment": "D18",
            "stage": f"round{round_id}",
            "arm": arm,
            "seed": seed,
            "updates": tot_updates,
            "round_updates": n_updates,
            "round_supervised_tokens": round_sup_toks,
            "supervised_tokens": tot_toks,
            "rho": RHO,
            "ctx": CTX,
            **val_m,
        },
    )
    torch.save(opt.state_dict(), opt_p)
    print(
        f"  [R{round_id} Arm {arm} seed={seed}] tot_upd={tot_updates} r_toks={round_sup_toks} "
        f"(clean={clean_toks}, dag={dag_toks}) | slip_acc={val_m['val_slip_acc']:.4f} slip_ce={val_m['val_slip_ce']:.4f}",
        flush=True,
    )
    return ckpt_p, opt_p, {
        "updates_total": tot_updates,
        "round_updates": n_updates,
        "round_supervised_tokens": round_sup_toks,
        "round_clean_tokens": clean_toks,
        "round_dagger_tokens": dag_toks,
        "supervised_tokens_total": tot_toks,
        "val": val_m,
        "ckpt": str(ckpt_p),
    }


def run_dagger_rounds_for_seed(seed: int) -> dict[str, Any]:
    """Run Round 1 and Round 2 DAgger + matched SFT controls for one seed (20, 21, or 22)."""
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_w = bundle["windows"]["train"]
    val_w = bundle["windows"]["val"]
    ep_clean_map = {e["traj_id"]: e for e in bundle["episodes"]["train"]}

    norm_stats = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mem_stats = json.loads((D18_DATASET_DIR / "mem_norm_stats.json").read_text(encoding="utf-8"))
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, np.float32)
    codec = M111Codec.load(rho=RHO)

    ep_restarts, env, defaults = load_train_slip_restart_bank(bundle)

    # Track per-arm current checkpoints & cumulative DAgger windows
    state: dict[str, dict[str, Any]] = {
        "A": {
            "ckpt": D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['A']}_stage0_upd1600.pt",
            "opt": D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['A']}_stage0_opt.pt",
        },
        "B": {
            "ckpt": D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['A']}_stage0_upd1600.pt",
            "opt": D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['A']}_stage0_opt.pt",
            "dag_windows": [],
            "rollouts": [],
        },
        "C": {
            "ckpt": D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['C']}_stage0_upd1600.pt",
            "opt": D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['C']}_stage0_opt.pt",
        },
        "D": {
            "ckpt": D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['C']}_stage0_upd1600.pt",
            "opt": D18_CKPT_DIR / f"{D18_ARM_LABELS['C']}_stage0_opt.pt",  # fallback below
            "dag_windows": [],
            "rollouts": [],
        },
    }
    state["D"]["opt"] = D18_CKPT_DIR / f"seed_{seed}" / f"{D18_ARM_LABELS['C']}_stage0_opt.pt"

    round_logs: dict[str, Any] = {}
    for round_id in (1, 2):
        print(f"\n=== Seed {seed} — DAgger Round {round_id} ===", flush=True)
        sched = select_balanced_train_restarts(
            bundle,
            ep_restarts,
            n_rollouts=N_DAGGER_ROLLOUTS_PER_ROUND,
            round_offset=(round_id - 1) + (seed - 20),
        )
        col_stats: dict[str, Any] = {}
        # 1. Collect rollouts & fine-tune DAgger arms (B and D)
        r_train: dict[str, Any] = {}
        for dag_arm in ("B", "D"):
            mdl, _, _ = load_d18_checkpoint(state[dag_arm]["ckpt"], device=device, arm_override=dag_arm)
            pol = D18ClosedLoopPolicy(mdl, book, device, max_pos=CTX)
            new_rollouts, stats_list = [], []
            for item in sched:
                tid = item["traj_id"]
                rdata, st = collect_dagger_rollout(
                    env=env,
                    defaults=defaults,
                    pol=pol,
                    ep_clean=ep_clean_map[tid],
                    restart_item=item,
                    norm_stats=norm_stats,
                    mem_stats=mem_stats,
                    codec=codec,
                    round_id=round_id,
                )
                new_rollouts.append(rdata)
                stats_list.append(st)
            new_win = build_dagger_windows_from_rollouts(new_rollouts, ep_clean_map)
            state[dag_arm]["dag_windows"].extend(new_win)
            state[dag_arm]["rollouts"].extend(new_rollouts)

            reasons: dict[str, int] = {}
            for st in stats_list:
                reasons[st["stop_reason"]] = reasons.get(st["stop_reason"], 0) + 1
            n_valid = sum(st["n_valid_labels"] for st in stats_list)
            n_rej = sum(st["n_rejected"] for st in stats_list)
            col_stats[dag_arm] = {
                "n_rollouts": len(stats_list),
                "n_donors": len({st["donor_id"] for st in stats_list}),
                "n_valid_labels": int(n_valid),
                "n_rejected": int(n_rej),
                "valid_fraction": float(n_valid / max(1, n_valid + n_rej)),
                "n_new_windows": len(new_win),
                "n_cumulative_windows": len(state[dag_arm]["dag_windows"]),
                "stop_reasons": reasons,
                "mean_m111_rep_l2": float(np.mean([st["mean_m111_rep_l2"] for st in stats_list if st["mean_m111_rep_l2"] is not None])),
            }
            print(
                f"  [Collect R{round_id} Arm {dag_arm} seed={seed}] rollouts={len(stats_list)} "
                f"donors={col_stats[dag_arm]['n_donors']} valid_labels={n_valid} win+={len(new_win)} reasons={reasons}",
                flush=True,
            )

            ck, op, tr_info = _finetune_round(
                arm=dag_arm,
                seed=seed,
                round_id=round_id,
                init_ckpt=state[dag_arm]["ckpt"],
                init_opt_path=state[dag_arm]["opt"],
                clean_windows=clean_w,
                dagger_windows=state[dag_arm]["dag_windows"],
                val_windows=val_w,
                book=book,
                device=device,
            )
            state[dag_arm]["ckpt"] = ck
            state[dag_arm]["opt"] = op
            r_train[dag_arm] = tr_info

        # 2. Fine-tune SFT controls (A matches B tokens/updates, C matches D tokens/updates)
        for sft_arm, pair_dag in (("A", "B"), ("C", "D")):
            ck, op, tr_info = _finetune_round(
                arm=sft_arm,
                seed=seed,
                round_id=round_id,
                init_ckpt=state[sft_arm]["ckpt"],
                init_opt_path=state[sft_arm]["opt"],
                clean_windows=clean_w,
                dagger_windows=None,
                val_windows=val_w,
                book=book,
                device=device,
                target_tokens_total=r_train[pair_dag]["round_supervised_tokens"],
            )
            state[sft_arm]["ckpt"] = ck
            state[sft_arm]["opt"] = op
            r_train[sft_arm] = tr_info

        round_logs[f"round_{round_id}"] = {"collection": col_stats, "training": r_train}

    # Save DAgger windows metadata (without redundant simulation arrays)
    for dag_arm in ("B", "D"):
        torch.save(
            state[dag_arm]["dag_windows"],
            D18_DATASET_DIR / f"dagger_windows_arm{dag_arm}_seed{seed}.pt",
        )

    out = {
        "seed": int(seed),
        "elapsed_sec": float(time.time() - t0),
        "rounds": round_logs,
        "final_ckpts": {arm: str(state[arm]["ckpt"]) for arm in ("A", "B", "C", "D")},
    }
    (D18_OUT / f"d18_train_seed_{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Seed {seed} R1+R2 COMPLETE] in {out['elapsed_sec']:.1f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["stage0_pilot", "pilot_only", "dagger_seed"])
    ap.add_argument("--seed", type=int, default=20)
    args = ap.parse_args()
    if args.mode == "stage0_pilot":
        run_stage0_and_pilot()
    elif args.mode == "pilot_only":
        run_pilot_only()
    elif args.mode == "dagger_seed":
        run_dagger_rounds_for_seed(int(args.seed))


if __name__ == "__main__":
    main()
