"""Part C — Controlled Four-Arm Training (M111 vs Continuous Grip x Clean SFT vs DAgger).

All four D19 arms are trained under one strictly matched schedule (retrained controls):
  - Shared initialization per seed (20, 21, 22): trunk weights bit-for-bit identical between A/B at upd=0.
  - Stage 0 (upd 1..1600): identical 1,600 clean SFT minibatches (batch=8, CTX=160, Adam lr=3e-4).
  - Stage 1 R1 (upd 1601..2000): C/D receive identical 400 batches (4 clean + 4 R1-DAgger);
    A/B receive identical 400 token-matched clean SFT replay batches.
  - Stage 1 R2 (upd 2001..2400): C/D receive identical 400 batches (4 clean + 4 R1+R2-DAgger);
    A/B receive identical 400 token-matched clean SFT replay batches.

Loss formulation:
  - Arms A/C (M111):
      L = CE(logits[mask], tok[mask]) + MSE(pred_res[motion, 0:7], target_res[motion, 0:7])
  - Arms B/D (M111 a[0:6] + Continuous Regression a[6]):
      L = CE(logits[mask], tok[mask]) + MSE(pred_res[motion, 0:6], target_res[motion, 0:6])
          + W_GRIP * MSE(grip_raw[motion], raw_a6[motion])
    with fixed W_GRIP = 0.50 chosen strictly from training-only target/gradient-scale audits
    (trunk grad ratio at init = 0.76x CE; at mid-training = 0.105x CE; never selected on val).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_OBS_BASE,
    D_PHYS,
    D_PREV,
    D_REF,
)
from experiments.precision.d19_continuous_grip.models_d19 import (
    D19SlipPolicy,
    build_d19_model,
    count_d19_params,
    load_d19_checkpoint,
    save_d19_checkpoint,
)
from experiments.precision.d19_continuous_grip.paths import (
    CTX,
    D18_DATASET_DIR,
    D19_ARM_LABELS,
    D19_CKPT_DIR,
    D19_DATASET_DIR,
    D19_OUT,
    RHO,
    SEEDS,
    SLIP_SUBMODE_ID,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, load_m111_book

LR = 3e-4
BATCH = 8
STAGE0_UPDATES = 1600
ROUND1_UPDATES = 400
ROUND2_UPDATES = 400
W_GRIP = 0.50


def collate_d19_windows(samples: list[dict[str, Any]], device: torch.device, max_pos: int = CTX):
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
    raw_a6 = torch.zeros(b, length, dtype=torch.float32, device=device)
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
        if "raw_a6" in s:
            raw_a6[i, :n] = torch.as_tensor(s["raw_a6"], dtype=torch.float32, device=device)
        else:
            raw_a6[i, :n] = torch.as_tensor(s["raw_actions"][:, 6], dtype=torch.float32, device=device)
        submode_ids[i, :n] = torch.as_tensor(s["submode_ids"], dtype=torch.long, device=device)
        mask[i, :n] = torch.as_tensor(np.asarray(s["loss_mask"], np.bool_), dtype=torch.bool, device=device)
    return obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask


def compute_d19_loss(
    model: D19SlipPolicy,
    obs: torch.Tensor,
    prev: torch.Tensor,
    enh: torch.Tensor,
    ref: torch.Tensor,
    tokens: torch.Tensor,
    residuals: torch.Tensor,
    raw_a6: torch.Tensor,
    submode_ids: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = model(obs, prev, submode_ids, enh, ref)
    logits = out["logits"]
    pred_res = out["res"]
    grip_raw = out["grip_raw"]
    assert logits is not None and pred_res is not None
    if logits.shape[-1] != LOGIT_K:
        raise RuntimeError(f"unexpected logit dim {logits.shape[-1]}")

    active = mask
    tok_loss = F.cross_entropy(logits[active], tokens[active])
    motion = active & (tokens != HANDOFF)
    n_sup = int(active.sum().item())
    if grip_raw is not None:
        if bool(motion.any()):
            res_loss = ((pred_res[motion, :6] - residuals[motion, :6]) ** 2).mean()
            grip_loss = ((grip_raw[motion] - raw_a6[motion]) ** 2).mean()
        else:
            res_loss = pred_res.new_zeros(())
            grip_loss = pred_res.new_zeros(())
        loss = tok_loss + res_loss + W_GRIP * grip_loss
    else:
        if bool(motion.any()):
            res_loss = ((pred_res[motion] - residuals[motion]) ** 2).mean()
        else:
            res_loss = pred_res.new_zeros(())
        grip_loss = pred_res.new_zeros(())
        loss = tok_loss + res_loss
    return loss, {
        "tok_loss": float(tok_loss.detach()),
        "res_loss": float(res_loss.detach()),
        "grip_loss": float(grip_loss.detach()),
        "n_sup": n_sup,
    }


@torch.no_grad()
def eval_d19_clean_val(model: D19SlipPolicy, val_samples: list[dict[str, Any]], device: torch.device, batch: int = 8) -> dict[str, Any]:
    """Logging-only clean val summary (NOT used for model/checkpoint selection)."""
    model.eval()
    tot_ce, tot_act, tot_mot, ok_mot = 0.0, 0, 0, 0
    slip_ok, slip_n, slip_ce = 0, 0, 0.0
    slip_grip_sq, slip_grip_abs, slip_grip_bias = 0.0, 0.0, 0.0

    for s0 in range(0, len(val_samples), batch):
        chunk = val_samples[s0 : s0 + batch]
        obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask = collate_d19_windows(chunk, device)
        out = model(obs, prev, submode_ids, enh, ref)
        logits = out["logits"]
        act = out["act"]
        assert logits is not None and act is not None
        n_act = int(mask.sum().item())
        if n_act > 0:
            tot_ce += float(F.cross_entropy(logits[mask], tokens[mask], reduction="sum").item())
            tot_act += n_act
        mot = mask & (tokens != HANDOFF)
        n_mot = int(mot.sum().item())
        if n_mot > 0:
            lg = logits.clone()
            lg[..., HANDOFF] = float("-inf")
            ptok = torch.argmax(lg, dim=-1)
            ok_mot += int((ptok[mot] == tokens[mot]).sum().item())
            tot_mot += n_mot
            sl = mot & (submode_ids == SLIP_SUBMODE_ID)
            if bool(sl.any()):
                slip_ok += int((ptok[sl] == tokens[sl]).sum().item())
                slip_n += int(sl.sum().item())
                slip_ce += float(F.cross_entropy(logits[sl], tokens[sl], reduction="sum").item())
                gd = act[sl, 6] - raw_a6[sl]
                slip_grip_sq += float((gd ** 2).sum().item())
                slip_grip_abs += float(gd.abs().sum().item())
                slip_grip_bias += float(gd.sum().item())

    return {
        "val_ce": float(tot_ce / max(1, tot_act)),
        "val_motion_acc": float(ok_mot / max(1, tot_mot)),
        "val_slip_acc": float(slip_ok / max(1, slip_n)) if slip_n > 0 else None,
        "val_slip_ce": float(slip_ce / max(1, slip_n)) if slip_n > 0 else None,
        "val_slip_grip_mae": float(slip_grip_abs / max(1, slip_n)) if slip_n > 0 else None,
        "val_slip_grip_rmse": float(np.sqrt(slip_grip_sq / max(1, slip_n))) if slip_n > 0 else None,
        "val_slip_grip_bias": float(slip_grip_bias / max(1, slip_n)) if slip_n > 0 else None,
    }


def _build_matched_batch_schedule(
    seed: int,
    clean_windows: list[dict[str, Any]],
    dagger_windows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pre-build identical batch schedules for paired representation arms (A==B, C==D)."""
    rng0 = np.random.default_rng(seed)
    n_c = len(clean_windows)
    c_ord = rng0.permutation(n_c)
    c_cur = 0

    def _next_c(rng_obj):
        nonlocal c_ord, c_cur
        if c_cur >= n_c:
            c_ord = rng_obj.permutation(n_c)
            c_cur = 0
        idx = int(c_ord[c_cur])
        c_cur += 1
        return idx

    stage0_batches: list[list[int]] = []
    for _ in range(STAGE0_UPDATES):
        stage0_batches.append([_next_c(rng0) for _ in range(BATCH)])

    # R1 and R2 DAgger batches (C and D see the exact same clean + DAgger window indices)
    dagger_batches: dict[int, list[tuple[list[int], list[int]]]] = {}
    round_target_tokens: dict[int, int] = {}
    sft_replay_batches: dict[int, list[list[int]]] = {}

    for rid, n_upd in ((1, ROUND1_UPDATES), (2, ROUND2_UPDATES)):
        rng_d = np.random.default_rng(seed * 100 + rid)
        c_pool_ord = rng_d.permutation(n_c)
        c_p = 0
        dag_idx_pool = [i for i, w in enumerate(dagger_windows) if int(w["round_id"]) <= rid]
        n_d = len(dag_idx_pool)
        d_ord = rng_d.permutation(n_d)
        d_p = 0
        b_list: list[tuple[list[int], list[int]]] = []
        tot_toks = 0
        for _ in range(n_upd):
            cs, ds = [], []
            for _ in range(4):
                if c_p >= n_c:
                    c_pool_ord = rng_d.permutation(n_c)
                    c_p = 0
                ci = int(c_pool_ord[c_p])
                c_p += 1
                cs.append(ci)
                tot_toks += int(clean_windows[ci]["n_supervised_steps"])
            for _ in range(4):
                if d_p >= n_d:
                    d_ord = rng_d.permutation(n_d)
                    d_p = 0
                di = int(dag_idx_pool[int(d_ord[d_p])])
                d_p += 1
                ds.append(di)
                tot_toks += int(dagger_windows[di]["n_supervised_steps"])
            b_list.append((cs, ds))
        dagger_batches[rid] = b_list
        round_target_tokens[rid] = tot_toks

        # Token-matched clean SFT replay batches (shared identically by A and B)
        rng_s = np.random.default_rng(seed * 100 + rid + 1000)
        s_ord = rng_s.permutation(n_c)
        s_p = 0
        s_batches: list[list[int]] = []
        s_toks = 0
        for u in range(1, n_upd + 1):
            cum_tgt = (u * tot_toks) / float(n_upd)
            bs: list[int] = []
            cur_t = 0
            while len(bs) < 8 and (len(bs) < 4 or s_toks + cur_t < cum_tgt - 40):
                if s_p >= n_c:
                    s_ord = rng_s.permutation(n_c)
                    s_p = 0
                ci = int(s_ord[s_p])
                s_p += 1
                bs.append(ci)
                cur_t += int(clean_windows[ci]["n_supervised_steps"])
            s_batches.append(bs)
            s_toks += cur_t
        sft_replay_batches[rid] = s_batches

    return {
        "stage0": stage0_batches,
        "dagger": dagger_batches,
        "sft_replay": sft_replay_batches,
        "round_target_tokens": round_target_tokens,
    }


def _train_seed(
    seed: int,
    clean_w: list[dict[str, Any]],
    val_w: list[dict[str, Any]],
    dagger_w: list[dict[str, Any]],
    book: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    sched = _build_matched_batch_schedule(seed, clean_w, dagger_w)

    # 1. Matched Stage 0 initialization for Arms A (M111) and B (ContGrip)
    models_s0: dict[str, D19SlipPolicy] = {}
    opts_s0: dict[str, torch.optim.Adam] = {}
    for arm in ("A", "B"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        models_s0[arm] = build_d19_model(arm, book, device, rho=RHO, max_pos=CTX)
        opts_s0[arm] = torch.optim.Adam(models_s0[arm].parameters(), lr=LR)

    # Verify exact shared trunk initialization between A and B at update=0
    sd_a = models_s0["A"].state_dict()
    sd_b = models_s0["B"].state_dict()
    for k, v in sd_a.items():
        assert torch.equal(v, sd_b[k]), f"init mismatch at key {k}"

    sup_toks = {"A": 0, "B": 0}
    for b_idx in sched["stage0"]:
        batch_s = [clean_w[i] for i in b_idx]
        obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask = collate_d19_windows(batch_s, device)
        for arm in ("A", "B"):
            mdl, opt = models_s0[arm], opts_s0[arm]
            mdl.train()
            opt.zero_grad(set_to_none=True)
            loss, info = compute_d19_loss(mdl, obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask)
            loss.backward()
            opt.step()
            sup_toks[arm] += info["n_sup"]

    assert sup_toks["A"] == sup_toks["B"]
    stage0_logs = {}
    stage0_ckpts: dict[str, Path] = {}
    stage0_opts: dict[str, Path] = {}
    for arm in ("A", "B"):
        vm = eval_d19_clean_val(models_s0[arm], val_w, device)
        ck = D19_CKPT_DIR / f"seed_{seed}" / f"{D19_ARM_LABELS[arm]}_stage0_upd1600.pt"
        op = D19_CKPT_DIR / f"seed_{seed}" / f"{D19_ARM_LABELS[arm]}_stage0_opt.pt"
        save_d19_checkpoint(
            ck,
            models_s0[arm],
            book,
            meta={
                "experiment": "D19",
                "stage": "stage0",
                "arm": arm,
                "seed": seed,
                "updates": STAGE0_UPDATES,
                "supervised_tokens": sup_toks[arm],
                "w_grip": W_GRIP if arm in ("B", "D") else 0.0,
                "n_params": count_d19_params(models_s0[arm]),
                **vm,
            },
        )
        torch.save(opts_s0[arm].state_dict(), op)
        stage0_ckpts[arm] = ck
        stage0_opts[arm] = op
        stage0_logs[arm] = {"updates": STAGE0_UPDATES, "supervised_tokens": sup_toks[arm], "val": vm, "ckpt": str(ck)}
        print(
            f"  [Stage0 Arm {arm} seed={seed}] upd={STAGE0_UPDATES} toks={sup_toks[arm]} "
            f"slip_acc={vm['val_slip_acc']:.4f} slip_grip_mae={vm['val_slip_grip_mae']:.4f} bias={vm['val_slip_grip_bias']:+.4f}",
            flush=True,
        )

    # 2. Branch into all 4 arms for R1 (400 upd) and R2 (400 upd) -> 2400 total updates
    arm_state: dict[str, dict[str, Any]] = {}
    for arm, base_arm in (("A", "A"), ("B", "B"), ("C", "A"), ("D", "B")):
        mdl, _, _ = load_d19_checkpoint(stage0_ckpts[base_arm], device=device, arm_override=arm)
        opt = torch.optim.Adam(mdl.parameters(), lr=LR)
        opt.load_state_dict(torch.load(stage0_opts[base_arm], map_location=device, weights_only=False))
        arm_state[arm] = {"mdl": mdl, "opt": opt, "toks": sup_toks[base_arm], "upd": STAGE0_UPDATES}

    round_logs: dict[str, Any] = {}
    for rid, n_upd in ((1, ROUND1_UPDATES), (2, ROUND2_UPDATES)):
        r_log: dict[str, Any] = {}
        # SFT controls (A, B) share identical replay batches
        r_toks_sft = {"A": 0, "B": 0}
        for bs_idx in sched["sft_replay"][rid]:
            batch_s = [clean_w[i] for i in bs_idx]
            obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask = collate_d19_windows(batch_s, device)
            for arm in ("A", "B"):
                st = arm_state[arm]
                st["mdl"].train()
                st["opt"].zero_grad(set_to_none=True)
                loss, info = compute_d19_loss(st["mdl"], obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask)
                loss.backward()
                st["opt"].step()
                r_toks_sft[arm] += info["n_sup"]
        assert r_toks_sft["A"] == r_toks_sft["B"]

        # DAgger arms (C, D) share identical clean + DAgger batches
        r_toks_dag = {"C": 0, "D": 0}
        for cs_idx, ds_idx in sched["dagger"][rid]:
            batch_s = [clean_w[i] for i in cs_idx] + [dagger_w[i] for i in ds_idx]
            obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask = collate_d19_windows(batch_s, device)
            for arm in ("C", "D"):
                st = arm_state[arm]
                st["mdl"].train()
                st["opt"].zero_grad(set_to_none=True)
                loss, info = compute_d19_loss(st["mdl"], obs, prev, enh, ref, tokens, residuals, raw_a6, submode_ids, mask)
                loss.backward()
                st["opt"].step()
                r_toks_dag[arm] += info["n_sup"]
        assert r_toks_dag["C"] == r_toks_dag["D"]

        for arm in ("A", "B", "C", "D"):
            st = arm_state[arm]
            rt = r_toks_sft[arm] if arm in ("A", "B") else r_toks_dag[arm]
            st["upd"] += n_upd
            st["toks"] += rt
            vm = eval_d19_clean_val(st["mdl"], val_w, device)
            ck = D19_CKPT_DIR / f"seed_{seed}" / f"{D19_ARM_LABELS[arm]}_round{rid}_upd{st['upd']}.pt"
            save_d19_checkpoint(
                ck,
                st["mdl"],
                book,
                meta={
                    "experiment": "D19",
                    "stage": f"round{rid}",
                    "arm": arm,
                    "seed": seed,
                    "updates": st["upd"],
                    "round_updates": n_upd,
                    "round_supervised_tokens": rt,
                    "supervised_tokens": st["toks"],
                    "w_grip": W_GRIP if arm in ("B", "D") else 0.0,
                    "n_params": count_d19_params(st["mdl"]),
                    **vm,
                },
            )
            r_log[arm] = {
                "updates_total": st["upd"],
                "round_supervised_tokens": rt,
                "supervised_tokens_total": st["toks"],
                "val": vm,
                "ckpt": str(ck),
            }
            print(
                f"  [R{rid} Arm {arm} seed={seed}] upd={st['upd']} toks={st['toks']} "
                f"slip_acc={vm['val_slip_acc']:.4f} grip_mae={vm['val_slip_grip_mae']:.4f} bias={vm['val_slip_grip_bias']:+.4f}",
                flush=True,
            )
        round_logs[f"round_{rid}"] = r_log

    return {
        "seed": int(seed),
        "elapsed_sec": float(time.time() - t0),
        "stage0": stage0_logs,
        "rounds": round_logs,
        "final_ckpts": {
            arm: round_logs["round_2"][arm]["ckpt"] for arm in ("A", "B", "C", "D")
        },
    }


def run_part_c() -> dict[str, Any]:
    t0 = time.time()
    D19_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== PART C: Controlled Four-Arm D19 Training (device={device}, W_GRIP={W_GRIP}) ===", flush=True)

    clean_b = torch.load(D18_DATASET_DIR / "d18_clean_ctx160.pt", weights_only=False)
    clean_w = clean_b["windows"]["train"]
    val_w = clean_b["windows"]["val"]
    book_raw, _, _ = load_m111_book()
    book = np.asarray(book_raw, dtype=np.float32)

    # Compute training-only target statistics for reproducibility record
    all_raw6 = np.concatenate([ep["raw_actions"][ep["submode_ids"] == SLIP_SUBMODE_ID, 6] for ep in clean_b["episodes"]["train"]])
    all_mot6 = np.concatenate([np.asarray(w["raw_actions"])[np.asarray(w["loss_mask"], bool) & (np.asarray(w["tokens"]) != HANDOFF), 6] for w in clean_w])

    by_seed: dict[str, Any] = {}
    for sd in SEEDS:
        dag_w = torch.load(D19_DATASET_DIR / f"d19_dagger_armB_seed{sd}.pt", weights_only=False)
        by_seed[str(sd)] = _train_seed(sd, clean_w, val_w, dag_w, book, device)

    out = {
        "elapsed_sec": float(time.time() - t0),
        "schedule_audit": {
            "d18_reused_as_primary": False,
            "reason": (
                "D18 Arm A had no grip_head, used variable batch-size (4..8) token-matched replay coupled to D18 Arm B, "
                "and differed in RNG batch sequence from D19 Arm B/D. Retraining all 4 matched D19 arms guarantees identical "
                "seed initialization (bit-exact trunk A==B at upd=0), exact minibatch matching (A==B and C==D), and matched total updates (2400) & tokens (~1.515M)."
            ),
            "optimizer": "Adam",
            "lr": LR,
            "batch_size": BATCH,
            "ctx": CTX,
            "rho": RHO,
            "stage0_updates": STAGE0_UPDATES,
            "round1_updates": ROUND1_UPDATES,
            "round2_updates": ROUND2_UPDATES,
            "total_updates": STAGE0_UPDATES + ROUND1_UPDATES + ROUND2_UPDATES,
            "w_grip": W_GRIP,
            "train_only_target_stats": {
                "clean_motion_grip_std": float(np.std(all_mot6)),
                "clean_motion_grip_var": float(np.var(all_mot6)),
                "clean_slip_grip_std": float(np.std(all_raw6)),
                "clean_slip_grip_var": float(np.var(all_raw6)),
            },
            "loss_arms_AC": "CE(logits[mask], tok[mask]) + MSE(pred_res[motion, 0:7], target_res[motion, 0:7])",
            "loss_arms_BD": f"CE(logits[mask], tok[mask]) + MSE(pred_res[motion, 0:6], target_res[motion, 0:6]) + {W_GRIP:.2f} * MSE(grip_raw[motion], raw_a6[motion])",
        },
        "by_seed": by_seed,
    }
    return out


if __name__ == "__main__":
    res = run_part_c()
    res_p = D19_OUT / "d19_results.json"
    blob = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else {}
    blob["part_c"] = res
    res_p.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    print(f"PART C COMPLETE in {res['elapsed_sec']:.1f}s -> {res_p}")
