"""Part F — Dynamic Feedback Memory Diagnostic (run only if Arm D lags in slip regulation).

1) Matched-state counterfactual audit on clean expert slip_dualloop tapes:
   Compares pairs sharing nearly identical physical observations + fixed control references
   but differing Category 3 dynamic controller state (fn_target, fn_filt, force_a, stick_count, slip_count),
   measuring resulting expert grip-action disagreement |a_i[6] - a_j[6]| and variance explained.

2) Privileged Memory-Conditioned Diagnostic Model (ArmE_PrivMemDiag):
   Adds standardized Category 3 memory (9-D) to Arm D slots (105-D total) across seeds 20/21/22.
   Evaluates:
     - Offline validation prediction (especially slip_dualloop grip MAE & tok_acc)
     - First-action (k=0) agreement at exact expert-state restarts (zero multi-step prerecorded rollout).
   Explicitly non-autonomous; does NOT feed prerecorded future Oracle memory during multi-step rollouts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d16_dz_submode_feedback.d16_models import get_res_cap
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import select_restart_panel
from experiments.precision.d17_goal_conditioned_feedback.features import (
    D_MEM,
    D_OBS_BASE,
    D_PHYS,
    D_PREV,
    D_REF,
    MEM_NAMES,
)
from experiments.precision.d17_goal_conditioned_feedback.part_c_train import BATCH, LR, MAX_UPDATES
from experiments.precision.d17_goal_conditioned_feedback.part_d_offline import _compute_metrics_from_arrays
from experiments.precision.d17_goal_conditioned_feedback.paths import (
    CKPT_DIR,
    CTX,
    D17_OUT,
    DATASET_DIR,
    RHO,
    SEEDS,
    SUBMODE_NAMES,
    SUBMODE_TO_ID,
)
from models.m111_checkpoint import HANDOFF, LOGIT_K, MOTION_K, load_m111_book


class PrivMemDiagPolicy(torch.nn.Module):
    """Privileged diagnostic Transformer (96 + 9 = 105-D input slots). Non-autonomous."""

    def __init__(self, proto: np.ndarray, res_cap: float, max_pos: int = CTX, n_submodes: int = len(SUBMODE_NAMES)):
        super().__init__()
        self.register_buffer("proto", torch.as_tensor(proto, dtype=torch.float32))
        self.res_cap = float(res_cap)
        self.max_pos = int(max_pos)
        self.n_submodes = int(n_submodes)
        self.n_motion = int(MOTION_K)
        self.handoff_index = int(HANDOFF)
        self.in_proj = torch.nn.Linear(D_OBS_BASE + D_PREV + D_PHYS + D_REF + D_MEM, 64)
        self.pos = torch.nn.Embedding(self.max_pos, 64)
        self.submode_emb = torch.nn.Embedding(self.n_submodes, 64)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, activation="relu", batch_first=True
        )
        self.enc = torch.nn.TransformerEncoder(layer, num_layers=2)
        self.logits = torch.nn.Linear(64, LOGIT_K)
        self.res = torch.nn.Linear(64, 7)

    def forward(self, obs, prev, enh, ref, mem, submode_ids):
        x = torch.cat([obs, prev, enh, ref, mem], dim=-1)
        t = x.shape[-2]
        h = self.in_proj(x) + self.pos(torch.arange(t, device=x.device)) + self.submode_emb(submode_ids)
        causal = torch.triu(torch.ones(t, t, device=x.device) * float("-inf"), diagonal=1)
        ctx = self.enc(h, mask=causal) if x.dim() == 3 else self.enc(h.unsqueeze(0), mask=causal)[0]
        logits = self.logits(ctx)
        res = self.res_cap * torch.tanh(self.res(ctx))
        return logits, res


def audit_expert_memory_disagreement(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compare matched physical obs + fixed refs across differing Category 3 controller state."""
    slip_id = SUBMODE_TO_ID["slip_dualloop"]
    eps = bundle["episodes"]["train"] + bundle["episodes"]["val"]
    phys_list, ref_list, mem_list, act_list, prev_list = [], [], [], [], []
    for e in eps:
        m = e["submode_ids"] == slip_id
        if not np.any(m):
            continue
        phys_list.append(e["raw_phys"][m])
        ref_list.append(e["raw_ref"][m])
        mem_list.append(e["mem"][m])
        act_list.append(e["raw_actions"][m])
        prev_list.append(e["prev_actions"][m])

    raw_p = np.concatenate(phys_list, axis=0)
    raw_r = np.concatenate(ref_list, axis=0)
    mem = np.concatenate(mem_list, axis=0)
    ra = np.concatenate(act_list, axis=0)
    pa = np.concatenate(prev_list, axis=0)

    # Physical features governing slip_dualloop:
    # fn_L(2), fn_R(3), v_along(12), dz_mm(15), dx_mm(13), obj_z(0) - z_ref(ref[1])
    fn_tot = raw_p[:, 2] + raw_p[:, 3]
    v_along = raw_p[:, 12]
    dz = raw_p[:, 15]
    dx = raw_p[:, 13]
    z_err = (raw_p[:, 0] - raw_r[:, 1]) * 1000.0
    grip_tgt = ra[:, 6]
    grip_prev = pa[:, 6]
    fn_target = mem[:, 1]
    fn_filt = mem[:, 2]
    force_a = mem[:, 3]
    stick_cnt = mem[:, 4]
    slip_cnt = mem[:, 5]

    # Sample up to 3500 points evenly to compute clean exact matched-state pairs
    rng = np.random.default_rng(42)
    idx = rng.choice(len(fn_tot), size=min(3500, len(fn_tot)), replace=False)
    diff_mem_diffs, same_mem_diffs = [], []
    stick_vs_slip_diffs = []
    for a_i in range(0, len(idx), 2):
        i = idx[a_i]
        # Find near-identical physical observation matches across sampled pool
        j_mask = (
            (np.abs(fn_tot[idx] - fn_tot[i]) <= 0.4)
            & (np.abs(v_along[idx] - v_along[i]) <= 0.15)
            & (np.abs(dz[idx] - dz[i]) <= 1.5)
            & (np.abs(dx[idx] - dx[i]) <= 1.5)
            & (np.abs(z_err[idx] - z_err[i]) <= 1.5)
        )
        cands = idx[j_mask]
        cands = cands[cands != i]
        if len(cands) == 0:
            continue
        for j in cands[:8]:
            dg = abs(float(grip_tgt[i] - grip_tgt[j]))
            dfnt = abs(float(fn_target[i] - fn_target[j]))
            if dfnt >= 2.0:
                diff_mem_diffs.append((dg, dfnt, abs(float(grip_prev[i] - grip_prev[j]))))
            elif dfnt <= 0.3 and abs(float(fn_filt[i] - fn_filt[j])) <= 0.3 and abs(float(force_a[i] - force_a[j])) <= 0.05:
                same_mem_diffs.append(dg)
            if (stick_cnt[i] >= 3 and slip_cnt[j] >= 1) or (stick_cnt[j] >= 3 and slip_cnt[i] >= 1):
                stick_vs_slip_diffs.append(dg)

    # Linear R^2 on grip action a[6] from (phys+ref), (phys+ref+prev), vs (+mem)
    X_pr = np.column_stack([fn_tot, v_along, dz, dx, z_err, np.ones(len(fn_tot))])
    X_prp = np.column_stack([fn_tot, v_along, dz, dx, z_err, grip_prev, np.ones(len(fn_tot))])
    X_mem = np.column_stack([fn_tot, v_along, dz, dx, z_err, grip_prev, fn_target, fn_filt, force_a, stick_cnt, slip_cnt, np.ones(len(fn_tot))])

    def _r2(X, y):
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12), float(np.mean(np.abs(y - pred)))

    r2_pr, mae_pr = _r2(X_pr, grip_tgt)
    r2_prp, mae_prp = _r2(X_prp, grip_tgt)
    r2_mem, mae_mem = _r2(X_mem, grip_tgt)

    dm_arr = np.array(diff_mem_diffs, float) if diff_mem_diffs else np.zeros((0, 3))
    return {
        "n_slip_dualloop_steps_audited": int(len(fn_tot)),
        "grip_action_std": float(np.std(grip_tgt)),
        "fn_target_range": [float(fn_target.min()), float(fn_target.max())],
        "matched_phys_ref_pairs": {
            "n_diff_memory_pairs_dfnt_ge_2N": int(len(dm_arr)),
            "mean_grip_action_diff_diff_mem": float(dm_arr[:, 0].mean()) if len(dm_arr) else None,
            "p95_grip_action_diff_diff_mem": float(np.percentile(dm_arr[:, 0], 95)) if len(dm_arr) else None,
            "mean_fn_target_diff_N": float(dm_arr[:, 1].mean()) if len(dm_arr) else None,
            "n_same_memory_pairs": int(len(same_mem_diffs)),
            "mean_grip_action_diff_same_mem": float(np.mean(same_mem_diffs)) if same_mem_diffs else None,
            "n_stick_vs_slip_pairs": int(len(stick_vs_slip_diffs)),
            "mean_grip_diff_stick_vs_slip": float(np.mean(stick_vs_slip_diffs)) if stick_vs_slip_diffs else None,
        },
        "linear_variance_explained_on_grip_a6": {
            "phys_plus_ref_only": {"r2": r2_pr, "mae": mae_pr},
            "phys_plus_ref_plus_prev": {"r2": r2_prp, "mae": mae_prp},
            "phys_plus_ref_plus_prev_plus_cat3_mem": {"r2": r2_mem, "mae": mae_mem},
        },
    }


def train_and_eval_priv_mem_model(bundle: dict[str, Any]) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = bundle["windows"]["train"]
    val_samples = bundle["windows"]["val"]
    val_eps = bundle["episodes"]["val"]
    book, _, _ = load_m111_book()
    codec = M111Codec.load(rho=RHO)

    # Train-only normalization stats for 9-D Category 3 memory
    mem_tr = np.concatenate([e["mem"] for e in bundle["episodes"]["train"]], axis=0).astype(np.float64)
    mem_mu = torch.as_tensor(mem_tr.mean(axis=0), dtype=torch.float32, device=device)
    mem_sd = torch.as_tensor(np.maximum(mem_tr.std(axis=0), 1e-6), dtype=torch.float32, device=device)

    def _collate(samples):
        length = max(int(s["n_window_steps"]) for s in samples)
        b = len(samples)
        obs = torch.zeros(b, length, D_OBS_BASE, dtype=torch.float32, device=device)
        prev = torch.zeros(b, length, D_PREV, dtype=torch.float32, device=device)
        enh = torch.zeros(b, length, D_PHYS, dtype=torch.float32, device=device)
        ref = torch.zeros(b, length, D_REF, dtype=torch.float32, device=device)
        mem = torch.zeros(b, length, D_MEM, dtype=torch.float32, device=device)
        toks = torch.zeros(b, length, dtype=torch.long, device=device)
        res = torch.zeros(b, length, 7, dtype=torch.float32, device=device)
        sids = torch.zeros(b, length, dtype=torch.long, device=device)
        mask = torch.zeros(b, length, dtype=torch.bool, device=device)
        for i, s in enumerate(samples):
            n = int(s["n_window_steps"])
            obs[i, :n] = torch.as_tensor(s["observations"], dtype=torch.float32, device=device)
            prev[i, :n] = torch.as_tensor(s["prev_actions"], dtype=torch.float32, device=device)
            enh[i, :n] = torch.as_tensor(s["enh_obs"], dtype=torch.float32, device=device)
            ref[i, :n] = torch.as_tensor(s["ref_obs"], dtype=torch.float32, device=device)
            mem_raw = torch.as_tensor(s["mem"], dtype=torch.float32, device=device)
            mem[i, :n] = (mem_raw - mem_mu) / mem_sd
            toks[i, :n] = torch.as_tensor(s["tokens"], dtype=torch.long, device=device)
            res[i, :n] = torch.as_tensor(s["residuals"], dtype=torch.float32, device=device)
            sids[i, :n] = torch.as_tensor(s["submode_ids"], dtype=torch.long, device=device)
            mask[i, :n] = torch.as_tensor(np.asarray(s["loss_mask"], np.bool_), dtype=torch.bool, device=device)
        return obs, prev, enh, ref, mem, toks, res, sids, mask

    panel = select_restart_panel()
    ep_map = {e["traj_id"]: e for e in val_eps}
    slip_id = SUBMODE_TO_ID["slip_dualloop"]

    offline_rows_slip = []
    k0_rows_by_cond: dict[str, list[dict[str, float]]] = {}

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = PrivMemDiagPolicy(book, get_res_cap(RHO)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        rng = np.random.default_rng(seed)
        n_train = len(train_samples)
        order = rng.permutation(n_train)
        cursor = 0
        for _upd in range(1, MAX_UPDATES + 1):
            model.train()
            batch = []
            for _ in range(BATCH):
                if cursor >= n_train:
                    order = rng.permutation(n_train)
                    cursor = 0
                batch.append(train_samples[int(order[cursor])])
                cursor += 1
            obs, prev, enh, ref, mem, toks, res, sids, mask = _collate(batch)
            opt.zero_grad(set_to_none=True)
            logits, pred_res = model(obs, prev, enh, ref, mem, sids)
            motion = mask & (toks != HANDOFF)
            res_loss = ((pred_res[motion] - res[motion]) ** 2).mean() if bool(motion.any()) else pred_res.new_zeros(())
            loss = F.cross_entropy(logits[mask], toks[mask]) + res_loss
            loss.backward()
            opt.step()

        ckpt_p = CKPT_DIR / f"seed_{seed}" / "ArmE_PrivMemDiag_upd_1600.pt"
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "mem_mean": mem_mu.detach().cpu().numpy(),
                "mem_std": mem_sd.detach().cpu().numpy(),
                "meta": {"seed": seed, "autonomous": False, "privileged_memory_diag": True},
            },
            ckpt_p,
        )

        # Offline validation eval on slip_dualloop
        model.eval()
        ep_preds = {
            e["traj_id"]: {
                "pt": np.zeros(e["n_dz"], np.int64),
                "ut": np.zeros(e["n_dz"], np.int64),
                "pr": np.zeros((e["n_dz"], 7), np.float32),
                "pa": np.zeros((e["n_dz"], 7), np.float32),
            }
            for e in val_eps
        }
        with torch.no_grad():
            for start in range(0, len(val_samples), 8):
                chunk = val_samples[start : start + 8]
                obs, prev, enh, ref, mem, toks, res, sids, mask = _collate(chunk)
                logits, pred_res = model(obs, prev, enh, ref, mem, sids)
                ut_t = torch.argmax(logits, dim=-1)
                lg_m = logits.clone()
                lg_m[..., HANDOFF] = float("-inf")
                pt_t = torch.argmax(lg_m, dim=-1)
                for i, w in enumerate(chunk):
                    tid = w["traj_id"]
                    nw = int(w["n_window_steps"])
                    m_np = mask[i, :nw].cpu().numpy()
                    locs = np.nonzero(m_np)[0]
                    pt_np = pt_t[i, :nw][m_np].cpu().numpy()
                    pr_np = pred_res[i, :nw][m_np].cpu().numpy()
                    pa_np = np.clip(book[pt_np] + pr_np, -1.0, 1.0)
                    g_idx = int(w["ctx_start"]) + locs
                    ep_preds[tid]["pt"][g_idx] = pt_np
                    ep_preds[tid]["ut"][g_idx] = ut_t[i, :nw][m_np].cpu().numpy()
                    ep_preds[tid]["pr"][g_idx] = pr_np
                    ep_preds[tid]["pa"][g_idx] = pa_np

        pt_s = np.concatenate([ep_preds[e["traj_id"]]["pt"][e["submode_ids"] == slip_id] for e in val_eps])
        ut_s = np.concatenate([ep_preds[e["traj_id"]]["ut"][e["submode_ids"] == slip_id] for e in val_eps])
        pr_s = np.concatenate([ep_preds[e["traj_id"]]["pr"][e["submode_ids"] == slip_id] for e in val_eps])
        pa_s = np.concatenate([ep_preds[e["traj_id"]]["pa"][e["submode_ids"] == slip_id] for e in val_eps])
        tt_s = np.concatenate([e["tokens"][e["submode_ids"] == slip_id] for e in val_eps])
        tr_s = np.concatenate([e["residuals"][e["submode_ids"] == slip_id] for e in val_eps])
        ra_s = np.concatenate([e["raw_actions"][e["submode_ids"] == slip_id] for e in val_eps])
        offline_rows_slip.append(
            _compute_metrics_from_arrays(
                pt=pt_s, ut=ut_s, tt=tt_s, pa=pa_s, ra=ra_s, pr=pr_s, tr=tr_s, weights=codec.weights
            )
        )

        # k=0 first-action evaluation at exact expert-state restarts (no multi-step rollout!)
        for item in panel:
            if item["data_limited"]:
                continue
            cond = item["condition"]
            if cond not in ("pre_slip_hold_entry", "slip_dualloop_entry", "contact_brake_regrip_entry", "return_DOWN_entry", "return_DOWN_late"):
                continue
            e = ep_map[item["traj_id"]]
            tr = item["t_restart"]
            pred_a0 = ep_preds[item["traj_id"]]["pa"][tr]
            true_a0 = e["raw_actions"][tr]
            pred_t0 = int(ep_preds[item["traj_id"]]["pt"][tr])
            true_t0 = int(e["tokens"][tr])
            k0_rows_by_cond.setdefault(cond, []).append(
                {
                    "tok_match": float(pred_t0 == true_t0),
                    "grip_abs_err": float(abs(pred_a0[6] - true_a0[6])),
                    "wlinf": float(np.max(np.abs(pred_a0 - true_a0) * codec.weights)),
                }
            )
        del model

    # Compute Arm D baseline k=0 first-action at exact same expert restarts for side-by-side contrast
    from experiments.precision.d17_goal_conditioned_feedback.d17_models import load_d17_checkpoint
    from experiments.precision.d17_goal_conditioned_feedback.part_d_offline import _predict_windows_stepwise
    ckpt_manifest = json.loads((D17_OUT / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    d_ckpts = {int(r["seed"]): r["snapshots"]["1600"] for r in ckpt_manifest["runs"] if r["arm"] == "D"}
    arm_d_k0: dict[str, list[dict[str, float]]] = {}
    for seed in SEEDS:
        m_d, _, _ = load_d17_checkpoint(Path(d_ckpts[seed]), device, arm_override="D")
        preds_d = _predict_windows_stepwise(m_d, "D", val_samples, val_eps, book, device)
        del m_d
        for item in panel:
            if item["data_limited"]:
                continue
            cond = item["condition"]
            if cond not in ("pre_slip_hold_entry", "slip_dualloop_entry", "contact_brake_regrip_entry", "return_DOWN_entry", "return_DOWN_late"):
                continue
            e = ep_map[item["traj_id"]]
            tr = item["t_restart"]
            pa0 = preds_d[item["traj_id"]]["pa"][tr]
            ra0 = e["raw_actions"][tr]
            arm_d_k0.setdefault(cond, []).append(
                {
                    "tok_match": float(int(preds_d[item["traj_id"]]["pt"][tr]) == int(e["tokens"][tr])),
                    "grip_abs_err": float(abs(pa0[6] - ra0[6])),
                    "wlinf": float(np.max(np.abs(pa0 - ra0) * codec.weights)),
                }
            )

    return {
        "autonomous": False,
        "privileged_dynamic_memory_used": True,
        "multi_step_rollout_performed": False,
        "n_params": int(sum(p.numel() for p in PrivMemDiagPolicy(book, get_res_cap(RHO)).parameters())),
        "offline_slip_dualloop": {
            "tok_acc_mean": float(np.mean([r["tok_acc"] for r in offline_rows_slip])),
            "grip_mae_mean": float(np.mean([r["grip_mae"] for r in offline_rows_slip])),
            "wlinf_mean": float(np.mean([r["wlinf_mean"] for r in offline_rows_slip])),
            "grip_dir_acc_mean": float(np.mean([r["grip_dir_acc"] for r in offline_rows_slip])),
        },
        "expert_restart_first_action_k0": {
            c: {
                "n": len(rows),
                "tok_acc_k0": float(np.mean([r["tok_match"] for r in rows])),
                "grip_mae_k0": float(np.mean([r["grip_abs_err"] for r in rows])),
                "wlinf_k0": float(np.mean([r["wlinf"] for r in rows])),
                "arm_d_tok_acc_k0": float(np.mean([r["tok_match"] for r in arm_d_k0[c]])),
                "arm_d_grip_mae_k0": float(np.mean([r["grip_abs_err"] for r in arm_d_k0[c]])),
                "arm_d_wlinf_k0": float(np.mean([r["wlinf"] for r in arm_d_k0[c]])),
            }
            for c, rows in k0_rows_by_cond.items()
        },
    }


def run_part_f() -> dict[str, Any]:
    bundle = torch.load(DATASET_DIR / "d17_dz_inward_ctx160.pt", weights_only=False)
    t0 = time.time()
    audit = audit_expert_memory_disagreement(bundle)
    diag = train_and_eval_priv_mem_model(bundle)
    out = {"audit": audit, "privileged_diag_model": diag, "elapsed_sec": time.time() - t0}
    (D17_OUT / "part_f_memory_diag.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Part F] completed dynamic memory diagnostic -> part_f_memory_diag.json")
    return out


if __name__ == "__main__":
    run_part_f()
