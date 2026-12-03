"""Part 4 — In-sample expert-state restarts on memorized training trajectories."""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d6_d_only_midphase_motion.restart import (
    build_history_from_npz,
    continue_expert,
    continue_policy,
    replay_to_t,
)
from experiments.precision.d7_d_only_learnability.io_util import write_csv, write_json
from experiments.precision.d7_d_only_learnability.paths import D2_OUT, HORIZONS, OUT, RHO, WINDOW
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    snapshot_default_dynamics,
)
from models.m111_checkpoint import HANDOFF, MOTION_K, decode_m111_action, load_m111


def select_insample_states(traj_rows: list[dict], max_per_traj: int = 6) -> list[dict]:
    """Entry/mid/late within key phases on the memorized trajs only."""
    want_phases = (
        "CORRECT_DTHETA",
        "DZ_INWARD_SLIP",
        "CORRECT_DZ_INWARD",
        "SETTLE_HOLD",
        "RESTORE_DOWN",
    )
    selected = []
    for row in traj_rows:
        z = np.load(D2_OUT / row["npz_relpath"], allow_pickle=True)
        phases = [str(p) for p in z["phases_coarse"]]
        Tm = int(np.asarray(z["raw_actions"]).shape[0])
        motion = phases[:Tm]
        spans = []
        prev = None
        s = 0
        for i, p in enumerate(motion):
            if p != prev:
                if prev is not None:
                    spans.append((prev, s, i - 1))
                prev = p
                s = i
        if prev is not None:
            spans.append((prev, s, len(motion) - 1))
        n_pick = 0
        for ph, a, b in spans:
            if ph not in want_phases:
                continue
            length = b - a + 1
            idxs = [a + length // 10, a + length // 2, a + (9 * length) // 10]
            tags = ["entry", "mid", "late"]
            for t, tag in zip(idxs, tags):
                t = int(np.clip(t, a, b))
                selected.append(
                    {
                        "traj_id": row["traj_id"],
                        "family": row.get("family"),
                        "npz_relpath": row["npz_relpath"],
                        "phase": ph,
                        "t": t,
                        "phase_pos": tag,
                        "phase_span": [int(a), int(b)],
                    }
                )
                n_pick += 1
                if n_pick >= max_per_traj:
                    break
            if n_pick >= max_per_traj:
                break
    write_json(OUT / "INSAMPLE_RESTART_PANEL.json", {"n": len(selected), "states": selected})
    return selected


def policy_step_normal(model, book, obs_seq, prev_seq, device):
    obs_in = obs_seq[-WINDOW:]
    prev_in = prev_seq[-WINDOW:]
    with torch.no_grad():
        logits, resid, _ = model(
            torch.as_tensor(np.stack(obs_in), device=device),
            torch.as_tensor(np.stack(prev_in), device=device),
        )
    logit = logits[-1]
    tok = int(torch.argmax(logit).item())
    shadow_h = float(logit[HANDOFF].item())
    if tok == HANDOFF:
        return tok, None, shadow_h, True
    r = resid[-1].float().cpu().numpy().astype(np.float32)
    a = decode_m111_action(book, tok, r, rho=RHO)
    return tok, a, shadow_h, False


def continue_policy_normal(
    env, *, model, book, device, obs_seq, prev_seq, horizon: int, expert_actions, t0: int
) -> dict[str, Any]:
    """Normal inference (HANDOFF allowed). Stops early on HANDOFF."""
    from data_generation.oracles.precision.residuals import measure_errors
    from envs.observations.airborne_obs import observe_airborne

    hist = env._hist
    g0 = {}
    try:
        err = measure_errors(env.sim)
        g0 = {"dtheta_deg": float(err["dtheta_deg"]), "e_pos_mm": float(err["e_pos_mm"]), "bilateral": bool(err["bilateral"])}
    except Exception as exc:
        g0 = {"error": str(exc)}

    tokens = []
    shadow = []
    contact_loss = 0
    prev_bilat = bool(g0.get("bilateral", True))
    action_err = []
    stopped_handoff = False

    for k in range(int(horizon)):
        obs = np.asarray(
            observe_airborne(env.sim.model, env.sim.data, env.sim.ids, env.sim.fsm, hist),
            np.float32,
        )
        if k == 0 and obs_seq:
            obs_seq = list(obs_seq)
            obs_seq[-1] = obs
        else:
            obs_seq.append(obs)
            prev_seq.append(env._prev.copy())

        tok, action, sh, is_h = policy_step_normal(model, book, obs_seq, prev_seq, device)
        tokens.append(tok)
        shadow.append(sh)
        if is_h:
            stopped_handoff = True
            break
        if expert_actions is not None and (t0 + k) < len(expert_actions):
            action_err.append(float(np.mean(np.abs(action - expert_actions[t0 + k]))))
        from envs.step_legal import step_legal

        step_legal(env.sim, action)
        env._prev = np.asarray(action, np.float32).copy()
        try:
            err = measure_errors(env.sim)
            bil = bool(err["bilateral"])
            g1_tmp = {"dtheta_deg": float(err["dtheta_deg"]), "e_pos_mm": float(err["e_pos_mm"]), "bilateral": bil}
        except Exception:
            bil = prev_bilat
            g1_tmp = {}
        if prev_bilat and not bil:
            contact_loss += 1
        prev_bilat = bil

    try:
        err = measure_errors(env.sim)
        g1 = {"dtheta_deg": float(err["dtheta_deg"]), "e_pos_mm": float(err["e_pos_mm"]), "bilateral": bool(err["bilateral"])}
    except Exception as exc:
        g1 = {"error": str(exc)}

    th0, th1 = g0.get("dtheta_deg"), g1.get("dtheta_deg")
    ep0, ep1 = g0.get("e_pos_mm"), g1.get("e_pos_mm")
    return {
        "mode": "normal",
        "horizon": horizon,
        "geom0": g0,
        "geom1": g1,
        "theta_delta": None if th0 is None or th1 is None else float(th1) - float(th0),
        "epos_delta": None if ep0 is None or ep1 is None else float(ep1) - float(ep0),
        "theta_improved": th0 is not None and th1 is not None and float(th1) < float(th0) - 0.25,
        "epos_improved": ep0 is not None and ep1 is not None and float(ep1) < float(ep0) - 0.25,
        "contact_loss_events": contact_loss,
        "stopped_handoff": stopped_handoff,
        "mean_abs_action_err_vs_expert": float(np.mean(action_err)) if action_err else None,
        "shadow_HANDOFF_logit_mean": float(np.mean(shadow)) if shadow else None,
        "n_steps": len(tokens),
        "autonomous_SUCCESS_NEW": 0,  # in-sample diagnostic — never claim held-out success
    }


def run_insample_restarts(traj_rows: list[dict], ckpt: Path) -> dict[str, Any]:
    states = select_insample_states(traj_rows)
    path_map = load_ic_path_map()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, book, _ = load_m111(ckpt, device)
    if abs(float(model.res_cap) - RHO) > 1e-6:
        raise RuntimeError(f"res_cap={model.res_cap}")
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    rows = []
    print(f"[D7 restart] n_states={len(states)} ckpt={ckpt}", flush=True)

    for i, st in enumerate(states):
        if st["traj_id"] not in path_map:
            print(f"  skip missing IC {st['traj_id']}", flush=True)
            continue
        blob = pickle.loads(Path(path_map[st["traj_id"]]).read_bytes())
        z = np.load(D2_OUT / st["npz_relpath"], allow_pickle=True)
        recon = np.asarray(z["recon_actions"], np.float32)
        t = int(st["t"])
        print(f"  [{i+1}/{len(states)}] {st['phase']}@{t} {st['traj_id'][:40]}", flush=True)
        for H in HORIZONS:
            # suppressed
            replay_to_t(env, blob, recon, t)
            obs_seq, prev_seq = build_history_from_npz(z, t)
            tf_s = continue_policy(
                env,
                model=model,
                book=book,
                device=device,
                obs_seq=obs_seq,
                prev_seq=prev_seq,
                horizon=H,
                expert_actions=recon,
                t0=t,
            )
            tf_s["mode"] = "suppressed"
            restore_default_dynamics(env.sim, defaults)

            replay_to_t(env, blob, recon, t)
            ora = continue_expert(env, actions=recon, t0=t, horizon=H)
            restore_default_dynamics(env.sim, defaults)

            # normal (may stop on HANDOFF)
            replay_to_t(env, blob, recon, t)
            obs_seq, prev_seq = build_history_from_npz(z, t)
            tf_n = continue_policy_normal(
                env,
                model=model,
                book=book,
                device=device,
                obs_seq=obs_seq,
                prev_seq=prev_seq,
                horizon=H,
                expert_actions=recon,
                t0=t,
            )
            restore_default_dynamics(env.sim, defaults)

            for arm_name, arm in (("tf_suppressed", tf_s), ("tf_normal", tf_n)):
                useful = bool(arm.get("theta_improved") or arm.get("epos_improved")) and (
                    arm.get("contact_loss_events") or 0
                ) == 0
                rows.append(
                    {
                        **st,
                        "horizon": H,
                        "arm": arm_name,
                        "useful_local_control": useful,
                        "transformer": arm,
                        "encoded_oracle": {
                            "theta_delta": ora.get("theta_delta"),
                            "epos_delta": ora.get("epos_delta"),
                            "theta_improved": ora.get("theta_improved"),
                            "epos_improved": ora.get("epos_improved"),
                            "contact_loss_events": ora.get("contact_loss_events"),
                        },
                    }
                )

    # summarize suppressed H=160
    def _summ(subset):
        if not subset:
            return {}
        return {
            "n": len(subset),
            "frac_useful_local": float(np.mean([r["useful_local_control"] for r in subset])),
            "frac_theta_improved": float(
                np.mean([bool((r["transformer"] or {}).get("theta_improved")) for r in subset])
            ),
            "frac_epos_improved": float(
                np.mean([bool((r["transformer"] or {}).get("epos_improved")) for r in subset])
            ),
            "frac_contact_loss": float(
                np.mean([((r["transformer"] or {}).get("contact_loss_events") or 0) > 0 for r in subset])
            ),
            "mean_action_err": float(
                np.nanmean(
                    [
                        (r["transformer"] or {}).get("mean_abs_action_err_vs_expert")
                        for r in subset
                        if (r["transformer"] or {}).get("mean_abs_action_err_vs_expert") is not None
                    ]
                )
            )
            if any((r["transformer"] or {}).get("mean_abs_action_err_vs_expert") is not None for r in subset)
            else None,
            "frac_stopped_handoff": float(
                np.mean([bool((r["transformer"] or {}).get("stopped_handoff")) for r in subset])
            )
            if any("stopped_handoff" in (r["transformer"] or {}) for r in subset)
            else None,
        }

    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["horizon"])].append(r)
    summary = {
        f"{arm}_H{H}": _summ(v) for (arm, H), v in sorted(by.items(), key=lambda x: (x[0][0], x[0][1]))
    }
    by_phase = defaultdict(list)
    for r in rows:
        if r["arm"] == "tf_suppressed" and r["horizon"] == 160:
            by_phase[r["phase"]].append(r)
    summary["by_phase_suppressed_H160"] = {ph: _summ(v) for ph, v in by_phase.items()}

    write_json(OUT / "restart" / "insample_restart.json", {"rows": rows, "summary": summary})
    # flatten csv
    flat = []
    for r in rows:
        tf = r["transformer"] or {}
        flat.append(
            {
                "traj_id": r["traj_id"],
                "phase": r["phase"],
                "t": r["t"],
                "horizon": r["horizon"],
                "arm": r["arm"],
                "useful_local": r["useful_local_control"],
                "theta_improved": tf.get("theta_improved"),
                "epos_improved": tf.get("epos_improved"),
                "contact_loss": tf.get("contact_loss_events"),
                "action_err": tf.get("mean_abs_action_err_vs_expert"),
                "stopped_handoff": tf.get("stopped_handoff"),
            }
        )
    write_csv(OUT / "restart" / "insample_restart.csv", flat)
    write_json(OUT / "INSAMPLE_RESTART_SUMMARY.json", summary)
    return summary
