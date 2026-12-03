"""D6 driver — restart diagnostics + optional mid-phase SFT. No RL/DAgger."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d6_d_only_midphase_motion.analyze import (  # noqa: E402
    select_seed,
    summarize_cl,
    synthesize_answers,
)
from experiments.precision.d6_d_only_midphase_motion.clarify_d5 import clarify_class_a  # noqa: E402
from experiments.precision.d6_d_only_midphase_motion.closedloop import evaluate_transformers  # noqa: E402
from experiments.precision.d6_d_only_midphase_motion.io_util import write_json  # noqa: E402
from experiments.precision.d6_d_only_midphase_motion.openloop import run_openloop_seed  # noqa: E402
from experiments.precision.d6_d_only_midphase_motion.paths import (  # noqa: E402
    D4_OUT,
    OUT,
    SEEDS,
)
from experiments.precision.d6_d_only_midphase_motion.restart import (  # noqa: E402
    run_restart_for_ckpt,
    select_restart_states,
    summarize_restarts,
)
from experiments.precision.d6_d_only_midphase_motion.sampling import (  # noqa: E402
    build_midphase_train_samples,
)
from experiments.precision.d6_d_only_midphase_motion.supervision import analyze_supervision  # noqa: E402
from experiments.precision.d6_d_only_midphase_motion.train import train_seed  # noqa: E402
from experiments.precision.d6_d_only_midphase_motion.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    import hashlib

    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    payload = {
        "generated_utc": utc(),
        "experiment": "D6_d_only_midphase_motion",
        "d4_root": str(D4_OUT).replace("\\", "/"),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "constraints": {
            "ran_ppo": False,
            "ran_grpo": False,
            "ran_dagger": False,
            "changed_architecture": False,
            "changed_codebook": False,
            "changed_rho": False,
            "rho": 0.45,
            "only_intervention_if_trained": "midphase_window_sampling_mixture_50_50",
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def default_cfg() -> dict:
    return {
        "name": "d6_d_only_midphase_motion",
        "lr": 3e-4,
        "batch_size": 8,
        "epochs": 20,
        "device": "cuda",
    }


def decide_train(restart_summary: dict, gaps: dict) -> tuple[bool, str]:
    """Gate training on Part1+Part2 evidence for sustained-motion bottleneck."""
    overall = restart_summary.get("overall") or {}
    useful = float(overall.get("frac_useful_local") or 0.0)
    ol = gaps.get("openloop_d4_A_seed20_val") or {}
    sust = ol.get("sustained_mean_wlinf")
    trans = ol.get("transition_adj_mean_wlinf")
    # Train if local control from expert mid-states is weak OR sustained OL error is high
    weak_local = useful < 0.45
    high_sust_err = sust is not None and (trans is None or float(sust) >= 0.85 * float(trans))
    if weak_local or high_sust_err or gaps.get("plausible_midphase_bottleneck"):
        return True, (
            f"Proceed: useful_local={useful}, sustained_wlinf={sust}, transition_wlinf={trans}, "
            f"plausible_flag={gaps.get('plausible_midphase_bottleneck')}"
        )
    return False, (
        f"Stop: expert-state local control already adequate (useful_local={useful}) and "
        "sustained-phase open-loop error not an actionable bottleneck vs transitions."
    )


def run(
    *,
    seeds=SEEDS,
    skip_train: bool = False,
    force_train: bool = False,
    from_train: bool = False,
) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("restart", "openloop", "closedloop", "checkpoints"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    prov = write_provenance()
    states = select_restart_states("val", max_per_phase=6)
    write_json(OUT / "RESTART_STATE_PANEL.json", {"n": len(states), "states": states})

    if from_train:
        print("=== D6 resume from Part3 (reuse Part0–2 artifacts) ===", flush=True)
        clar = json.loads((OUT / "D5_CLASSIFICATION_CLARIFICATION.json").read_text(encoding="utf-8"))
        restart_summary = json.loads((OUT / "RESTART_SUMMARY.json").read_text(encoding="utf-8"))
        gaps = json.loads((OUT / "MOTION_SUPERVISION_GAPS.json").read_text(encoding="utf-8"))
        proceed, reason = True, "from_train=True (predicate fixed; reuse diagnostics)"
        print(reason, flush=True)
    else:
        print("=== D6 Part0: clarify D5 class A ===", flush=True)
        clar = clarify_class_a()

        print("=== D6 Part1: expert-state restarts (D4 A_uniform) ===", flush=True)
        restart_rows = []
        for seed in seeds:
            restart_rows.extend(
                run_restart_for_ckpt(seed=int(seed), model_name="A_uniform", states=states)
            )
        restart_summary = summarize_restarts(restart_rows)

        print("=== D6 Part2: motion supervision gaps ===", flush=True)
        gaps = analyze_supervision()
        proceed, reason = decide_train(restart_summary, gaps)
        if force_train:
            proceed, reason = True, "force_train=True"
        print(reason, flush=True)

    master: dict = {
        "generated": utc(),
        "provenance": prov,
        "d5_clarification": clar,
        "restart_summary": restart_summary,
        "supervision_gaps": gaps,
        "proceed_to_train": proceed,
        "limitations": [
            "Restart uses encoded-Oracle recon replay to intermediate states + NPZ history.",
            "HANDOFF suppressed in motion diagnostics; not counted as autonomous success.",
            "Val used for selection; historical D3/D4 test not tuned on.",
            "No CORRECT_DX phase label in corpus; DX covered under RUN_PRECISION where present.",
            "Focused sampling excludes near-static majority-DZ windows (p75 action-delta gate).",
        ],
    }

    if not proceed:
        master["stopped"] = True
        master["stop_reason"] = reason
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "D6_MASTER.json", master)
        write_report(master)
        print("STOP before training:", reason, flush=True)
        return master

    _, sampling_spec = build_midphase_train_samples()
    if float(sampling_spec.get("sustained_frac") or 1.0) >= 0.95:
        raise RuntimeError(
            "Focused pool covers >=95% of windows — mid-phase mixture would be a no-op. "
            f"spec={sampling_spec}"
        )
    cfg = default_cfg()
    write_json(OUT / "TRAIN_CONFIG.json", {**cfg, "seeds": list(seeds), "sampling": sampling_spec})
    master["sampling_spec"] = sampling_spec
    master["train_gate_reason"] = reason

    train_results = {}
    if not skip_train:
        for seed in seeds:
            train_results[str(seed)] = train_seed(int(seed), cfg)
    else:
        for seed in seeds:
            p = OUT / "checkpoints" / f"seed_{seed}" / "seed_summary.json"
            if p.is_file():
                train_results[str(seed)] = json.loads(p.read_text(encoding="utf-8"))
    master["train"] = train_results

    print("=== D6 Part4: open-loop val ===", flush=True)
    openloop_val = {}
    for seed in seeds:
        openloop_val[str(seed)] = run_openloop_seed(int(seed), split="val")
    master["openloop_val"] = openloop_val

    print("=== D6 Part5: closed-loop val (normal+suppressed) ===", flush=True)
    tf_by_seed = {}
    for seed in seeds:
        tf_by_seed[int(seed)] = evaluate_transformers("val", seed=int(seed))
    sel = select_seed(tf_by_seed, {int(k): v for k, v in openloop_val.items()}, restart_summary)
    chosen = int(sel["selected_seed"])
    write_json(
        OUT / "FREEZE_BEFORE_HIST.json",
        {"selected_seed": chosen, "frozen_utc": utc(), "note": "val only; hist test not for tuning"},
    )
    val_rows = tf_by_seed[chosen]
    val_cl = summarize_cl(val_rows)
    write_json(OUT / "closedloop" / "VAL_SUMMARY.json", val_cl)
    master["seed_selection"] = sel
    master["val_cl_summary"] = val_cl

    print("=== D6 post-train restart (frozen seed A vs B) ===", flush=True)
    post = _restart_d6_models(chosen, states)
    master["post_train_restart"] = post

    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D6_MASTER.json", master)
    write_report(master)
    print("\nD6 complete →", OUT, flush=True)
    print("Selected seed:", chosen, flush=True)
    print("Val CL:", json.dumps(val_cl, indent=2), flush=True)
    return master


def _restart_d6_models(seed: int, states: list) -> dict:
    import pickle

    import numpy as np
    import torch

    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
    from experiments.precision.d6_d_only_midphase_motion.paths import D2_OUT
    from experiments.precision.d6_d_only_midphase_motion.restart import (
        build_history_from_npz,
        continue_expert,
        continue_policy,
        replay_to_t,
        summarize_restarts,
    )
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import (
        restore_default_dynamics,
        snapshot_default_dynamics,
    )
    from models.m111_checkpoint import load_m111

    path_map = load_ic_path_map()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    out_all = []
    for name in ("A_uniform", "B_midphase"):
        ckpt = OUT / "checkpoints" / f"seed_{seed}" / name / "checkpoint_best.pt"
        model, book, _ = load_m111(ckpt, device)
        for st in states:
            blob = pickle.loads(Path(path_map[st["traj_id"]]).read_bytes())
            z = np.load(D2_OUT / st["npz_relpath"], allow_pickle=True)
            recon = np.asarray(z["recon_actions"], np.float32)
            t = int(st["t"])
            for H in (80, 160):
                replay_to_t(env, blob, recon, t)
                obs_seq, prev_seq = build_history_from_npz(z, t)
                tf_res = continue_policy(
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
                replay_to_t(env, blob, recon, t)
                ora = continue_expert(env, actions=recon, t0=t, horizon=H)
                restore_default_dynamics(env.sim, defaults)
                out_all.append(
                    {
                        **st,
                        "seed": seed,
                        "model": name,
                        "horizon": H,
                        "transformer": tf_res,
                        "encoded_oracle": ora,
                        "useful_local_control": bool(
                            tf_res.get("theta_improved") or tf_res.get("epos_improved")
                        )
                        and (tf_res.get("contact_loss_events") or 0) == 0,
                    }
                )
    by_m = {}
    for name in ("A_uniform", "B_midphase"):
        by_m[name] = summarize_restarts([r for r in out_all if r["model"] == name])
    write_json(OUT / "restart" / f"post_train_seed{seed}.json", {"by_model": by_m, "n": len(out_all)})
    return by_m


def main():
    ap = argparse.ArgumentParser(description="D6 mid-phase motion diagnostics + SFT")
    ap.add_argument("--seeds", type=str, default="20,21,22")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    ap.add_argument(
        "--from-train",
        action="store_true",
        help="Skip Part0–2; reuse existing diagnostics and rebuild focused sampling then train/eval.",
    )
    args = ap.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    run(
        seeds=seeds,
        skip_train=args.skip_train,
        force_train=args.force_train,
        from_train=args.from_train,
    )


if __name__ == "__main__":
    main()
