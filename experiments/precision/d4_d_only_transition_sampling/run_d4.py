"""D4 driver — termination audit → imbalance → transition SFT → val freeze.

Does NOT run PPO/GRPO. Does NOT overwrite D0–D3 / P47T / P64.
D3 test panel is historical only (not used for selection).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d4_d_only_transition_sampling.analyze import (  # noqa: E402
    attribute_failures,
    select_seed,
    summarize_rows,
    synthesize_answers,
)
from experiments.precision.d4_d_only_transition_sampling.closedloop import (  # noqa: E402
    evaluate_oracles,
    evaluate_transformers,
)
from experiments.precision.d4_d_only_transition_sampling.imbalance import run_imbalance  # noqa: E402
from experiments.precision.d4_d_only_transition_sampling.io_util import write_json  # noqa: E402
from experiments.precision.d4_d_only_transition_sampling.openloop import run_openloop_seed  # noqa: E402
from experiments.precision.d4_d_only_transition_sampling.paths import (  # noqa: E402
    D3_OUT,
    OUT,
    SEEDS,
)
from experiments.precision.d4_d_only_transition_sampling.sampling import (  # noqa: E402
    build_weighted_train_samples,
)
from experiments.precision.d4_d_only_transition_sampling.termination_audit import (  # noqa: E402
    run_termination_audit,
)
from experiments.precision.d4_d_only_transition_sampling.train import train_seed  # noqa: E402
from experiments.precision.d4_d_only_transition_sampling.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    import hashlib
    import inspect

    import data_generation.oracles.precision.state_machine as sm
    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    payload = {
        "generated_utc": utc(),
        "experiment": "D4_d_only_transition_sampling",
        "d3_root": str(D3_OUT).replace("\\", "/"),
        "oracle_module": str(Path(inspect.getfile(sm)).relative_to(ROOT)).replace("\\", "/"),
        "oracle_sha16": sha16(Path(inspect.getfile(sm))),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "constraints": {
            "ran_ppo": False,
            "ran_grpo": False,
            "changed_architecture": False,
            "changed_context": False,
            "changed_codebook": False,
            "changed_rho": False,
            "rho": 0.45,
            "only_intervention": "transition_aware_window_sampling",
            "overwrote_d3": False,
            "used_d3_test_for_selection": False,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def default_cfg() -> dict:
    return {
        "name": "d4_d_only_transition_sampling",
        "lr": 3e-4,
        "batch_size": 8,
        "epochs": 20,
        "device": "cuda",
    }


def run(*, seeds: tuple[int, ...] = SEEDS, skip_train: bool = False, skip_hist_test: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT / "openloop").mkdir(parents=True, exist_ok=True)
    (OUT / "closedloop").mkdir(parents=True, exist_ok=True)

    prov = write_provenance()

    print("=== D4 Part1: D3 termination-path audit ===", flush=True)
    term = run_termination_audit()
    if not term.get("proceed_to_training"):
        master = {"generated": utc(), "termination_audit": term, "stopped": True, "reason": "invalid_eval"}
        write_json(OUT / "D4_MASTER.json", master)
        write_report(master)
        print("STOP: evaluation comparison invalid — no training.", flush=True)
        return master

    print("=== D4 Part2: supervision imbalance ===", flush=True)
    imb = run_imbalance()
    if not imb.get("proceed_to_transition_sft"):
        master = {
            "generated": utc(),
            "provenance": prov,
            "termination_audit": term,
            "imbalance": imb,
            "stopped": True,
            "reason": "no_transition_bottleneck_evidence",
        }
        master["answers"] = synthesize_answers(master)
        write_json(OUT / "D4_MASTER.json", master)
        write_report(master)
        print("STOP: insufficient evidence for transition bottleneck.", flush=True)
        return master

    _, sampling_spec = build_weighted_train_samples()
    cfg = default_cfg()
    write_json(OUT / "TRAIN_CONFIG.json", {**cfg, "seeds": list(seeds), "sampling": sampling_spec})

    train_results = {}
    if not skip_train:
        for seed in seeds:
            train_results[str(seed)] = train_seed(int(seed), cfg)
    else:
        for seed in seeds:
            p = OUT / "checkpoints" / f"seed_{seed}" / "seed_summary.json"
            if p.is_file():
                train_results[str(seed)] = json.loads(p.read_text(encoding="utf-8"))

    print("=== D4 open-loop val ===", flush=True)
    openloop_val = {}
    for seed in seeds:
        openloop_val[str(seed)] = run_openloop_seed(int(seed), split="val")

    print("=== D4 closed-loop Oracle (val) ===", flush=True)
    oracle_val = evaluate_oracles("val")

    print("=== D4 closed-loop Transformers (val, all seeds) ===", flush=True)
    tf_val_by_seed: dict[int, list] = {}
    for seed in seeds:
        tf_val_by_seed[int(seed)] = evaluate_transformers("val", seed=int(seed))

    sel = select_seed(tf_val_by_seed, {int(k): v for k, v in openloop_val.items()})
    chosen = int(sel["selected_seed"])
    print(f"=== FROZEN selected seed={chosen} (val only; D3 test not used) ===", flush=True)
    write_json(
        OUT / "FREEZE_BEFORE_HISTORICAL_PANEL.json",
        {
            "selected_seed": chosen,
            "frozen_utc": utc(),
            "hyperparameters": cfg,
            "sampling": sampling_spec,
            "inference": "deterministic_token_argmax",
            "note": "D3 14-IC test is historical benchmark only; not used for selection.",
        },
    )

    val_rows = oracle_val + tf_val_by_seed[chosen]
    val_summary = summarize_rows(val_rows, label="val_selected_seed")
    write_json(OUT / "closedloop" / "VAL_SUMMARY.json", val_summary)

    fail_attr = attribute_failures(tf_val_by_seed[chosen], openloop_val.get(str(chosen)))
    write_json(OUT / "closedloop" / "FAILURE_ATTRIBUTION_VAL.json", fail_attr)

    hist_summary = {}
    if not skip_hist_test:
        print("=== D4 historical D3 test panel (reporting only) ===", flush=True)
        oracle_test = evaluate_oracles("test")
        tf_test = evaluate_transformers("test", seed=chosen)
        hist_rows = oracle_test + tf_test
        hist_summary = summarize_rows(hist_rows, label="historical_d3_test_not_for_selection")
        write_json(OUT / "closedloop" / "HISTORICAL_D3_TEST_SUMMARY.json", hist_summary)
        write_json(
            OUT / "closedloop" / "FAILURE_ATTRIBUTION_HIST_TEST.json",
            attribute_failures(tf_test, None),
        )

    master = {
        "generated": utc(),
        "provenance": prov,
        "termination_audit": term,
        "imbalance": imb,
        "sampling_spec": sampling_spec,
        "train": train_results,
        "openloop_val": openloop_val,
        "seed_selection": sel,
        "val_summary": val_summary,
        "failure_attribution": fail_attr,
        "historical_d3_test_panel": hist_summary,
        "limitations": [
            "Val n=9 for selection; historical D3 test n=14 not for selection.",
            "Single-factor: sampling weights only; no rare-token loss reweighting.",
            "No new donor-disjoint panel constructed; primary claims are val-based.",
            "FSM labels used only for window tagging / analysis, never as policy inputs.",
        ],
    }
    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D4_MASTER.json", master)
    write_report(master)
    print("\nD4 complete →", OUT, flush=True)
    print("Selected seed:", chosen, flush=True)
    print("Val summary:", json.dumps(val_summary.get("arms"), indent=2), flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D4 transition-aware D-only SFT")
    ap.add_argument("--seeds", type=str, default="20,21,22")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-hist-test", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    run(seeds=seeds, skip_train=args.skip_train, skip_hist_test=args.skip_hist_test)


if __name__ == "__main__":
    main()
