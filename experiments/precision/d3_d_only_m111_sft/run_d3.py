"""D3 driver — D-only M111 SFT + D2_D_ONLY_EVAL_v1 closed-loop.

Does NOT run PPO/GRPO. Does NOT overwrite D0/D1/D2 or P47T/P64.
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

from experiments.precision.d3_d_only_m111_sft.analyze import (  # noqa: E402
    paired_ic_table,
    select_seed,
    summarize_closedloop,
    synthesize_answers,
)
from experiments.precision.d3_d_only_m111_sft.closedloop import (  # noqa: E402
    evaluate_split_oracles,
    evaluate_split_transformers,
)
from experiments.precision.d3_d_only_m111_sft.io_util import write_csv, write_json  # noqa: E402
from experiments.precision.d3_d_only_m111_sft.openloop import run_openloop_for_seed  # noqa: E402
from experiments.precision.d3_d_only_m111_sft.paths import (  # noqa: E402
    D2_OUT,
    OUT,
    SEEDS,
)
from experiments.precision.d3_d_only_m111_sft.train import train_seed  # noqa: E402
from experiments.precision.d3_d_only_m111_sft.validate_d2 import validate_d2  # noqa: E402
from experiments.precision.d3_d_only_m111_sft.write_report import write_report  # noqa: E402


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
        "experiment": "D3_d_only_m111_sft",
        "d2_root": str(D2_OUT).replace("\\", "/"),
        "oracle_module": str(Path(inspect.getfile(sm)).relative_to(ROOT)).replace("\\", "/"),
        "oracle_sha16": sha16(Path(inspect.getfile(sm))),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "m111_meta_sha16": sha16(Path(M111_META) if Path(M111_META).is_absolute() else ROOT / M111_META),
        "constraints": {
            "ran_ppo": False,
            "ran_grpo": False,
            "warm_start_p64": False,
            "modified_codebook": False,
            "touched_sealed_p64": False,
            "overwrote_d2": False,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def default_cfg() -> dict:
    return {
        "name": "d3_d_only_m111_sft",
        "lr": 3e-4,
        "batch_size": 8,
        "epochs": 20,
        "device": "cuda",
    }


def run(*, seeds: tuple[int, ...] = SEEDS, skip_train: bool = False, skip_test: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT / "openloop").mkdir(parents=True, exist_ok=True)
    (OUT / "closedloop").mkdir(parents=True, exist_ok=True)

    prov = write_provenance()
    print("=== D3 Step0: validate D2 ===", flush=True)
    step0 = validate_d2()
    if not step0.get("ok"):
        write_json(OUT / "D3_MASTER.json", {"generated": utc(), "step0": step0, "stopped": True})
        print("CRITICAL Step0 failure — aborting before training:", step0.get("critical"), flush=True)
        return {"step0": step0, "stopped": True}

    cfg = default_cfg()
    write_json(OUT / "TRAIN_CONFIG.json", {**cfg, "seeds": list(seeds)})

    train_results = {}
    if not skip_train:
        for seed in seeds:
            train_results[str(seed)] = train_seed(int(seed), cfg)
    else:
        for seed in seeds:
            p = OUT / "checkpoints" / f"seed_{seed}" / "seed_summary.json"
            if p.is_file():
                train_results[str(seed)] = json.loads(p.read_text(encoding="utf-8"))

    print("=== D3 open-loop val metrics ===", flush=True)
    openloop_val = {}
    for seed in seeds:
        openloop_val[str(seed)] = run_openloop_for_seed(int(seed), split="val")

    print("=== D3 closed-loop Oracle arms (val) ===", flush=True)
    oracle_val = evaluate_split_oracles("val")

    print("=== D3 closed-loop Transformer arms (val, all seeds) ===", flush=True)
    tf_val_by_seed: dict[int, list] = {}
    for seed in seeds:
        tf_val_by_seed[int(seed)] = evaluate_split_transformers("val", seed=int(seed))

    # Seed selection BEFORE test
    sel = select_seed(
        tf_val_by_seed,
        {int(k): v for k, v in openloop_val.items()},
    )
    chosen = int(sel["selected_seed"])
    print(f"=== FROZEN selected seed={chosen} — opening test set ===", flush=True)
    write_json(
        OUT / "FREEZE_BEFORE_TEST.json",
        {
            "selected_seed": chosen,
            "frozen_utc": utc(),
            "hyperparameters": cfg,
            "inference": "deterministic_token_argmax",
            "max_steps": 4000,
            "success_predicate": "SUCCESS_NEW via evaluate_handoff_from_state",
            "seed_selection": sel,
        },
    )

    val_rows = oracle_val + tf_val_by_seed[chosen]
    val_summary = summarize_closedloop(val_rows, label="val_selected_seed")
    write_json(OUT / "closedloop" / "VAL_SUMMARY.json", val_summary)
    write_csv(OUT / "closedloop" / "VAL_PAIRED.csv", paired_ic_table(val_rows))

    test_rows = []
    if not skip_test:
        print("=== D3 closed-loop Oracle arms (test) ===", flush=True)
        oracle_test = evaluate_split_oracles("test")
        print("=== D3 closed-loop Transformer arms (test, frozen seed) ===", flush=True)
        tf_test = evaluate_split_transformers("test", seed=chosen)
        test_rows = oracle_test + tf_test
        # Also open-loop on test for frozen seed (reporting only; not for selection)
        ol_test = run_openloop_for_seed(chosen, split="test")
    else:
        ol_test = {}
        if (OUT / "closedloop" / "oracle_test.json").is_file():
            oracle_test = json.loads((OUT / "closedloop" / "oracle_test.json").read_text(encoding="utf-8"))
            tf_test = json.loads(
                (OUT / "closedloop" / f"transformer_seed{chosen}_test.json").read_text(encoding="utf-8")
            )
            test_rows = oracle_test + tf_test

    test_summary = summarize_closedloop(test_rows, label="test_frozen")
    write_json(OUT / "closedloop" / "TEST_SUMMARY.json", test_summary)
    write_csv(OUT / "closedloop" / "TEST_PAIRED.csv", paired_ic_table(test_rows))

    # Failure notes from test transformer rows
    fails = [r for r in test_rows if "transformer" in r["arm"] and not r.get("SUCCESS_NEW")]
    failure_note = (
        f"Transformer test failures ({len(fails)}): "
        + "; ".join(
            f"{r['traj_id'][:32]}[{r['arm']}] status={r.get('status')} fam={r.get('family')}"
            for r in fails[:12]
        )
    )
    # Behavioral note
    behavioral_note = (
        "Oracle arms retain FSM phase_seq. Transformer arms report physical endpoints "
        "(theta/e_pos/contact_loss/steps/token_hist) without inventing policy FSM labels."
    )
    # Next experiment heuristic
    tarms = test_summary.get("arms") or {}
    gap45 = (tarms.get("encoded_rho_0.45", {}).get("success_new") or 0) - (
        tarms.get("transformer_rho_0.45", {}).get("success_new") or 0
    )
    if gap45 >= 3:
        next_ex = (
            "Largest single-factor next experiment: improve D-only imitation quality at fixed ρ=0.45 "
            "(more data / loss weighting / longer SFT) without changing architecture or adding RL."
        )
    else:
        next_ex = (
            "If Transformer≈encoded-Oracle on test, next single-factor probe is long-horizon context "
            "ablation (still no RL); if both lag raw Oracle, revisit representation separately."
        )

    master = {
        "generated": utc(),
        "provenance": prov,
        "step0": step0,
        "train": train_results,
        "openloop_val": openloop_val,
        "openloop_test_frozen": ol_test,
        "seed_selection": sel,
        "val_summary": val_summary,
        "test_summary": test_summary,
        "behavioral_note": behavioral_note,
        "failure_note": failure_note,
        "next_experiment": next_ex,
        "limitations": [
            "Test n=14 — avoid strong population claims from small deltas.",
            "Val n=9 used for seed selection; report all seeds' val metrics.",
            "Phase labels on expert data are stack-inferred diagnostics only.",
            "Transformer has no internal FSM; behavioral fidelity uses physical proxies.",
            "Context fixed at 160; episodes may exceed 160 via sliding window.",
        ],
    }
    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D3_MASTER.json", master)
    write_report(master)
    print("\nD3 complete →", OUT, flush=True)
    print("Selected seed:", chosen, flush=True)
    print("Test summary:", json.dumps(test_summary.get("arms"), indent=2), flush=True)
    return master


def main():
    ap = argparse.ArgumentParser(description="D3 D-only M111 SFT + closed-loop eval")
    ap.add_argument("--seeds", type=str, default="20,21,22")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    run(seeds=seeds, skip_train=args.skip_train, skip_test=args.skip_test)


if __name__ == "__main__":
    main()
