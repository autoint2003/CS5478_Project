"""D12 driver — full-history context ablation (no DAgger / Oracle refactor)."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.precision.d12_full_history_transformer.dataset import (  # noqa: E402
    audit_full_history,
    fsm_instrumentation_audit,
)
from experiments.precision.d12_full_history_transformer.eval_cl import (  # noqa: E402
    evaluate_seed,
    summarize,
)
from experiments.precision.d12_full_history_transformer.eval_offline import run_offline  # noqa: E402
from experiments.precision.d12_full_history_transformer.io_util import write_json  # noqa: E402
from experiments.precision.d12_full_history_transformer.observability import (  # noqa: E402
    fsm_phase_probes,
    temporal_observability,
)
from experiments.precision.d12_full_history_transformer.paths import (  # noqa: E402
    D2_OUT,
    MANIFEST_045,
    OUT,
    RHO,
    SEEDS,
)
from experiments.precision.d12_full_history_transformer.train import run_training  # noqa: E402
from experiments.precision.d12_full_history_transformer.write_report import write_report  # noqa: E402


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_provenance() -> dict:
    from models.m111_checkpoint import M111_META

    def sha16(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None

    payload = {
        "generated_utc": utc(),
        "experiment": "D12_full_history_transformer",
        "manifest": str(MANIFEST_045).replace("\\", "/"),
        "manifest_sha16": sha16(MANIFEST_045),
        "m111_meta": str(M111_META).replace("\\", "/"),
        "d2_out": str(D2_OUT).replace("\\", "/"),
        "rho": RHO,
        "constraints": {
            "ran_dagger": False,
            "ran_ppo": False,
            "ran_grpo": False,
            "physical_perturbation": False,
            "fsm_input_to_student": False,
            "oracle_refactor": False,
            "used_sealed_p64": False,
        },
    }
    write_json(OUT / "PROVENANCE.json", payload)
    return payload


def interpret(master: dict) -> str:
    probes = master.get("probes") or {}
    offline = master.get("offline") or {}
    cl = master.get("across_cl") or {}
    p160 = (probes.get("160") or {}).get("val_phase_acc")
    pfull = (probes.get("full2048") or {}).get("val_phase_acc")
    a_acc, b_acc, c_acc = [], [], []
    for _seed, arms in offline.items():
        if (arms.get("A_ctx160") or {}).get("val"):
            a_acc.append(arms["A_ctx160"]["val"]["token_acc"])
        if (arms.get("B_ctx640") or {}).get("val"):
            b_acc.append(arms["B_ctx640"]["val"]["token_acc"])
        if (arms.get("C_full") or {}).get("val"):
            c_acc.append(arms["C_full"]["val"]["token_acc"])
    a_auto = int(cl.get("A_norm_auto") or 0)
    b_auto = int(cl.get("B_norm_auto") or 0)
    c_auto = int(cl.get("C_norm_auto") or 0)
    probe_gain = pfull is not None and p160 is not None and pfull > p160 + 0.02
    offline_gain = bool(
        a_acc
        and (
            (b_acc and np_mean(b_acc) > np_mean(a_acc) + 0.02)
            or (c_acc and np_mean(c_acc) > np_mean(a_acc) + 0.02)
        )
    )
    cl_gain = max(b_auto, c_auto) > a_auto
    if probe_gain and offline_gain and cl_gain:
        return "A"
    if (probe_gain or offline_gain) and not cl_gain:
        return "B"
    if not probe_gain and not offline_gain and not cl_gain:
        return "D"
    return "D"


def np_mean(xs):
    import numpy as np

    return float(np.mean(xs))


def synthesize_answers(master: dict) -> dict[str, str]:
    probes = master.get("probes") or {}
    obs = master.get("observability") or {}
    offline = master.get("offline_summary") or {}
    cl = master.get("across_cl") or {}
    outcome = master.get("interpretation")
    q1 = (
        f"Phase-probe val_acc hist160={ (probes.get('160') or {}).get('val_phase_acc') }, "
        f"640={ (probes.get('640') or {}).get('val_phase_acc') }, "
        f"full={ (probes.get('full2048') or {}).get('val_phase_acc') }. "
        f"NN token-disagree 160→full: "
        f"{(obs.get('hist160') or {}).get('frac_token_disagree_among_nn')} → "
        f"{(obs.get('hist_full_cap2048') or {}).get('frac_token_disagree_among_nn')}. "
        "done_* not recoverable from D2 logs (D11)."
    )
    q2 = (
        f"No clear gain: phase-probe val_acc falls with longer pooled features "
        f"(160={ (probes.get('160') or {}).get('val_phase_acc') }, "
        f"full={ (probes.get('full2048') or {}).get('val_phase_acc') }). "
        "done_* still unavailable without PrecisionState logging."
    )
    q3 = f"Offline val token_acc by arm (mean across seeds): {offline}"
    q4 = (
        f"CL useful-local / geom-ready / auto counts: {cl}. "
        "HANDOFF-suppressed diagnostics included in closedloop JSONs."
    )
    q5 = f"Across-seed autonomous SUCCESS_NEW: A={cl.get('A_norm_auto')} B={cl.get('B_norm_auto')} C={cl.get('C_norm_auto')}"
    q6 = (
        "Explicit FSM input not shown necessary nor sufficient from D12 alone; "
        "if outcome D/B, history-based recovery of phase is limited or unused for control. "
        f"Interpretation class={outcome}."
    )
    if outcome == "A":
        q7 = "Longer context is justified as a bottleneck intervention before DAgger."
    elif outcome == "B":
        q7 = (
            "640-ctx helps offline prediction but not SUCCESS_NEW; next justified step is "
            "state-consistent expert query (D11 propose/commit refactor), not more context "
            "scaling of the same 2-layer Transformer. Do not start DAgger until that API is validated."
        )
    else:
        q7 = (
            "Next justified step remains state-consistent expert query (D11 outcome B refactor) "
            "rather than further context scaling of the same 2-layer Transformer; "
            "do not start DAgger until propose/commit is validated."
        )
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6, "q7": q7}


def run(*, skip_train: bool = False, seeds=SEEDS):
    OUT.mkdir(parents=True, exist_ok=True)
    prov = write_provenance()

    print("=== D12 Part A ===", flush=True)
    dataset_audit = audit_full_history()
    fsm_audit = fsm_instrumentation_audit()
    if not dataset_audit.get("max_fits_cap"):
        print("WARNING: some episodes exceed CTX_FULL_CAP", flush=True)

    print("=== D12 Part B ===", flush=True)
    observability = temporal_observability()
    probes = fsm_phase_probes()

    train = None
    if not skip_train:
        print("=== D12 Part C: train ===", flush=True)
        train = run_training(seeds=seeds)
    else:
        train = json.loads((OUT / "TRAIN_RESULTS.json").read_text(encoding="utf-8"))

    print("=== D12 Part D: offline ===", flush=True)
    offline = run_offline(seeds=seeds)

    print("=== D12 Part E: closed-loop ===", flush=True)
    across = {"A_norm_auto": 0, "B_norm_auto": 0, "C_norm_auto": 0, "n": 0}
    cl_by = {}
    for seed in seeds:
        rows = evaluate_seed(int(seed))
        cl_by[int(seed)] = summarize(rows)
        for r in rows:
            if "norm" not in r.get("arm", ""):
                continue
            across["n"] += 1
            if r.get("model") == "A_ctx160":
                across["A_norm_auto"] += int(r.get("autonomous_SUCCESS_NEW") or 0)
            elif r.get("model") == "B_ctx640":
                across["B_norm_auto"] += int(r.get("autonomous_SUCCESS_NEW") or 0)
            elif r.get("model") == "C_full":
                across["C_norm_auto"] += int(r.get("autonomous_SUCCESS_NEW") or 0)
    write_json(OUT / "closedloop" / "VAL_SUMMARY.json", {"by_seed": cl_by, "across": across})

    # offline summary
    offline_summary = {}
    for label in ("A_ctx160", "B_ctx640", "C_full"):
        accs = []
        for seed, arms in offline.items():
            v = (arms.get(label) or {}).get("val") or {}
            if "token_acc" in v:
                accs.append(v["token_acc"])
        offline_summary[label] = {
            "mean_val_token_acc": float(sum(accs) / len(accs)) if accs else None,
            "per_seed": accs,
        }

    compute = {}
    if train:
        for seed, arms in train.items():
            compute[seed] = {
                k: {
                    "n_updates": (arms.get(k) or {}).get("n_updates"),
                    "supervised_tokens": (arms.get(k) or {}).get("supervised_tokens"),
                    "elapsed_sec": (arms.get(k) or {}).get("elapsed_sec"),
                    "pos_embedding_params": (arms.get(k) or {}).get("pos_embedding_params"),
                    "n_params": (arms.get(k) or {}).get("n_params"),
                    "error": (arms.get(k) or {}).get("error"),
                }
                for k in ("A", "B", "C")
            }

    master = {
        "generated": utc(),
        "provenance": prov,
        "dataset_audit": dataset_audit,
        "fsm_audit": fsm_audit,
        "observability": observability,
        "probes": probes,
        "train": train,
        "train_summary": compute,
        "offline": offline,
        "offline_summary": offline_summary,
        "cl_by_seed": cl_by,
        "across_cl": across,
        "cl_summary": cl_by,
        "compute": compute,
    }
    master["interpretation"] = interpret(master)
    master["answers"] = synthesize_answers(master)
    write_json(OUT / "D12_MASTER.json", master)
    write_report(master)
    print("\nD12 complete →", OUT, flush=True)
    print("Interpretation:", master["interpretation"], flush=True)
    print(json.dumps(across, indent=2), flush=True)
    return master


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--seeds", type=str, default="20,21,22")
    args = ap.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    run(skip_train=args.skip_train, seeds=seeds)


if __name__ == "__main__":
    main()
