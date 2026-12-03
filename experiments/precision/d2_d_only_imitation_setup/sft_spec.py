"""Part 6 — specify controlled D-only SFT comparison (DO NOT RUN in D2)."""

from __future__ import annotations

from typing import Any

from experiments.precision.d2_d_only_imitation_setup.io_util import write_json
from experiments.precision.d2_d_only_imitation_setup.paths import OUT, WINDOW


def propose_sft_experiment(*, provisional_rho: float, n_train: int, n_val: int, n_test: int) -> dict[str, Any]:
    spec = {
        "status": "SPEC_ONLY_NOT_EXECUTED",
        "models": {
            "A": {
                "name": "d2_m111_sft_d_only_rho0.35",
                "architecture": "existing M111 causal Transformer (build_m111)",
                "rho": 0.35,
                "targets_manifest": "SFT_MANIFEST_rho_0.35.json",
                "checkpoint_out": "results/diagnostics/d2_d_only_imitation_setup/sft_runs/rho_0.35/",
            },
            "B": {
                "name": f"d2_m111_sft_d_only_rho{provisional_rho:.2f}",
                "architecture": "identical to A",
                "rho": float(provisional_rho),
                "targets_manifest": f"SFT_MANIFEST_rho_{provisional_rho:.2f}.json",
                "checkpoint_out": f"results/diagnostics/d2_d_only_imitation_setup/sft_runs/rho_{provisional_rho:.2f}/",
            },
        },
        "shared": {
            "raw_oracle_trajectories": "identical",
            "splits": {"train": n_train, "val": n_val, "test": n_test},
            "observation_sequences": "identical across A/B",
            "prototypes": "frozen SELECTED_skill_aware_hybrid (111)",
            "context_window": WINDOW,
            "optimizer": {"name": "Adam", "lr": 3e-4, "batch_size": 8, "epochs": 20, "seed": 20},
            "loss": "token CE + residual MSE (training.m111_sft.supervised_loss_m111)",
            "init": "from scratch (or shared random init seed); not from P64 PPO",
            "independent_checkpoints": True,
        },
        "evaluation_layers": {
            "I_expert_state_action_imitation": [
                "token accuracy",
                "continuous decoded-action error",
                "error by Oracle phase",
                "error around phase transitions",
            ],
            "II_temporal_state_observability": [
                "hidden-state-dependent transitions",
                "history-length ablations",
                "dtheta attempt-counter ambiguity",
                "DX6/S1 reuse ambiguity",
            ],
            "III_closed_loop_control": [
                "SUCCESS_NEW",
                "contact retention",
                "primitive completion",
                "time/steps to completion",
                "correction-stage progression proxy",
                "final pose error",
            ],
            "IV_reference_upper_bounds": [
                "raw Oracle",
                "M111-encoded Oracle at matching rho",
            ],
        },
        "critical_caveat": (
            "Successful supervised training does not guarantee matching the "
            "encoded-Oracle closed-loop upper bound."
        ),
        "do_not": [
            "run SFT in D2",
            "run PPO in D2",
            "overwrite rho=0.35 historical checkpoints",
            "feed FSM labels into the policy",
        ],
    }
    write_json(OUT / "PART6_SFT_EXPERIMENT_SPEC.json", spec)
    return spec
