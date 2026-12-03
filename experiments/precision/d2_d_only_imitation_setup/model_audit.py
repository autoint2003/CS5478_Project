"""Part 4 — static audit of M111 training/inference rho compatibility."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d2_d_only_imitation_setup.io_util import write_json
from experiments.precision.d2_d_only_imitation_setup.paths import OUT, ROOT


def audit_m111_rho_compatibility() -> dict[str, Any]:
    import models.k48_policy as k48
    import models.m111_checkpoint as mc
    import training.m111_dataset as md
    import training.m111_sft as ms
    import training.skill_aware_action_vocab as sav

    # Architecture facts
    src = inspect.getsource(k48.Policy)
    arch = {
        "class": "models.k48_policy.Policy (build_m111 / build_policy)",
        "obs_dim": 39,
        "prev_action_dim": 7,
        "context_window_dataset": 160,
        "layers": "2-layer causal Transformer (see k48_policy.Policy)",
        "token_head": "112 logits (111 motion + HANDOFF=111)",
        "residual_head": "res_cap * tanh(self.res(ctx)) → 7-D",
        "unchanged_for_rho045": [
            "39-D observation input",
            "7-D previous-action input",
            "111 frozen prototypes",
            "160-step context chunking",
            "2-layer causal Transformer",
            "discrete token prediction",
            "continuous residual prediction",
        ],
    }

    hardcodes = [
        {
            "file": "models/m111_checkpoint.py",
            "symbol": "DEFAULT_RHO",
            "value": mc.DEFAULT_RHO,
            "role": "fallback when checkpoint/meta omit residual_rho",
            "change_for_045": "Keep as fallback; always pass rho explicitly for D-only runs",
        },
        {
            "file": "models/m111_checkpoint.py",
            "symbol": "build_m111(..., rho=)",
            "value": "res_cap = max(ResidualBudget.from_spec(rho))",
            "role": "sets Policy.res_cap used by residual head",
            "change_for_045": "Call build_m111(book, device, rho=0.45) for Model B",
        },
        {
            "file": "models/m111_checkpoint.py",
            "symbol": "save_m111 / load_m111",
            "value": "stores residual_rho list + res_cap; load uses saved rho",
            "role": "checkpoint metadata",
            "change_for_045": "Write independent checkpoints under a D2 out dir; never overwrite rho=0.35 ckpts",
        },
        {
            "file": "models/m111_checkpoint.py",
            "symbol": "decode_m111_action(..., rho=DEFAULT_RHO)",
            "value": 0.35,
            "role": "inference decode clip",
            "change_for_045": "Pass matching rho from checkpoint residual_rho",
        },
        {
            "file": "models/k48_policy.py",
            "symbol": "Policy.res_cap",
            "value": "scalar float from build",
            "role": "scales tanh residual to physical units",
            "change_for_045": "No code edit if build_m111 receives rho=0.45 (res_cap=0.45)",
        },
        {
            "file": "training/m111_sft.py",
            "symbol": "supervised_loss_m111",
            "value": "MSE(pred_residual, target_residual) without /rho",
            "role": "loss uses absolute residual units already clipped to ±rho in targets",
            "change_for_045": "No formula change; targets must be re-encoded at 0.45",
        },
        {
            "file": "training/m111_dataset.py",
            "symbol": "NPZ residuals field",
            "value": "precomputed clipped residuals",
            "role": "target generation is offline in dataset packaging",
            "change_for_045": "Point manifest to D2 encoded_rho_0.45 NPZs; do not rescale old 0.35 residuals",
        },
        {
            "file": "training/skill_aware_action_vocab.py",
            "symbol": "oracle_reconstruct / clip_residual",
            "value": "rho from argument",
            "role": "raw-action re-encoding",
            "change_for_045": "Already parameterized; D2 encode_targets uses codec.with_rho(0.45)",
        },
    ]

    # Verify book load + with_rho independence without writing files
    book, rho_arr, cb = mc.load_m111_book()
    assert book.shape == (111, 7)
    assert float(np.max(np.abs(rho_arr - 0.35))) < 1e-12

    required_changes = [
        "Generate SFT manifests/NPZs with residuals clipped at the chosen rho (D2 Part3).",
        "train_m111(..., rho=chosen_rho) and save_m111 to a new directory (e.g. results/.../d2_sft_rho045/).",
        "At eval/inference, load_m111 and decode_m111_action with checkpoint residual_rho (not DEFAULT_RHO).",
        "Do not mutate SELECTED_skill_aware_hybrid_meta.json; keep prototypes identical.",
        "Do not overwrite historical P47T/P64/P20 rho=0.35 checkpoints.",
    ]

    no_code_edit_needed_if = [
        "Dataset packaging supplies correct residual targets for each rho",
        "build_m111/save_m111/load_m111 receive/store the matching rho",
        "Independent output directories per Model A/B",
    ]

    payload = {
        "architecture": arch,
        "policy_source_excerpt_lines": len(src.splitlines()),
        "hardcoded_or_rho_touchpoints": hardcodes,
        "frozen_book_shape": list(book.shape),
        "frozen_meta_rho": rho_arr.tolist(),
        "required_changes_for_rho_045": required_changes,
        "no_architecture_edit_needed_if": no_code_edit_needed_if,
        "compatible_independent_training": True,
        "notes": [
            "Residual loss is unnormalized MSE in residual units; changing rho changes target magnitude scale.",
            "res_cap is scalar max(rho); with isotropic rho this equals the radius.",
            "HANDOFF masking / 160-step chunking are rho-agnostic.",
        ],
    }
    write_json(OUT / "PART4_MODEL_COMPATIBILITY_AUDIT.json", payload)
    return payload
