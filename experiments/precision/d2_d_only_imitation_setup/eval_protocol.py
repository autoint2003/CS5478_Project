"""Part 5 — D-only evaluation protocol (design only; not executed in D2)."""

from __future__ import annotations

from typing import Any

from experiments.precision.d2_d_only_imitation_setup.io_util import write_json
from experiments.precision.d2_d_only_imitation_setup.paths import OUT, WINDOW


def propose_eval_protocol(*, provisional_rho: float) -> dict[str, Any]:
    protocol = {
        "name": "D2_D_ONLY_EVAL_v1",
        "rejects": {
            "p64_max_steps_80": True,
            "p64_external_r3f_as_sole_terminal": True,
            "sealed_p64_panel": "untouched; not used for D-only protocol selection",
        },
        "shared_across_arms": {
            "success_predicate": "SUCCESS_NEW (working_theta_deg=10, working_pos_mm as production)",
            "action_budget": "PrecisionConfig.global_action_budget (Oracle default); no 80-step cut",
            "control_dt": 0.02,
            "initial_conditions": "D-only test split ICs (donor-disjoint from train/val)",
            "transformer_context": WINDOW,
            "policy_inputs": ["39-D airborne obs", "7-D prev action"],
            "forbidden_policy_inputs": [
                "Oracle FSM phase",
                "scheduler flags",
                "transition reasons",
                "attempt counters",
            ],
        },
        "arms": [
            {"id": "raw_oracle", "description": "production run_precision continuous actions"},
            {
                "id": f"m111_encoded_oracle_rho_{provisional_rho:.2f}",
                "description": "Oracle action → encode/decode at provisional rho → execute (upper bound)",
            },
            {
                "id": "model_a_sft_rho_0.35",
                "description": "D-only SFT Transformer at rho=0.35 (after training in later experiment)",
            },
            {
                "id": f"model_b_sft_rho_{provisional_rho:.2f}",
                "description": "D-only SFT Transformer at provisional rho (after training)",
            },
        ],
        "horizon": {
            "policy_context_T": WINDOW,
            "closed_loop_max_steps": ">= max expert n_result_actions on test split (report p95/max); do not use 80",
            "rationale": "D0 Exp3: all successful Oracles needed >160 steps; 80-step P64 truncates 100%",
            "chunking_note": (
                "Transformer still consumes rolling 160-step history; episode may run longer "
                "than 160 by sliding the context window."
            ),
        },
        "termination_reporting": {
            "oracle_intrinsic": "status / handoff decision from run_precision when arm is Oracle",
            "external_monitor": (
                "SUCCESS_NEW / contact-loss / budget-exhausted evaluated identically for all arms"
            ),
            "distinguish": (
                "Always report both: (a) whether the arm's own controller requested stop, "
                "(b) whether external SUCCESS_NEW holds at stop"
            ),
        },
        "metrics_layers": {
            "I_expert_state_imitation": [
                "token accuracy (motion + HANDOFF)",
                "residual / decoded action MAE by dim",
                "error by Oracle phase (diagnostic labels on expert states)",
                "error in ±W steps of expert transitions",
            ],
            "II_temporal_observability": [
                "accuracy near CORRECT_DTHETA / DX6 / slip start-stop",
                "ablate history length {1,20,80,160}",
                "qualitative review of dtheta attempt-counter ambiguity",
                "DX6 vs Stage-1 reuse ambiguity probes",
            ],
            "III_closed_loop": [
                "SUCCESS_NEW",
                "contact retention / contact_loss_events",
                "primitive completion vs PRIMITIVE_FAILED",
                "steps and wall-time to completion",
                "coarse correction-stage progression proxy",
                "final e_pos_mm / dtheta_deg",
            ],
            "IV_reference_bounds": [
                "raw Oracle",
                "M111-encoded Oracle at matching rho",
            ],
        },
        "phase_progression_without_policy_fsm": {
            "method": (
                "On policy rollouts, compute an external phase proxy by running the "
                "Oracle's need-assessment / residual geometry diagnostics on the "
                "sim state (privileged monitor), OR align timestamps to nearest "
                "expert phase via state features — never by reading a policy FSM."
            ),
            "report": [
                "time-to-first-DX/DZ/DTHETA residual band entry",
                "whether slip-like axial travel occurs while bilateral",
                "handoff geometry readiness crossings",
            ],
            "warning": (
                "Do not treat raw phase-sequence string agreement between diverged "
                "trajectories as proof of equivalent decision logic."
            ),
        },
        "behavioral_vs_physical": {
            "physical_success": "SUCCESS_NEW / pose errors / contact",
            "behavioral_imitation": "token/action match under expert states",
            "transition_fidelity": "external phase-proxy timing vs expert; reported separately",
        },
    }
    write_json(OUT / "PART5_EVAL_PROTOCOL.json", protocol)
    return protocol
