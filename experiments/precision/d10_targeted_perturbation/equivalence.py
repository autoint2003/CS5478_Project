"""Part B3 — zero-perturbation equivalence (reuse D9 tolerances)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d2_d_only_imitation_setup.record_expert import record_d_expert
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d9_perturbed_oracle_imitation.perturb import PerturbationSpec
from experiments.precision.d9_perturbed_oracle_imitation.runner import run_oracle_episode
from experiments.precision.d10_targeted_perturbation.io_util import write_json
from experiments.precision.d10_targeted_perturbation.paths import (
    ACTION_ATOL,
    ACTION_RTOL,
    MANIFEST_045,
    OUT,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env


def _pick_one_per_family() -> list[dict]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by = {}
    for r in train:
        by.setdefault(str(r.get("family")), []).append(r)
    out = []
    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        pool = sorted(by.get(fam) or [], key=lambda r: int(r.get("n_motion") or 10**9))
        if pool:
            out.append(pool[0])
    return out


def run_zero_perturbation_equivalence() -> dict[str, Any]:
    path_map = load_ic_path_map()
    env = make_env()
    rows = []
    all_pass = True
    for row in _pick_one_per_family():
        tid = row["traj_id"]
        fam = str(row.get("family"))
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D10 B3] equiv {fam}", flush=True)
        ep0 = record_d_expert(
            env=env,
            traj_id=tid,
            blob=blob,
            family=fam,
            donor_id=row.get("donor_id") or "?",
            split="train",
            cfg=production_cfg(),
        )
        ep1, _, _ = run_oracle_episode(
            env, blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", spec=None
        )
        zero = PerturbationSpec(force_N=(0, 0, 0), n_legal_steps=0, label="zero")
        ep2, _, _ = run_oracle_episode(
            env, blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", spec=zero
        )
        a0 = [s.raw_action for s in ep0.steps]
        a1 = [s.raw_action for s in ep1.steps]
        a2 = [s.raw_action for s in ep2.steps]
        ok01 = len(a0) == len(a1) and all(
            np.allclose(x, y, atol=ACTION_ATOL, rtol=ACTION_RTOL) for x, y in zip(a0, a1)
        )
        ok02 = len(a0) == len(a2) and all(
            np.allclose(x, y, atol=ACTION_ATOL, rtol=ACTION_RTOL) for x, y in zip(a0, a2)
        )
        ok = bool(ok01 and ok02 and ep0.success_new == ep1.success_new == ep2.success_new)
        all_pass = all_pass and ok
        rows.append(
            {
                "family": fam,
                "traj_id": tid,
                "pass": ok,
                "n": len(a0),
                "success_match": bool(ep0.success_new == ep1.success_new == ep2.success_new),
            }
        )
    out = {
        "all_pass": all_pass,
        "rows": rows,
        "oracle_fsm_touched": False,
        "injection": "data.xfrc_applied[object_body] via step_legal (D9 wrapper)",
        "atol": ACTION_ATOL,
        "rtol": ACTION_RTOL,
    }
    write_json(OUT / "ZERO_PERTURBATION_EQUIVALENCE.json", out)
    return out
