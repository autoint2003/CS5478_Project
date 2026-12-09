"""Part D expansion + Part E train (only after feasibility gate passes)."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.precision.c3_interception_learn.dataset import expand_dataset, load_feasibility_packs  # noqa: E402
from experiments.precision.c3_interception_learn.feasibility import train_roots  # noqa: E402
from experiments.precision.c3_interception_learn.paths import C3_DATA, C3_OUT, DATASET_BUDGET, FEAS_CANDS  # noqa: E402


def main():
    C3_DATA.mkdir(parents=True, exist_ok=True)
    feas = load_feasibility_packs()
    used_ics = {p["ic_id"] for p in feas}
    used_exec = sum(p["n_cands"] for p in feas)
    budget = max(0, DATASET_BUDGET - used_exec)
    print(json.dumps({"feas_roots": len(feas), "used_exec": used_exec, "expand_budget": budget}), flush=True)

    if budget >= FEAS_CANDS:
        # more distinct roots not already in feas
        n_more = min(80, budget // FEAS_CANDS)
        roots = train_roots(n=n_more + len(used_ics) + 10, seed=4242, exclude=set(SEALED_P64_C_TAGS))
        roots = [r for r in roots if r["ic_id"] not in used_ics][:n_more]
        sim, _ = make_ground_sim()
        packs = expand_dataset(sim, roots, budget=budget, n_cands=FEAS_CANDS, seed=3000)
        print(json.dumps({"expanded_roots": len(packs),
                          "expanded_exec": sum(p["n_cands"] for p in packs)}), flush=True)

    rc = subprocess.call([sys.executable, "-m", "experiments.precision.c3_interception_learn.train_q"], cwd=str(ROOT))
    sys.exit(rc)


if __name__ == "__main__":
    main()
