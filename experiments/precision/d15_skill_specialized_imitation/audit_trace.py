"""Quick trace audit: compare step_legal stream vs committed res.actions."""

from __future__ import annotations

import inspect
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from data_generation.oracles.precision.state_machine import run_precision
import envs.simulation.capture as cap
import envs.step_legal as sl
from experiments.precision.d1_m111_fidelity_attribution.run_oracle import production_cfg
from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d15_skill_specialized_imitation.paths import MANIFEST_045
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import (
    restore_default_dynamics,
    restore_ic,
    snapshot_default_dynamics,
)


def main() -> None:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    pm = load_ic_path_map()
    env = make_env()

    by = {}
    for i, r in enumerate(man["trajectories"]):
        if r["split"] in ("train", "val"):
            by.setdefault(r["family"], []).append((i, r))

    for fam in ("DTHETA", "DZ_ONLY", "COMBINED", "MASS_FRIC"):
        # check 2 trajectories per family, including any with RESTORE_DOWN
        cand = [x for x in by[fam] if "RESTORE_DOWN" in x[1].get("phase_seq", [])]
        picks = (cand[:1] + by[fam][:2])[:2]
        for _, r in picks:
            blob = pickle.loads(Path(pm[r["traj_id"]]).read_bytes())
            d = snapshot_default_dynamics(env.sim)
            restore_ic(env, blob["capture"], defaults=d)
            events = []
            real_step = sl.step_legal
            real_rest = cap.restore_capture

            def h_step(sim, a):
                st = [f.function for f in inspect.stack()[1:10]]
                events.append(("S", st[:6], np.asarray(a, np.float32).copy()))
                return real_step(sim, a)

            def h_rest(e, c):
                st = [f.function for f in inspect.stack()[1:6]]
                events.append(("R", st[:3], None))
                return real_rest(e, c)

            for mod in list(sys.modules.values()):
                if mod is None:
                    continue
                try:
                    if getattr(mod, "step_legal", None) is real_step:
                        setattr(mod, "step_legal", h_step)
                    if getattr(mod, "restore_capture", None) is real_rest:
                        setattr(mod, "restore_capture", h_rest)
                except Exception:
                    pass
            try:
                res = run_precision(env, blob, "D", production_cfg())
            finally:
                for mod in list(sys.modules.values()):
                    if mod is None:
                        continue
                    try:
                        if getattr(mod, "step_legal", None) is h_step:
                            setattr(mod, "step_legal", real_step)
                        if getattr(mod, "restore_capture", None) is h_rest:
                            setattr(mod, "restore_capture", real_rest)
                    except Exception:
                        pass
                restore_default_dynamics(env.sim, d)

            runs = []
            for kind, st, _ in events:
                tag = kind + ":" + "<-".join(st[:3])
                if not runs or runs[-1][0] != tag:
                    runs.append([tag, 1])
                else:
                    runs[-1][1] += 1
            print(
                f"=== {fam} {r['traj_id']} res.actions={len(res.actions)} "
                f"d2_n={r['n_motion']} total_S={sum(1 for e in events if e[0]=='S')}"
            )
            for tag, cnt in runs:
                print(f"  {cnt:5d}  {tag}")


if __name__ == "__main__":
    main()
