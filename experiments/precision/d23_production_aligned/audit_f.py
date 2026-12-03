"""D23 Part F: why was support_side missing from the D21 return_DOWN training data?

D21's replay built ``TiltController(sim, variant, ref, ...)`` *without* ``side_hint`` so ``self.side`` fell back to
``classify_contact_mode(sim)['support_side']`` evaluated on the state at primitive entry.  Production passes the
skill-level ``support_side_hint`` (stage-1 / live classification carried through correct_dz_inward).  Here both are
evaluated on the same live production return_DOWN entry states.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def hint_vs_entry_classification() -> dict[str, Any]:
    from data_generation.oracles.precision.mechanics.support_verification import classify_contact_mode
    from envs.simulation.capture import restore_capture
    from experiments.precision.d23_production_aligned import local23 as L
    from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
    from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics
    from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map

    env = make_env()
    L._G["env"], L._G["ent_cache"], L._G["blob0"] = env, {}, {}
    L._G["defaults"], L._G["pm"] = snapshot_default_dynamics(env.sim), load_ic_path_map()
    rows = [r for r in L.entry_index() if r["tag"] == "O" and r["kind"] in ("fixed", "tilt") and r["variant"] is not None
            and r["variant"].startswith("return")]
    tab: Counter = Counter()
    per = []
    for r in rows:
        e = L.get_entry(r["src"], r["idx"])
        L.set_dynamics(env, e["traj_id"])
        restore_capture(env, e["blob"]["capture"])
        m = classify_contact_mode(env.sim)
        hint = e["kw"].get("support_side_hint")
        cls = m.get("support_side")
        tab[(r["split"], r["variant"], str(hint), str(cls))] += 1
        per.append({"traj": e["traj_id"], "split": r["split"], "variant": r["variant"], "hint": hint, "entry_classify": cls,
                    "mode": str(m.get("mode"))})
    return {"n_entries": len(rows),
            "table": {"|".join(k): v for k, v in sorted(tab.items())},
            "n_hint_LR": sum(1 for p in per if p["hint"] in ("L", "R")),
            "n_entry_classify_LR": sum(1 for p in per if p["entry_classify"] in ("L", "R")),
            "n_hint_LR_but_entry_classify_none": sum(1 for p in per if p["hint"] in ("L", "R") and p["entry_classify"] not in ("L", "R")),
            "modes_at_entry": dict(Counter(p["mode"] for p in per))}


if __name__ == "__main__":
    import json
    print(json.dumps(hint_vs_entry_classification(), indent=1))
