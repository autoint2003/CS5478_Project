"""Matched physical donors: same cfg yields Snap A (impact) and Snap D (detach)."""

from __future__ import annotations

import json
import pickle

from data_generation.oracles.plan_c.expert_search import make_ref, rebuild_settled_root
from data_generation.oracles.plan_c.interception import reconstruct_impact_timeline
from envs.simulation.ground_sim import make_ground_sim
from experiments.precision.c0_standalone_recatch.panel import load_roots
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS
from experiments.recatch.r5_predetach.paths import N_DONORS, R5_OUT


def build_matched(*, n: int = N_DONORS, seed: int = 5478) -> dict:
    R5_OUT.mkdir(parents=True, exist_ok=True)
    sealed = set(SEALED_P64_C_TAGS)
    roots = [r for r in load_roots(limit=None, seed=seed) if r["ic_id"] not in sealed]
    sim, _ = make_ground_sim()
    accepted = []
    reject = {
        "no_settled": 0, "no_A": 0, "no_D": 0, "short_flight": 0, "ground_before_D": 0,
    }
    for r in roots:
        if len(accepted) >= n:
            break
        cfg = r["cfg"]
        if hasattr(sim, "reset"):
            sim.reset()
        pre = rebuild_settled_root(sim, cfg)
        if not pre.get("bilateral"):
            reject["no_settled"] += 1
            continue
        ref = make_ref(sim)
        tl = reconstruct_impact_timeline(sim, cfg=cfg, ball=None, max_s=1.2)
        ev = tl["events"]  # TimelineEvents.__dict__
        snaps = tl["snaps"]
        if snaps.get("A") is None:
            reject["no_A"] += 1
            continue
        if snaps.get("D") is None:
            reject["no_D"] += 1
            continue
        t_sus = ev.get("first_sustained_loss_t")
        t_g = ev.get("first_ground_drop_t")
        t_imp = ev.get("first_ball_contact_t")
        t_dep = ev.get("first_bilateral_depart_t")
        if t_g is not None and t_sus is not None and float(t_g) <= float(t_sus) + 1e-9:
            reject["ground_before_D"] += 1
            continue
        if t_g is not None and t_sus is not None and float(t_g) - float(t_sus) < 0.05:
            reject["short_flight"] += 1
            continue
        accepted.append({
            "ic_id": r["ic_id"],
            "donor": r["ic_id"],
            "cfg": cfg,
            "ref": ref,
            "snap_A": snaps["A"],
            "snap_D": snaps["D"],
            "snap_B": snaps.get("B"),
            "events": {
                "first_ball_contact_t": None if t_imp is None else float(t_imp),
                "first_bilateral_depart_t": None if t_dep is None else float(t_dep),
                "first_sustained_loss_t": None if t_sus is None else float(t_sus),
                "first_ground_drop_t": None if t_g is None else float(t_g),
            },
            "was_accepted_expert": bool(r.get("was_accepted_expert")),
            "role": "diagnostic_exposed",
        })

    meta = {
        "n_requested": n,
        "n_accepted": len(accepted),
        "n_scanned": len(roots),
        "reject": reject,
        "sealed_excluded": True,
        "role": "diagnostic_not_fresh_held_out",
        "matched": "same cfg yields Snap A and Snap D",
    }
    (R5_OUT / "donors.pkl").write_bytes(pickle.dumps(accepted))
    (R5_OUT / "donors_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    return {"meta": meta, "donors": accepted}


def load_donors() -> list[dict]:
    return pickle.loads((R5_OUT / "donors.pkl").read_bytes())


if __name__ == "__main__":
    build_matched()
