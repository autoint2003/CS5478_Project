"""Repair existing R3 raw roots: replace impact snap A with detach D/E.

Re-runs reconstruct_impact_timeline from stored cfg; drops roots that fail
the corrected post-loss flight window. Does not touch sealed P64.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_generation.oracles.plan_c.expert_search import (  # noqa: E402
    make_ref,
    physical_root_fingerprint,
    rebuild_settled_root,
)
from data_generation.oracles.plan_c.interception import reconstruct_impact_timeline  # noqa: E402
from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r3_large_physical.paths import R3_GEN, R3_OUT, R3_RAW  # noqa: E402


def repair(*, dry_run: bool = False) -> dict:
    R3_OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(R3_RAW.glob("r3_*__root.pkl"))
    sim, _ = make_ground_sim()
    stats = {
        "n_in": len(paths),
        "ok_D": 0,
        "ok_E": 0,
        "dropped": {},
        "kept_ids": [],
        "dry_run": dry_run,
    }
    t0 = time.time()
    for p in paths:
        blob = pickle.loads(p.read_bytes())
        cfg = blob.get("cfg")
        ic = blob.get("donor") or p.name.split("__")[0]
        if not cfg:
            stats["dropped"]["no_cfg"] = stats["dropped"].get("no_cfg", 0) + 1
            if not dry_run:
                p.unlink(missing_ok=True)
            continue
        pre = rebuild_settled_root(sim, cfg)
        if not pre.get("bilateral"):
            stats["dropped"]["no_settled_bilateral"] = stats["dropped"].get("no_settled_bilateral", 0) + 1
            if not dry_run:
                p.unlink(missing_ok=True)
            continue
        ref = make_ref(sim)
        tl = reconstruct_impact_timeline(sim, cfg=cfg, ball=None, max_s=1.2)
        ev = tl["events"]
        snaps = tl["snaps"]
        t_imp = ev.get("first_ball_contact_t")
        t_sus = ev.get("first_sustained_loss_t")
        t_g = ev.get("first_ground_drop_t")
        if snaps.get("D") is not None:
            snap, kind = snaps["D"], "D"
        elif snaps.get("E") is not None:
            snap, kind = snaps["E"], "E"
        else:
            snap, kind = None, None
        reason = None
        if t_imp is None:
            reason = "no_ball_contact"
        elif t_sus is None:
            reason = "no_sustained_loss"
        elif snap is None:
            reason = "no_branch_snap"
        elif t_g is not None and float(t_g) - float(t_sus) < 0.08:
            reason = "short_detach_window"
        if reason:
            stats["dropped"][reason] = stats["dropped"].get(reason, 0) + 1
            if not dry_run:
                p.unlink(missing_ok=True)
            continue
        fp = physical_root_fingerprint(cfg, snap)
        blob.update({
            "snap": snap,
            "snap_kind": kind,
            "force_detached": True,
            "ref": ref,
            "events": ev,
            "pre": pre,
            "fingerprint": fp,
            "slip_s": float(t_sus) - float(t_imp),
            "airborne_s": None if t_g is None else float(t_g) - float(t_sus),
            "eligibility": "genuine_detach_physical",
            "repaired_snap": True,
        })
        if kind == "D":
            stats["ok_D"] += 1
        else:
            stats["ok_E"] += 1
        stats["kept_ids"].append(ic)
        if not dry_run:
            p.write_bytes(pickle.dumps(blob))
        if (stats["ok_D"] + stats["ok_E"]) % 25 == 0:
            print(json.dumps({
                "progress": stats["ok_D"] + stats["ok_E"],
                "dropped": stats["dropped"],
                "wall_s": time.time() - t0,
            }), flush=True)

    stats["n_kept"] = stats["ok_D"] + stats["ok_E"]
    stats["wall_s"] = time.time() - t0
    out = R3_GEN / "repair_snaps.json"
    out.write_text(json.dumps(stats, indent=1))
    # refresh progress accepted list to repaired set
    if not dry_run:
        prog_p = R3_GEN / "progress.json"
        if prog_p.is_file():
            prog = json.loads(prog_p.read_text())
            prog["accepted"] = stats["n_kept"]
            prog["accepted_ids"] = list(stats["kept_ids"])
            prog["repaired_snap"] = True
            prog_p.write_text(json.dumps(prog, indent=1))
    print(json.dumps({k: stats[k] for k in (
        "n_in", "n_kept", "ok_D", "ok_E", "dropped", "wall_s", "dry_run"
    )}, indent=1), flush=True)
    return stats


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    repair(dry_run=dry)
