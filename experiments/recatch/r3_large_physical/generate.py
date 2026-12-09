"""Part B — New physical donors via original impact pipeline (no policy filter).

Uses diverse_impact_configs + build_physical_root only.
Acceptance = physically valid settled grasp + genuine impact + sustained detach.
Does NOT filter on Oracle, R0, or expert SUCCESS_NEW.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_generation.oracles.plan_c.expert_search import (  # noqa: E402
    diverse_impact_configs,
    make_ref,
    physical_root_fingerprint,
    rebuild_settled_root,
)
from data_generation.oracles.plan_c.interception import reconstruct_impact_timeline  # noqa: E402
from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import ROOT_DIR, SEALED_P64_C_TAGS  # noqa: E402
from experiments.recatch.r3_large_physical.paths import R3_GEN, R3_RAW  # noqa: E402


def choose_detach_snap(snaps: dict):
    """Prefer confirmed bilateral-loss D. Never return impact snap A."""
    if snaps.get("D") is not None:
        return snaps["D"], "D"
    if snaps.get("E") is not None:
        return snaps["E"], "E"
    return None, None


def post_loss_flight_s(t_ground, t_sus):
    """Remaining flight measured from sustained detach, not from impact."""
    if t_ground is None or t_sus is None:
        return None
    return float(t_ground) - float(t_sus)


def historical_fingerprints() -> set[str]:
    fps = set()
    for p in ROOT_DIR.glob("gbi_*__root.pkl"):
        try:
            blob = pickle.loads(p.read_bytes())
        except Exception:
            continue
        fp = blob.get("fingerprint")
        if not fp and blob.get("cfg") and blob.get("snap"):
            fp = physical_root_fingerprint(blob["cfg"], blob["snap"])
        if fp:
            fps.add(fp)
        # also exclude sealed tags by id
        ic = str((blob.get("cfg") or {}).get("config_id") or p.stem.split("__")[0])
        if ic in SEALED_P64_C_TAGS:
            fps.add(f"sealed:{ic}")
    return fps


def load_progress() -> dict:
    p = R3_GEN / "progress.json"
    if p.is_file():
        return json.loads(p.read_text())
    return {
        "attempts": 0,
        "accepted": 0,
        "reject": {
            "no_settled_bilateral": 0,
            "no_ball_contact": 0,
            "no_sustained_loss": 0,
            "no_branch_snap": 0,
            "short_detach_window": 0,
            "duplicate_fingerprint": 0,
            "duplicate_historical": 0,
        },
        "accepted_ids": [],
        "seen_cfg_index": 0,
    }


def generate(*, n_configs: int, seed: int, target_accept: int) -> dict:
    R3_RAW.mkdir(parents=True, exist_ok=True)
    R3_GEN.mkdir(parents=True, exist_ok=True)
    hist = historical_fingerprints()
    prog = load_progress()
    if int(prog.get("seed") or seed) != int(seed):
        # new seed: keep accepted roots, restart config index
        prog["seen_cfg_index"] = 0
        prog["seed"] = seed
        print(json.dumps({"new_seed": seed, "keep_accepted": prog.get("accepted")}), flush=True)
    accepted_fps = set()
    for ic in prog.get("accepted_ids") or []:
        p = R3_RAW / f"{ic}__root.pkl"
        if p.is_file():
            blob = pickle.loads(p.read_bytes())
            if blob.get("fingerprint"):
                accepted_fps.add(blob["fingerprint"])

    print(json.dumps({
        "seed": seed, "n_configs": n_configs, "target_accept": target_accept,
        "historical_fps": len(hist), "already_accepted": len(accepted_fps),
        "note": "physical eligibility only; no oracle/R0/expert filter",
    }), flush=True)

    configs = diverse_impact_configs(n_configs, seed=seed)
    t0 = time.time()
    start_i = int(prog.get("seen_cfg_index") or 0)
    sim, _ = make_ground_sim()

    for i, cfg in enumerate(configs):
        if i < start_i:
            continue
        if prog["accepted"] >= target_accept:
            break
        # unique id namespace so we never collide with historical gbi_XXX names
        cfg = dict(cfg)
        cfg["config_id"] = f"r3_{seed}_{i:04d}"
        prog["attempts"] += 1
        prog["seen_cfg_index"] = i + 1
        pre = rebuild_settled_root(sim, cfg)
        if not pre.get("bilateral"):
            prog["reject"]["no_settled_bilateral"] += 1
            reason = "no_settled_bilateral"
            root = None
        else:
            ref = make_ref(sim)
            tl = reconstruct_impact_timeline(sim, cfg=cfg, ball=None, max_s=1.2)
            ev = tl["events"]
            snaps = tl["snaps"]
            t_imp = ev.get("first_ball_contact_t")
            t_sus = ev.get("first_sustained_loss_t")
            snap, snap_kind = choose_detach_snap(snaps)
            t_g = ev.get("first_ground_drop_t")
            flight = post_loss_flight_s(t_g, t_sus)
            if t_imp is None:
                prog["reject"]["no_ball_contact"] += 1
                reason = "no_ball_contact"
                root = None
            elif t_sus is None:
                prog["reject"]["no_sustained_loss"] += 1
                reason = "no_sustained_loss"
                root = None
            elif snap is None:
                prog["reject"]["no_branch_snap"] += 1
                reason = "no_branch_snap"
                root = None
            elif flight is not None and flight < 0.08:
                # Post-loss flight window before ground (not impact→ground).
                prog["reject"]["short_detach_window"] += 1
                reason = "short_detach_window"
                root = None
            else:
                fp = physical_root_fingerprint(cfg, snap)
                root = {
                    "cfg": dict(cfg),
                    "snap": snap,
                    "snap_kind": snap_kind,
                    "force_detached": True,
                    "ref": ref,
                    "events": ev,
                    "pre": pre,
                    "fingerprint": fp,
                    "slip_s": float(t_sus) - float(t_imp),
                    "airborne_s": flight,
                }
                reason = "candidate"
        if root is None:
            pass
        else:
            fp = root["fingerprint"]
            if fp in hist:
                prog["reject"]["duplicate_historical"] += 1
                reason = "duplicate_historical"
            elif fp in accepted_fps:
                prog["reject"]["duplicate_fingerprint"] += 1
                reason = "duplicate_new"
            else:
                reason = "accepted"
                accepted_fps.add(fp)
                hist.add(fp)
                ic = cfg["config_id"]
                root["cfg"] = cfg
                root["donor"] = ic
                root["source"] = "r3_physical_impact"
                root["eligibility"] = "genuine_detach_physical"
                root["policy_filtered"] = False
                (R3_RAW / f"{ic}__root.pkl").write_bytes(pickle.dumps(root))
                prog["accepted"] += 1
                prog["accepted_ids"].append(ic)
        if prog["attempts"] % 5 == 0 or reason == "accepted":
            row = {
                "i": i, "attempts": prog["attempts"], "accepted": prog["accepted"],
                "reason": reason, "wall_s": time.time() - t0,
                "reject": prog["reject"],
            }
            print(json.dumps(row), flush=True)
            (R3_GEN / "progress.json").write_text(json.dumps(prog, indent=1))

    prog["wall_s"] = time.time() - t0
    prog["seed"] = seed
    prog["n_configs_requested"] = n_configs
    prog["target_accept"] = target_accept
    prog["eligibility_definition"] = (
        "Settled bilateral grasp, ball impact, sustained loss, post-loss flight "
        "before ground >= 0.08s, IC snap = D (confirmed detach) else E (late post-loss), "
        "force_detached=True, unique fingerprint vs historical scale50 roots and sealed P64. "
        "NOT filtered by oracle recatch, R0 success, or expert demonstration. "
        "Does NOT store impact snap A."
    )
    (R3_GEN / "progress.json").write_text(json.dumps(prog, indent=1))
    (R3_GEN / "generation_stats.json").write_text(json.dumps(prog, indent=1))
    print(json.dumps({"done": True, "accepted": prog["accepted"], "attempts": prog["attempts"]}, indent=1), flush=True)
    return prog


if __name__ == "__main__":
    n = 800
    seed = 20261206
    target = 384  # minimum: 256 train + 64 dev + 64 test
    for a in sys.argv[1:]:
        if a.startswith("--n="):
            n = int(a.split("=")[1])
        elif a.startswith("--seed="):
            seed = int(a.split("=")[1])
        elif a.startswith("--target="):
            target = int(a.split("=")[1])
    generate(n_configs=n, seed=seed, target_accept=target)
