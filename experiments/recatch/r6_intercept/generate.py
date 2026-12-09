"""Generate strict contact-free detached starts for R6 (measured friction snaps)."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import mujoco
import numpy as np

from data_generation.oracles.plan_c.expert_search import make_ref, physical_root_fingerprint, rebuild_settled_root
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from data_generation.oracles.plan_c.interception import reconstruct_impact_timeline
from envs.simulation.ground_sim import make_ground_sim
from evaluation.success_criteria import contact_summary
from experiments.precision.c0_standalone_recatch.panel import load_roots
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.recatch.r6_intercept.contracts import donor_id, strict_detach_ok
from experiments.recatch.r6_intercept.paths import (
    DETACH_CONFIRM_S,
    MIN_POST_LOSS_FLIGHT_S,
    N_DONORS_TARGET,
    R6_CURR,
    R6_OUT,
    R6_RAW,
)
from experiments.recatch.r6_intercept.snap import make_r6_snap, restore_r6_snap


def _housing(sim) -> int:
    return int(contact_summary(sim).get("housing", 0) or 0)


def is_strict_now(sim) -> tuple[bool, str]:
    pb = pad_bilateral(sim)
    k = sample_kin(sim)
    return strict_detach_ok(
        bilateral=bool(pb["bilateral"]),
        any_pad=bool(pb["any_pad"]),
        housing=_housing(sim),
        obj_z=float(k["obj_z"]),
        v_obj=k["v_obj"],
        force_detached=True,
    )


def openable_probe(sim, *, steps: int = 40) -> dict:
    o0 = float(sample_kin(sim)["opening"])
    for _ in range(steps):
        step_legal_nsub(sim, hold_action(-1.0), 5)
    o1 = float(sample_kin(sim)["opening"])
    return {
        "opening0": o0,
        "opening_after_open_cmd": o1,
        "openable": bool(o1 >= max(o0 + 0.008, 0.030)),
        "delta": float(o1 - o0),
    }


def _set_finger_opening(sim, opening: float) -> None:
    for jn in ("finger_joint1", "finger_joint2"):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        sim.data.qpos[int(sim.model.jnt_qposadr[jid])] = float(opening)
    mujoco.mj_forward(sim.model, sim.data)


def make_openable_variant(sim, base_snap: dict, *, opening: float = 0.016) -> dict:
    """Synthetic jaw assist: same free-object state, fingers set openable. Labeled synthetic."""
    restore_r6_snap(sim, base_snap)
    _set_finger_opening(sim, opening)
    snap = make_r6_snap(sim)
    return snap


def generate_physical(*, n: int = N_DONORS_TARGET, seed: int = 5478) -> dict:
    R6_RAW.mkdir(parents=True, exist_ok=True)
    R6_OUT.mkdir(parents=True, exist_ok=True)
    sealed = set(SEALED_P64_C_TAGS)
    roots = [r for r in load_roots(limit=None, seed=seed) if r["ic_id"] not in sealed]
    sim, _ = make_ground_sim()
    accepted = []
    reject = {
        "no_settled": 0, "no_D": 0, "not_strict_after_restore": 0,
        "short_flight": 0, "dup": 0,
    }
    fps = set()
    t0 = time.time()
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
        ev = tl["events"]
        snaps = tl["snaps"]
        if snaps.get("D") is None:
            reject["no_D"] += 1
            continue
        t_sus = ev.get("first_sustained_loss_t")
        t_g = ev.get("first_ground_drop_t")
        flight = None if (t_g is None or t_sus is None) else float(t_g) - float(t_sus)
        if flight is not None and flight < MIN_POST_LOSS_FLIGHT_S:
            reject["short_flight"] += 1
            continue
        # Re-capture with measured friction at restored D, then audit contact-free
        from training.recovery_execution import restore_ballistic
        restore_ballistic(sim, snaps["D"])
        snap = make_r6_snap(sim)
        restore_r6_snap(sim, snap)
        ok, reason = is_strict_now(sim)
        if not ok:
            reject["not_strict_after_restore"] += 1
            continue
        # Probe openability on a twin restore
        op = openable_probe(sim)
        restore_r6_snap(sim, snap)
        fp = physical_root_fingerprint(cfg, snap)
        if fp in fps:
            reject["dup"] += 1
            continue
        fps.add(fp)
        row = {
            "ic_id": r["ic_id"],
            "donor": r["ic_id"],
            "cfg": cfg,
            "ref": ref,
            "snap": snap,
            "snap_kind": "D_contact_free",
            "force_detached": True,
            "synthetic": False,
            "source": "r6_physical_impact_D",
            "events": {
                "first_ball_contact_t": ev.get("first_ball_contact_t"),
                "first_sustained_loss_t": t_sus,
                "first_ground_drop_t": t_g,
            },
            "fingerprint": fp,
            "openable": bool(op["openable"]),
            "opening0": op["opening0"],
            "eligibility": "strict_contact_free_detach",
        }
        # Always also store an explicitly labeled openable jaw variant for L0/L1
        snap_o = make_openable_variant(sim, snap, opening=0.016)
        restore_r6_snap(sim, snap_o)
        ok_o, reason_o = is_strict_now(sim)
        row_o = {
            **row,
            "ic_id": r["ic_id"] + "__openable",
            "snap": snap_o,
            "synthetic": True,
            "synthetic_kind": "openable_jaw_init",
            "source": "r6_synthetic_openable_jaw",
            "openable": True,
            "opening0": float(sample_kin(sim)["opening"]),
            "parent_ic_id": r["ic_id"],
        }
        if not ok_o:
            row_o = None
        accepted.append(row)
        (R6_RAW / f"{r['ic_id']}__root.pkl").write_bytes(pickle.dumps(row))
        if row_o is not None:
            (R6_RAW / f"{r['ic_id']}__openable.pkl").write_bytes(pickle.dumps(row_o))

    meta = {
        "n_requested": n,
        "n_accepted_physical": len(accepted),
        "n_openable_physical": int(sum(1 for a in accepted if a.get("openable"))),
        "reject": reject,
        "sealed_excluded": True,
        "detach_definition": "no pad, no housing, obj_z>0.08, measured friction snap",
        "wall_s": time.time() - t0,
        "note": (
            "Legal TAU_OPEN=+2 often cannot reopen secure-closed Snap D jaws; "
            "synthetic openable_jaw_init variants are explicitly labeled for L0/L1."
        ),
    }
    (R6_OUT / "generate_meta.json").write_text(json.dumps(meta, indent=1))
    (R6_OUT / "physical_donors.pkl").write_bytes(pickle.dumps(accepted))
    print(json.dumps(meta, indent=1), flush=True)
    return {"meta": meta, "donors": accepted}


def load_openable_variants(physical: list[dict]) -> list[dict]:
    out = []
    for p in physical:
        path = R6_RAW / f"{p['donor']}__openable.pkl"
        if path.is_file():
            out.append(pickle.loads(path.read_bytes()))
    return out


if __name__ == "__main__":
    generate_physical()
