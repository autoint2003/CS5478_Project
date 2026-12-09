"""Generate genuine Strict-D donors preferring non-penetrated finger states.

Does NOT clip finger qpos. Prefer the earliest contact-free confirmed-detach
frame with finger qpos >= 0 when available in the impact timeline buffer.
Falls back to raw Snap D (may be soft-penetrated) and labels it.
"""

from __future__ import annotations

import json
import pickle
import time
from collections import Counter, deque

import mujoco
import numpy as np

from data_generation.oracles.plan_c.expert_search import physical_root_fingerprint, rebuild_settled_root
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from data_generation.oracles.plan_c.interception import reconstruct_impact_timeline
from envs.simulation.ground_sim import make_ground_sim
from evaluation.success_criteria import contact_summary
from experiments.precision.c0_standalone_recatch.panel import load_roots
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS
from experiments.precision.c1_causal_interception.step_hz import step_legal_nsub
from experiments.recatch.r6_intercept.contracts import strict_detach_ok
from experiments.recatch.r6_intercept.snap import make_r6_snap, restore_r6_snap
from experiments.recatch.r8_extend.paths import (
    MIN_POST_LOSS_FLIGHT_S,
    N_DONORS_TRAIN_TARGET,
    N_TEST_FRESH,
    R6_CURR,
    R8_CURR,
    R8_OUT,
    R8_RAW,
)
from training.recovery_execution import restore_ballistic


def _finger_qpos(sim) -> tuple[float, float]:
    qs = []
    for jn in ("finger_joint1", "finger_joint2"):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qs.append(float(sim.data.qpos[int(sim.model.jnt_qposadr[jid])]))
    return qs[0], qs[1]


def _strict_now(sim) -> tuple[bool, str]:
    pb = pad_bilateral(sim)
    k = sample_kin(sim)
    return strict_detach_ok(
        bilateral=bool(pb["bilateral"]),
        any_pad=bool(pb["any_pad"]),
        housing=int(contact_summary(sim).get("housing", 0) or 0),
        obj_z=float(k["obj_z"]),
        v_obj=k["v_obj"],
        force_detached=True,
    )


def _capture_buffered_detach(sim, cfg) -> dict | None:
    """Re-simulate impact; buffer contact-free frames; pick non-penetrated if possible."""
    pre = rebuild_settled_root(sim, cfg)
    if not pre.get("bilateral"):
        return None
    tl = reconstruct_impact_timeline(sim, cfg=cfg, ball=None, max_s=1.2)
    ev = tl["events"]
    snaps = tl["snaps"]
    if snaps.get("D") is None:
        return None
    t_sus = ev.get("first_sustained_loss_t")
    t_g = ev.get("first_ground_drop_t")
    flight = None if (t_g is None or t_sus is None) else float(t_g) - float(t_sus)
    if flight is not None and flight < MIN_POST_LOSS_FLIGHT_S:
        return None

    rebuild_settled_root(sim, cfg)
    buf: deque = deque(maxlen=2000)
    none_bil_run = 0.0
    t0 = float(sim.data.time)
    max_s = 1.2
    chosen = None
    # 2 ms physics steps while buffering so we catch pre-penetration contact-free frames.
    dt = float(sim.model.opt.timestep)
    while float(sim.data.time) - t0 < max_s:
        step_legal_nsub(sim, hold_action(1.0), 1)
        tr = float(sim.data.time) - t0
        pb = pad_bilateral(sim)
        cs = contact_summary(sim)
        bil = bool(pb["bilateral"])
        any_pad = bool(pb["any_pad"])
        housing = int(cs.get("housing", 0) or 0)
        if not bil and not any_pad and housing == 0:
            none_bil_run += dt
            q1, q2 = _finger_qpos(sim)
            buf.append({
                "t": tr,
                "snap": make_r6_snap(sim),
                "q1": q1,
                "q2": q2,
                "legal_fingers": bool(q1 >= -1e-9 and q2 >= -1e-9),
                "opening": float(sample_kin(sim)["opening"]),
            })
            if none_bil_run + 1e-12 >= 0.020 and chosen is None:
                # Earliest legal frame inside the just-confirmed contact-free window.
                window = [b for b in buf if b["t"] >= tr - none_bil_run - 1e-9]
                legal = [b for b in window if b["legal_fingers"]]
                if legal:
                    pick = legal[0]
                    remain = None if t_g is None else float(t_g) - float(pick["t"])
                    if remain is None or remain >= MIN_POST_LOSS_FLIGHT_S:
                        chosen = {**pick, "source_note": "buffered_legal_detach"}
                if chosen is None:
                    q1, q2 = _finger_qpos(sim)
                    chosen = {
                        "t": tr,
                        "snap": make_r6_snap(sim),
                        "q1": q1,
                        "q2": q2,
                        "legal_fingers": bool(q1 >= -1e-9 and q2 >= -1e-9),
                        "opening": float(sample_kin(sim)["opening"]),
                        "source_note": "confirm_may_penetrate",
                    }
        else:
            none_bil_run = 0.0
        if t_g is not None and tr >= float(t_g):
            break
        if chosen is not None and none_bil_run >= 0.020 and tr > float(chosen["t"]) + 0.05:
            break

    if chosen is None:
        restore_ballistic(sim, snaps["D"])
        q1, q2 = _finger_qpos(sim)
        chosen = {
            "t": t_sus,
            "snap": make_r6_snap(sim),
            "q1": q1,
            "q2": q2,
            "legal_fingers": bool(q1 >= -1e-9 and q2 >= -1e-9),
            "opening": float(sample_kin(sim)["opening"]),
            "source_note": "timeline_D_fallback",
        }
    return {"chosen": chosen, "events": ev, "flight": flight}


def generate_physical(*, n: int = N_DONORS_TRAIN_TARGET, seed: int = 5478) -> dict:
    R8_RAW.mkdir(parents=True, exist_ok=True)
    R8_OUT.mkdir(parents=True, exist_ok=True)
    sealed = set(SEALED_P64_C_TAGS)
    # Freeze R6/R7 phys_dev donors out of the new train/test pools (matched eval stays fixed).
    meta6 = json.loads((R6_CURR / "meta.json").read_text()) if (R6_CURR / "meta.json").is_file() else {}
    exclude = set(meta6.get("dev_ids") or []) | sealed

    roots = [r for r in load_roots(limit=None, seed=seed) if r["ic_id"] not in sealed]
    sim, _ = make_ground_sim()
    accepted = []
    reject: Counter = Counter()
    fps = set()
    t0 = time.time()
    for r in roots:
        if len(accepted) >= n:
            break
        if r["ic_id"] in exclude:
            reject["excluded_dev"] += 1
            continue
        cfg = r["cfg"]
        if hasattr(sim, "reset"):
            sim.reset()
        try:
            got = _capture_buffered_detach(sim, cfg)
        except Exception:
            reject["exception"] += 1
            continue
        if got is None:
            reject["no_detach"] += 1
            continue
        ch = got["chosen"]
        snap = ch["snap"]
        restore_r6_snap(sim, snap)
        ok, reason = _strict_now(sim)
        if not ok:
            reject[f"not_strict:{reason}"] += 1
            continue
        fp = physical_root_fingerprint(cfg, snap)
        if fp in fps:
            reject["dup"] += 1
            continue
        fps.add(fp)
        row = {
            "ic_id": r["ic_id"],
            "donor": r["ic_id"],
            "cfg": cfg,
            "snap": snap,
            "snap_kind": "D_buffered_prefer_legal_fingers",
            "force_detached": True,
            "synthetic": False,
            "source": "r8_physical_impact",
            "level": "L2",
            "events": {
                "first_sustained_loss_t": got["events"].get("first_sustained_loss_t"),
                "first_ground_drop_t": got["events"].get("first_ground_drop_t"),
                "chosen_t": ch.get("t"),
            },
            "fingerprint": fp,
            "finger_q": [ch["q1"], ch["q2"]],
            "legal_fingers": bool(ch["legal_fingers"]),
            "opening0": float(ch["opening"]),
            "soft_penetrated": not bool(ch["legal_fingers"]),
            "source_note": ch.get("source_note"),
            "eligibility": "strict_contact_free_detach",
            "flight": got.get("flight"),
        }
        accepted.append(row)
        (R8_RAW / f"{r['ic_id']}__root.pkl").write_bytes(pickle.dumps(row))

    meta = {
        "n_requested": n,
        "n_accepted": len(accepted),
        "n_legal_fingers": int(sum(1 for a in accepted if a.get("legal_fingers"))),
        "n_soft_penetrated": int(sum(1 for a in accepted if a.get("soft_penetrated"))),
        "reject": dict(reject),
        "sealed_excluded": True,
        "no_qpos_clip": True,
        "wall_s": time.time() - t0,
    }
    (R8_OUT / "generate_meta.json").write_text(json.dumps(meta, indent=1))
    (R8_OUT / "physical_donors.pkl").write_bytes(pickle.dumps(accepted))
    print(json.dumps(meta, indent=1), flush=True)
    return {"meta": meta, "donors": accepted}


def build_r8_pools(*, seed: int = 20) -> dict:
    """Build R8 curriculum pools: reuse R6 staged L0/L1; expand physical L2 train; fresh test."""
    R8_CURR.mkdir(parents=True, exist_ok=True)
    # Reuse staged openable from R6 to avoid forgetting
    L0_train = pickle.loads((R6_CURR / "L0_train.pkl").read_bytes())
    L1_train = pickle.loads((R6_CURR / "L1_train.pkl").read_bytes())
    phys_dev = pickle.loads((R6_CURR / "phys_dev.pkl").read_bytes())
    openable_dev = pickle.loads((R6_CURR / "openable_dev.pkl").read_bytes())
    meta6 = json.loads((R6_CURR / "meta.json").read_text())
    dev_ids = set(meta6.get("dev_ids") or [])
    old_test = set(meta6.get("test_ids") or [])

    donors_path = R8_OUT / "physical_donors.pkl"
    if not donors_path.is_file():
        generate_physical(n=N_DONORS_TRAIN_TARGET)
    physical = pickle.loads(donors_path.read_bytes())

    # Prefer legal-finger donors; hold out an independent test split first.
    cands = [e for e in physical if e["donor"] not in dev_ids]
    cands.sort(key=lambda e: (not e.get("legal_fingers"), e.get("donor")))
    # Fresh test: no overlap with train/dev/old R6 test when possible
    test_cands = [e for e in cands if e["donor"] not in old_test]
    if len(test_cands) < N_TEST_FRESH:
        test_cands = list(cands)
    phys_test = test_cands[:N_TEST_FRESH]
    test_ids = {e["donor"] for e in phys_test}
    train_phys = [e for e in cands if e["donor"] not in test_ids]
    # Explicit write-time joint-limit projection for soft-penetrated TRAIN donors only.
    # Not applied in env.reset; not applied to independent phys_test (raw).
    from experiments.recatch.r7_open_audit.finger_fix import project_fingers_legal
    sim, _ = make_ground_sim()
    L2_train = []
    n_proj = 0
    for e in train_phys:
        e = dict(e)
        e["level"] = "L2"
        if e.get("soft_penetrated") or not e.get("legal_fingers", True):
            restore_r6_snap(sim, e["snap"])
            project_fingers_legal(sim, clear_close_latch=True)
            e["snap"] = make_r6_snap(sim)
            e["legal_fingers"] = True
            e["soft_penetrated"] = False
            e["joint_limit_projected_at_write"] = True
            e["opening0"] = float(sample_kin(sim)["opening"])
            e["source_note"] = "write_time_joint_limit_projection"
            n_proj += 1
        else:
            e["joint_limit_projected_at_write"] = False
        L2_train.append(e)

    def dump(name, rows):
        (R8_CURR / name).write_bytes(pickle.dumps(rows))

    dump("L0_train.pkl", L0_train)
    dump("L1_train.pkl", L1_train)
    dump("L2_train.pkl", L2_train)
    dump("phys_dev.pkl", phys_dev)  # same 23 R6/R7 Strict-D for paired curves (raw)
    dump("openable_dev.pkl", openable_dev)
    dump("phys_test.pkl", phys_test)  # raw — no artificial correction

    legal_dev = [e for e in physical if e["donor"] in dev_ids and e.get("legal_fingers")]
    dump("phys_dev_legal.pkl", legal_dev)

    meta = {
        "seed": seed,
        "L0_train": len(L0_train),
        "L1_train": len(L1_train),
        "L2_train": len(L2_train),
        "L2_train_legal_fingers": int(sum(1 for e in L2_train if e.get("legal_fingers"))),
        "L2_train_write_projected": n_proj,
        "phys_dev": len(phys_dev),
        "phys_test": len(phys_test),
        "phys_test_legal": int(sum(1 for e in phys_test if e.get("legal_fingers"))),
        "phys_dev_legal": len(legal_dev),
        "env_reset_qpos_clip": False,
        "train_write_time_projection_for_soft_penetrated": True,
        "test_raw_no_correction": True,
        "dev_ids_frozen_from_r6": sorted(dev_ids),
    }
    (R8_CURR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    return meta


if __name__ == "__main__":
    build_r8_pools()
