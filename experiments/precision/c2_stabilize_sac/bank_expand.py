"""Part B — Expand training-side post-recatch state bank (~200 distinct events)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.oracles.plan_c.dynamic_catch import CatchParams, dynamic_catch_sequence
from data_generation.oracles.plan_c.expert_search import search_catch
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral
from envs.outcomes.ground_drop import arm, latched, restore_state as restore_drop
from envs.step_legal import step_legal
from experiments.precision.c0_standalone_recatch.controller import run_c0
from experiments.precision.c0_standalone_recatch.panel import load_roots
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS
from experiments.precision.c1_causal_interception.controllers import capture_bank_state
from experiments.precision.c1_causal_interception.paths import C1_BANK
from experiments.precision.c1_causal_interception.planner import plan_interception
from experiments.precision.c2_stabilize_sac.paths import C2_BANK, PRIMARY_PHASES
from training.recovery_execution import restore_ballistic

DT = 0.02


def _locked_eval_ics() -> set[str]:
    """C1 eval_donors ICs stay locked — never expand into them for training."""
    meta = C1_BANK / "bank_eval_donors_meta.json"
    # recover ICs from eval bank entries
    p = C1_BANK / "bank_eval_donors.pkl"
    ics = set()
    if p.is_file():
        for e in pickle.loads(p.read_bytes()):
            ic = (e.get("meta") or {}).get("ic_id")
            if ic:
                ics.add(ic)
    return ics


def _train_roots(*, exclude_ics: set[str], limit: int = 40) -> list[dict]:
    sealed = set(SEALED_P64_C_TAGS)
    roots = load_roots(limit=None, seed=5478)
    out = [r for r in roots if r["ic_id"] not in sealed and r["ic_id"] not in exclude_ics]
    # Prefer diversity: mix accepted/non-accepted but all are train-side
    return sorted(out, key=lambda r: r["ic_id"])[:limit]


def _replay_phases(sim, snap, actions: list, meta_base: dict) -> tuple[list[dict], bool]:
    """Return snapshots + whether this trajectory produced a recatch event (first bil)."""
    restore_ballistic(sim, snap)
    restore_drop(sim, None)
    arm(sim)
    entries = []
    saw_first = False
    bil_run = 0.0
    event = False
    for i, a in enumerate(actions):
        step_legal(sim, np.asarray(a, np.float32))
        pb = pad_bilateral(sim)
        if latched(sim):
            break
        if pb["bilateral"] and not saw_first:
            saw_first = True
            event = True
            entries.append(capture_bank_state(sim, meta={**meta_base, "phase": "first_bilateral", "step": i}))
            bil_run = DT
        elif pb["bilateral"]:
            bil_run += DT
            if bil_run < 0.5 and not any(e["meta"]["phase"] == "early_unstable" for e in entries):
                # prefer high v_rel unstable
                from data_generation.oracles.plan_c.future_trajectory import sample_kin

                k = sample_kin(sim)
                vrel = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
                entries.append(capture_bank_state(sim, meta={
                    **meta_base, "phase": "early_unstable", "step": i, "v_rel": vrel,
                }))
            if bil_run + 1e-9 >= 0.5 and not any(e["meta"]["phase"] == "stable_recatch" for e in entries):
                entries.append(capture_bank_state(sim, meta={
                    **meta_base, "phase": "stable_recatch", "step": i, "stable_recatch": True,
                }))
        else:
            bil_run = 0.0
            # recoverable unilateral after contact
            if saw_first and pb["any_pad"] and not any(
                e["meta"]["phase"] == "early_unstable" and e["meta"].get("unilateral") for e in entries
            ):
                entries.append(capture_bank_state(sim, meta={
                    **meta_base, "phase": "early_unstable", "step": i, "unilateral": True,
                    "failed_after_contact": True,
                }))
    if pad_bilateral(sim)["bilateral"] and not latched(sim) and saw_first:
        from data_generation.oracles.plan_c.future_trajectory import hold_action

        for _ in range(5):
            step_legal(sim, hold_action(1.0))
        if pad_bilateral(sim)["bilateral"]:
            entries.append(capture_bank_state(sim, meta={
                **meta_base, "phase": "pre_lift", "stable_recatch": True,
            }))
    for e in entries:
        e["meta"]["airborne_recatch"] = True
        e["meta"].setdefault("failed_after_contact", False)
    return entries, event


def _param_variants(base_t_c: float, base_s: float, rng: np.random.Generator) -> list[CatchParams]:
    """Bounded exploration of catch parameters (not hindsight success selection across physics edits)."""
    out = []
    for t_c in sorted({base_t_c, base_t_c - 0.02, base_t_c + 0.02, base_t_c + 0.04}):
        if t_c < 0.05 or t_c > 0.28:
            continue
        for s in (base_s, 0.0, float(np.clip(base_s + rng.uniform(-0.01, 0.01), -0.03, 0.03))):
            for match in (0.9, 1.05, 1.2):
                for gain in (4.0, 6.0):
                    for wg in (4.0, 7.0):
                        for fc in (0.16, 0.22, 0.30):
                            out.append(CatchParams(
                                open_steps=4,
                                match=float(match),
                                approach_gain=float(gain),
                                brake=0.55,
                                close_vrel_max=0.80,
                                force_close_after_s=float(fc),
                                wrist_gain=float(wg),
                                t_c=float(t_c),
                                s_axial=float(s),
                            ))
    rng.shuffle(out)
    return out[:12]  # bounded per root


def collect_events(sim, roots: list[dict], *, target_events: int = 200, seed: int = 22) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    all_entries: list[dict] = []
    events: list[dict] = []  # one record per distinct recatch event
    traj_ids: set[str] = set()
    donors: set[str] = set()

    # Seed with C1 train bank (re-tag event ids)
    c1_train = C1_BANK / "bank_train_donors.pkl"
    if c1_train.is_file():
        legacy = pickle.loads(c1_train.read_bytes())
        # group by (ic_id, controller) as approximate events
        seen = set()
        for e in legacy:
            meta = dict(e.get("meta") or {})
            ic = meta.get("ic_id", "?")
            ctl = meta.get("controller", "?")
            key = (ic, ctl, meta.get("phase"))
            eid = f"c1_{ic}_{ctl}"
            meta["event_id"] = eid
            meta["donor"] = "train"
            e = dict(e)
            e["meta"] = meta
            all_entries.append(e)
            donors.add(ic)
            if eid not in seen and meta.get("phase") == "first_bilateral":
                seen.add(eid)
                events.append({"event_id": eid, "ic_id": ic, "controller": ctl, "source": "c1"})
                traj_ids.add(eid)

    for root in roots:
        if len(events) >= target_events:
            break
        ic = root["ic_id"]
        snap, ref = root["snap"], root["ref"]
        donors.add(ic)

        # P causal plan + param variants
        restore_ballistic(sim, snap)
        plan = plan_interception(sim, source="causal_P2", future=None)
        base_tc = float(plan["best"]["t_c"]) if plan.get("best") else 0.12
        base_s = float(plan["best"]["s"]) if plan.get("best") else 0.0
        variants = _param_variants(base_tc, base_s, rng)
        if plan.get("params") is not None:
            variants = [plan["params"]] + variants

        for vi, params in enumerate(variants):
            if len(events) >= target_events:
                break
            # cand=None → live intercept from params.t_c / s_axial (no stale privileged grasp)
            catch = dynamic_catch_sequence(sim, snap, ref, params, None, horizon_s=0.70)
            acts = list(catch.get("capture_actions") or [])
            if not acts:
                continue
            eid = f"P_{ic}_v{vi}_t{params.t_c:.2f}_s{params.s_axial:.3f}"
            if eid in traj_ids:
                continue
            meta = {
                "controller": "P", "ic_id": ic, "event_id": eid, "donor": "train",
                "params": {"t_c": params.t_c, "s": params.s_axial, "match": params.match,
                           "approach_gain": params.approach_gain, "wrist_gain": params.wrist_gain,
                           "force_close_after_s": params.force_close_after_s},
            }
            ents, event = _replay_phases(sim, snap, acts, meta)
            if event:
                traj_ids.add(eid)
                events.append({
                    "event_id": eid, "ic_id": ic, "controller": "P",
                    "end_bilateral": bool(catch.get("end_bilateral")),
                    "source": "param_explore",
                })
                all_entries.extend(ents)

        # O search best (one event)
        if len(events) < target_events:
            search = search_catch(sim, snap, ref, rng=rng, max_rollouts=10)
            best = search.get("best")
            if best is not None:
                eid = f"O_{ic}_best"
                if eid not in traj_ids:
                    acts = list(best.get("capture_actions") or [])
                    meta = {"controller": "O", "ic_id": ic, "event_id": eid, "donor": "train"}
                    ents, event = _replay_phases(sim, snap, acts, meta)
                    if event:
                        traj_ids.add(eid)
                        events.append({"event_id": eid, "ic_id": ic, "controller": "O", "source": "search"})
                        all_entries.extend(ents)

        # C0 online (one event if recatch)
        if len(events) < target_events:
            # capture by instrumenting: run_c0 doesn't return actions — use plan+single catch already covered
            # Skip heavy C0 unless needed
            pass

    return {
        "entries": all_entries,
        "events": events,
        "stats": {
            "n_snapshots": len(all_entries),
            "n_events": len(events),
            "n_trajectories": len(traj_ids),
            "n_unique_roots": len({e["ic_id"] for e in events}),
            "n_donors": len(donors),
            "by_controller": {
                c: int(sum(1 for e in events if e["controller"] == c))
                for c in sorted({e["controller"] for e in events})
            },
            "by_phase_snapshots": {
                p: int(sum(1 for e in all_entries if (e.get("meta") or {}).get("phase") == p))
                for p in ("first_bilateral", "early_unstable", "stable_recatch", "pre_lift")
            },
        },
    }


def save_train_bank(payload: dict) -> None:
    C2_BANK.mkdir(parents=True, exist_ok=True)
    (C2_BANK / "bank_train.pkl").write_bytes(pickle.dumps(payload["entries"]))
    (C2_BANK / "events_train.json").write_text(json.dumps(payload["events"], indent=1))
    (C2_BANK / "bank_train_meta.json").write_text(json.dumps(payload["stats"], indent=1))


def copy_locked_eval() -> dict[str, Any]:
    """Copy C1 eval bank into C2 as locked eval (never used for training)."""
    C2_BANK.mkdir(parents=True, exist_ok=True)
    src = C1_BANK / "bank_eval_donors.pkl"
    entries = pickle.loads(src.read_bytes()) if src.is_file() else []
    for e in entries:
        e.setdefault("meta", {})["donor"] = "eval_locked"
    (C2_BANK / "bank_eval_locked.pkl").write_bytes(pickle.dumps(entries))
    meta = {
        "n_snapshots": len(entries),
        "n_events": len({
            ((e.get("meta") or {}).get("ic_id"), (e.get("meta") or {}).get("controller"))
            for e in entries
        }),
        "locked_from": str(src).replace("\\", "/"),
        "by_phase": {
            p: int(sum(1 for e in entries if (e.get("meta") or {}).get("phase") == p))
            for p in ("first_bilateral", "early_unstable", "stable_recatch", "pre_lift")
        },
    }
    (C2_BANK / "bank_eval_locked_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def load_train_bank() -> list[dict]:
    return pickle.loads((C2_BANK / "bank_train.pkl").read_bytes())


def load_eval_bank() -> list[dict]:
    return pickle.loads((C2_BANK / "bank_eval_locked.pkl").read_bytes())


def split_dev_from_train(entries: list[dict], *, frac: float = 0.2, seed: int = 42) -> tuple[list, list]:
    """Donor-disjoint development split from training-side data only."""
    rng = np.random.default_rng(seed)
    ics = sorted({(e.get("meta") or {}).get("ic_id") for e in entries})
    rng.shuffle(ics)
    n_dev = max(1, int(round(len(ics) * frac)))
    dev_ics = set(ics[:n_dev])
    train = [e for e in entries if (e.get("meta") or {}).get("ic_id") not in dev_ics]
    dev = [e for e in entries if (e.get("meta") or {}).get("ic_id") in dev_ics]
    return train, dev


if __name__ == "__main__":
    from envs.simulation.ground_sim import make_ground_sim

    sim, _ = make_ground_sim()
    excl = _locked_eval_ics()
    print("locked eval ics", len(excl), sorted(excl)[:8])
    roots = _train_roots(exclude_ics=excl, limit=36)
    print("train roots", len(roots))
    copy_locked_eval()
    payload = collect_events(sim, roots, target_events=200, seed=22)
    save_train_bank(payload)
    print(json.dumps(payload["stats"], indent=1))
