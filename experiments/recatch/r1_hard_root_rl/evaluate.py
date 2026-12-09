"""Parts F–G — Hard-root + final physical evaluation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.evaluate import _agg, paired, run_p, run_r0  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import GAMMA  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import (  # noqa: E402
    EVAL_ROOTS_TARGET,
    R0_FROZEN,
    R0_FROZEN_COPY,
    R1_CKPT,
    R1_OUT,
)


def _exclude_all() -> set[str]:
    ex = set(SEALED_P64_C_TAGS)
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            for e in load_split(lv, sp):
                ex.add(e["ic_id"])
                ex.add(e.get("donor", e["ic_id"]))
    for e in load_collision():
        ex.add(e["ic_id"])
        ex.add(e.get("donor", e["ic_id"]))
    # regression panel
    reg = R1_OUT / "regression_fresh64.json"
    if reg.is_file():
        ex |= set(json.loads(reg.read_text())["ics"])
    return ex


def lock_new_eval_panel(*, n: int = EVAL_ROOTS_TARGET, seed: int = 9177) -> dict:
    """New locked unselected donor-disjoint physical panel (≥64 if feasible)."""
    ex = _exclude_all()
    roots = load_roots(limit=None, seed=seed)
    cand = [
        r for r in roots
        if r["ic_id"] not in ex and not r.get("was_accepted_expert")
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    # one root per donor (= ic_id here)
    out_entries = []
    for r in cand:
        if len(out_entries) >= n:
            break
        out_entries.append({
            "ic_id": r["ic_id"],
            "donor": r["ic_id"],
            "snap": r["snap"],
            "ref": r["ref"],
            "synthetic": False,
            "force_detached": False,
            "source": "r1_locked_physical",
        })
    meta = {
        "seed": seed,
        "n_requested": n,
        "n_available": len(cand),
        "n_locked": len(out_entries),
        "ics": [e["ic_id"] for e in out_entries],
        "limitation": None if len(out_entries) >= n else (
            f"Only {len(out_entries)} independent unselected donor-disjoint roots remain "
            f"after excluding curriculum, collision, regression-fresh64, and sealed P64; "
            f"not relabeling exposed roots as fresh."
        ),
        "sealed_p64": "never_accessed",
    }
    (R1_OUT / "eval_panel_locked.json").write_text(json.dumps(meta, indent=1))
    return {"meta": meta, "entries": out_entries}


def load_agent(path: Path, device: str) -> SACAgent | None:
    if not path or not Path(path).is_file():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    agent = SACAgent(SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA), device=device)
    agent.load(str(path), load_optim=False)
    return agent


def difficulty_buckets(entries: list[dict]) -> dict[str, list[dict]]:
    """Classify physical roots by feature difficulty (diagnostic groups)."""
    buckets = {
        "near_gripper": [],
        "high_v_rel": [],
        "high_w_rel": [],
        "large_displacement": [],
        "short_ttg": [],
        "full_genuine_collision": [],
    }
    for e in entries:
        f = e.get("features") or {}
        dist = float(f.get("dist_capture", 0.05))
        vr = float(f.get("v_rel", 0.5))
        wr = float(f.get("w_rel", 0.5))
        tg = float(f.get("t_ground", 1.0))
        buckets["full_genuine_collision"].append(e)
        if dist < 0.04:
            buckets["near_gripper"].append(e)
        if vr > 0.9:
            buckets["high_v_rel"].append(e)
        if wr > 2.0:
            buckets["high_w_rel"].append(e)
        if dist > 0.08:
            buckets["large_displacement"].append(e)
        if tg < 0.35:
            buckets["short_ttg"].append(e)
    return buckets


def attach_features(entries: list[dict]) -> list[dict]:
    """Compute basic features from snap if missing (lightweight)."""
    from data_generation.oracles.plan_c.future_trajectory import PINCH_Z, sample_kin
    from training.recovery_execution import restore_ballistic
    sim, _ = make_ground_sim()
    out = []
    for e in entries:
        if e.get("features"):
            out.append(e)
            continue
        restore_ballistic(sim, e["snap"])
        k = sample_kin(sim)
        pinch = k["p_hand"] + k["R_hand"] @ np.array([0.0, 0.0, PINCH_Z])
        dist = float(np.linalg.norm(k["p_obj"] - pinch))
        vr = float(np.linalg.norm(k["v_obj"] - k["v_hand"]))
        wr = float(np.linalg.norm(k["w_obj"] - k["w_hand"]))
        # rough TTG: z / max(-vz, eps)
        vz = float(k["v_obj"][2])
        z = float(k["p_obj"][2])
        tg = max(z - 0.02, 0.0) / max(-vz, 1e-3) if vz < 0 else 2.0
        ee = dict(e)
        ee["features"] = {"dist_capture": dist, "v_rel": vr, "w_rel": wr, "t_ground": tg}
        out.append(ee)
    return out


def eval_policy_on(env, agent, entries, arm_name: str) -> list[dict]:
    rows = run_r0(env, agent, entries)
    for r in rows:
        r["arm"] = arm_name
    return rows


def select_best_continue_ckpt(arm: str) -> Path | None:
    best = R1_CKPT / f"r1_{arm}_best.pt"
    last = R1_CKPT / f"r1_{arm}_last.pt"
    if best.is_file():
        return best
    if last.is_file():
        return last
    return None


def run_final_eval() -> dict:
    R1_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    locked = lock_new_eval_panel()
    entries = attach_features(locked["entries"])

    # regression panel
    reg_meta = json.loads((R1_OUT / "regression_fresh64.json").read_text()) if (R1_OUT / "regression_fresh64.json").is_file() else None
    from experiments.recatch.r0_direct_rl.evaluate import fresh_roots
    reg_entries = []
    if reg_meta:
        # rebuild snaps via fresh_roots with same exclude as R0 evaluate.main
        ex = set()
        for lv in ("L0", "L1", "L2", "L3"):
            for sp in ("train", "dev", "hold"):
                ex |= {e.get("donor", e["ic_id"]) for e in load_split(lv, sp)}
        ex |= {e.get("donor", e["ic_id"]) for e in load_collision()}
        # Also exclude arm-C physical expand donors if recorded
        exp_p = R1_OUT / "physical_expand.json"
        if exp_p.is_file():
            try:
                blob = json.loads(exp_p.read_text())
                ents = blob if isinstance(blob, list) else blob.get("entries") or blob.get("ics") or []
                for e in ents:
                    if isinstance(e, dict):
                        ex.add(e.get("donor", e.get("ic_id")))
                    elif isinstance(e, str):
                        ex.add(e)
            except Exception:
                pass
        # exclude phys-dev holdout used for B/C selection
        from experiments.recatch.r1_hard_root_rl.continue_train import phys_dev_donors
        ex |= phys_dev_donors()
        reg_entries = fresh_roots(ex, 64)

    # collision-start vs genuine-detach: use collision list vs force_detached curriculum
    # Drop phys-dev donors so checkpoint-selection panel is not reused as a decision metric.
    from experiments.recatch.r1_hard_root_rl.continue_train import phys_dev_donors
    _pdev = phys_dev_donors()
    coll = [
        e for e in load_collision()
        if not e.get("synthetic") and e.get("donor", e["ic_id"]) not in _pdev
    ][:32]
    detach = []
    for lv in ("L1", "L2", "L3"):
        for e in load_split(lv, "hold"):
            if e.get("synthetic"):
                continue
            if e.get("force_detached") or e.get("source") == "staged_detach":
                detach.append(e)
    # unique
    seen = set()
    detach_u = []
    for e in detach:
        d = e.get("donor", e["ic_id"])
        if d not in seen:
            seen.add(d)
            detach_u.append(e)

    arms = {
        "P": None,
        "R0": R0_FROZEN_COPY if R0_FROZEN_COPY.is_file() else R0_FROZEN,
        "R0_seed21": R1_CKPT / "r0_replica_seed21_best.pt",
        "R0_seed22": R1_CKPT / "r0_replica_seed22_best.pt",
        "R1_B": select_best_continue_ckpt("B"),
        "R1_C": select_best_continue_ckpt("C"),
    }
    # drop missing replicas
    arms = {k: v for k, v in arms.items() if k == "P" or (v is not None and Path(v).is_file())}

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)

    panels = {
        "locked_fresh": entries,
        "regression_fresh64": reg_entries,
        "collision_start": coll,
        "genuine_detach_hold": detach_u[:32],
    }

    results = {"arms": {k: (None if v is None else str(v).replace("\\", "/")) for k, v in arms.items()}, "panels": {}}
    agents = {}
    for name, path in arms.items():
        if name == "P":
            continue
        agents[name] = load_agent(Path(path), device)

    for pname, ents in panels.items():
        if not ents:
            results["panels"][pname] = {"n": 0}
            continue
        by = {}
        for e in ents:
            by.setdefault(e["ic_id"], e)
        ents = list(by.values())
        print(json.dumps({"panel": pname, "n": len(ents)}), flush=True)
        panel_out = {"n": len(ents)}
        p_rows = run_p(sim, ents)
        panel_out["P"] = _agg(p_rows)
        panel_out["P_rows"] = p_rows
        for aname, agent in agents.items():
            rows = eval_policy_on(env, agent, ents, aname)
            panel_out[aname] = _agg(rows)
            panel_out[f"{aname}_rows"] = rows
            panel_out[f"paired_surv_P_vs_{aname}"] = paired(p_rows, rows, "survival_12s")
            if "R0" in agents and aname != "R0":
                panel_out[f"paired_surv_R0_vs_{aname}"] = paired(panel_out.get("R0_rows") or [], rows, "survival_12s")
        # strip full rows from summary later; keep compact rates
        results["panels"][pname] = panel_out
        compact = {k: v for k, v in panel_out.items() if not k.endswith("_rows")}
        print(json.dumps({"panel": pname, **{k: compact[k] for k in compact if k != "n"}}, default=str)[:2000], flush=True)

    # difficulty breakdown on locked panel for R0 / R1_C
    if entries:
        bucks = difficulty_buckets(entries)
        diff = {}
        for bname, bents in bucks.items():
            if not bents:
                diff[bname] = {"n": 0}
                continue
            diff[bname] = {"n": len(bents)}
            for aname in ("R0", "R1_B", "R1_C"):
                if aname not in agents:
                    continue
                rows = eval_policy_on(env, agents[aname], bents, aname)
                diff[bname][aname] = _agg(rows)
        results["difficulty_groups"] = diff

    # write compact (drop row dumps to separate file)
    rows_dump = {}
    compact_results = {"arms": results["arms"], "locked_meta": locked["meta"], "panels": {}, "difficulty_groups": results.get("difficulty_groups")}
    for pname, panel in results["panels"].items():
        rows_dump[pname] = {k: v for k, v in panel.items() if k.endswith("_rows")}
        compact_results["panels"][pname] = {k: v for k, v in panel.items() if not k.endswith("_rows")}
    (R1_OUT / "eval_rows.json").write_text(json.dumps(rows_dump, indent=1, default=str))
    (R1_OUT / "eval_summary.json").write_text(json.dumps(compact_results, indent=1, default=str))
    print(json.dumps({"wrote": "eval_summary.json", "n_locked": locked["meta"]["n_locked"]}, indent=1))
    return compact_results


if __name__ == "__main__":
    run_final_eval()
