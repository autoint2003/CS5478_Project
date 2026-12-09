"""Part H — Final evaluation after checkpoint selection."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.recatch.r0_direct_rl.curriculum import load_collision, load_split  # noqa: E402
from experiments.recatch.r0_direct_rl.env import DirectRecatchEnv  # noqa: E402
from experiments.recatch.r0_direct_rl.evaluate import _agg, fresh_roots, paired, run_p, run_r0  # noqa: E402
from experiments.recatch.r0_direct_rl.obs import OBS_DIM  # noqa: E402
from experiments.recatch.r0_direct_rl.paths import GAMMA  # noqa: E402
from experiments.recatch.r0_direct_rl.sac import SACAgent, SACConfig  # noqa: E402
from experiments.recatch.r1_hard_root_rl.paths import R1_CKPT, R1_OUT  # noqa: E402
from experiments.recatch.r2_conservative_ft.donors import load_partition  # noqa: E402
from experiments.recatch.r2_conservative_ft.paths import R0_CKPT, R2_CKPT, R2_FROZEN, R2_OUT  # noqa: E402


def _agent(path: Path, device: str) -> SACAgent | None:
    if not path or not Path(path).is_file():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    ag = SACAgent(SACConfig(obs_dim=int(blob["cfg"].get("obs_dim", OBS_DIM)), act_dim=7, gamma=GAMMA), device=device)
    ag.load(str(path), load_optim=False, load_replay=False)
    ag.freeze_obs_norm = True
    return ag


def select_checkpoint() -> dict:
    """Choose among frozen R0 and fine-tuned bests by phys-dev primary objective."""
    part = load_partition()
    phys_dev = part["phys_dev"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)

    candidates = {"A_frozen_R0": R2_FROZEN}
    for arm in ("B", "C", "D", "E"):
        p = R2_CKPT / f"r2_{arm}_best.pt"
        meta = R2_OUT / f"continue_{arm}.json"
        if p.is_file():
            # if training said best is frozen, still include path but score via eval
            candidates[f"R2_{arm}"] = p

    scores = {}
    from experiments.recatch.r0_direct_rl.train import eval_panel
    for name, path in candidates.items():
        ag = _agent(Path(path), device)
        if ag is None:
            continue
        ev = eval_panel(env, ag, phys_dev)
        scores[name] = {
            "path": str(path).replace("\\", "/"),
            "survival_12s": float(ev.get("survival_12s") or 0),
            "airborne_recatch": float(ev.get("airborne_recatch") or 0),
            "stable_recatch": float(ev.get("stable_recatch") or 0),
            "n": ev.get("n"),
        }
    # primary: unconditional survival; prefer frozen on ties
    best_name = "A_frozen_R0"
    best = scores.get(best_name, {"survival_12s": -1})
    for name, sc in scores.items():
        if sc["survival_12s"] > best["survival_12s"] + 1e-12:
            best_name, best = name, sc
        elif abs(sc["survival_12s"] - best["survival_12s"]) <= 1e-12 and name == "A_frozen_R0":
            best_name, best = name, sc
    sel = R2_CKPT / "r2_selected.pt"
    shutil.copy2(best["path"], sel)
    out = {"selected": best_name, "scores": scores, "selected_path": str(sel).replace("\\", "/")}
    (R2_OUT / "checkpoint_selection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return out


def run_final() -> dict:
    R2_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    selection = select_checkpoint()
    part = load_partition()

    arms = {
        "P": None,
        "R0": R2_FROZEN,
        "R0_seed21": R1_CKPT / "r0_replica_seed21_best.pt",
        "R0_seed22": R1_CKPT / "r0_replica_seed22_best.pt",
        "R2": R2_CKPT / "r2_selected.pt",
    }
    arms = {k: v for k, v in arms.items() if k == "P" or (v is not None and Path(v).is_file())}

    # regression fresh64 — exclude by donor lineage
    ex = set()
    for lv in ("L0", "L1", "L2", "L3"):
        for sp in ("train", "dev", "hold"):
            ex |= {e.get("donor", e["ic_id"]) for e in load_split(lv, sp)}
    ex |= {e.get("donor", e["ic_id"]) for e in load_collision()}
    train_donors = {e.get("donor", e["ic_id"]) for e in part.get("train_pool") or []}
    dev_donors = set(part.get("dev_donors") or [])
    ex |= train_donors | dev_donors
    reg = fresh_roots(ex, 64)
    # collision panel must not reuse train/dev donors (those leak into Q4 otherwise)
    coll = [
        e for e in load_collision()
        if not e.get("synthetic")
        and e.get("donor", e["ic_id"]) not in train_donors
        and e.get("donor", e["ic_id"]) not in dev_donors
    ][:32]
    locked = part["locked_eval"]

    panels = {
        "locked_eval": locked,
        "regression_fresh64": reg,
        "collision_start": coll,
    }

    sim, _ = make_ground_sim()
    env = DirectRecatchEnv(sim, run_survival=True, short_hold_proxy=False)
    agents = {n: _agent(Path(p), device) for n, p in arms.items() if n != "P"}

    results = {
        "selection": selection,
        "locked_meta": part["meta"],
        "arms": {k: (None if v is None else str(v).replace("\\", "/")) for k, v in arms.items()},
        "panels": {},
    }
    for pname, ents in panels.items():
        if not ents:
            results["panels"][pname] = {"n": 0}
            continue
        by = {}
        for e in ents:
            by.setdefault(e["ic_id"], e)
        ents = list(by.values())
        print(json.dumps({"panel": pname, "n": len(ents)}), flush=True)
        p_rows = run_p(sim, ents)
        panel = {"n": len(ents), "P": _agg(p_rows)}
        arm_rows = {}
        for aname, ag in agents.items():
            rows = run_r0(env, ag, ents)
            for r in rows:
                r["arm"] = aname
            arm_rows[aname] = rows
            panel[aname] = _agg(rows)
            panel[f"paired_surv_P_vs_{aname}"] = paired(p_rows, rows, "survival_12s")
        if "R0" in arm_rows:
            for aname, rows in arm_rows.items():
                if aname == "R0":
                    continue
                panel[f"paired_surv_R0_vs_{aname}"] = paired(arm_rows["R0"], rows, "survival_12s")
        results["panels"][pname] = panel
        print(json.dumps({"panel": pname, "summary": {k: panel[k] for k in panel if not str(k).startswith("paired")}}, default=str)[:1500], flush=True)

    (R2_OUT / "eval_summary.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({"wrote": "eval_summary.json", "selected": selection["selected"]}, indent=1))
    return results


if __name__ == "__main__":
    run_final()
