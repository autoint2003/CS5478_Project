"""Part G — Matched closed-loop evaluation of P / R / L-stable / L-quality / H."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from envs.simulation.ground_sim import make_ground_sim  # noqa: E402
from experiments.precision.c0_standalone_recatch.panel import load_roots  # noqa: E402
from experiments.precision.c0_standalone_recatch.paths import SEALED_P64_C_TAGS  # noqa: E402
from experiments.precision.c3_interception_learn.dataset import load_feasibility_packs, split_by_root  # noqa: E402
from experiments.precision.c3_interception_learn.execute import execute_candidate  # noqa: E402
from experiments.precision.c3_interception_learn.model import OutcomeModel  # noqa: E402
from experiments.precision.c3_interception_learn.params import build_candidate_set  # noqa: E402
from experiments.precision.c3_interception_learn.paths import C3_OUT, EVAL_ROOTS_TARGET  # noqa: E402
from experiments.precision.c3_interception_learn.select import select_candidate  # noqa: E402
from training.recovery_execution import restore_ballistic  # noqa: E402
from envs.outcomes.ground_drop import arm, restore_state as restore_drop  # noqa: E402


def _agg(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    def rate(k):
        return float(np.mean([bool(r.get(k)) for r in rows]))
    rec = [r for r in rows if r.get("airborne_recatch")]
    return {
        "n": len(rows),
        "airborne_recatch": rate("airborne_recatch"),
        "stable_recatch": rate("stable_recatch"),
        "lift_success": rate("lift_success"),
        "survival_12s": rate("survival_12s"),
        "survival_given_recatch": float(np.mean([r["survival_12s"] for r in rec])) if rec else None,
        "n_recatch": len(rec),
        "drop_before_recatch": float(np.mean([r.get("drop_stage") == "before_recatch" for r in rows])),
        "drop_stabilize": float(np.mean([r.get("drop_stage") == "stabilize" for r in rows])),
        "drop_lift": float(np.mean([r.get("drop_stage") == "lift" for r in rows])),
        "drop_hold": float(np.mean([r.get("drop_stage") == "hold" for r in rows])),
        "v_rel_at_contact_mean": float(np.mean([r["v_rel_at_contact"] for r in rows if r.get("v_rel_at_contact") is not None])) if any(r.get("v_rel_at_contact") is not None for r in rows) else None,
        "inference_ms_mean": float(np.mean([r["inference_ms"] for r in rows if r.get("inference_ms") is not None])) if any(r.get("inference_ms") is not None for r in rows) else None,
        "n_cands_mean": float(np.mean([r.get("n_cands") or 0 for r in rows])),
        "n_executions": len(rows),  # one real rollout per root
    }


def paired(a_rows, b_rows, key="survival_12s"):
    am = {r["ic_id"]: r for r in a_rows}
    bm = {r["ic_id"]: r for r in b_rows}
    keys = sorted(set(am) & set(bm))
    rescue = reg = both = neither = 0
    for k in keys:
        a, b = bool(am[k].get(key)), bool(bm[k].get(key))
        if b and not a: rescue += 1
        elif a and not b: reg += 1
        elif a and b: both += 1
        else: neither += 1
    return {"n": len(keys), "rescue": rescue, "regression": reg, "both_ok": both, "both_fail": neither}


def pick_checkpoint(train_q: list[dict]) -> Path:
    best = max(train_q, key=lambda r: r.get("best_score") or -1)
    return Path(best["best_ckpt"])


def eval_arm(
    sim,
    roots,
    *,
    arm_name: str,
    model: OutcomeModel | None,
    n_cands: int,
) -> list[dict]:
    rows = []
    for root in roots:
        restore_ballistic(sim, root["snap"])
        restore_drop(sim, None)
        arm(sim)
        cands = build_candidate_set(sim, n=n_cands, seed=9000 + abs(hash(root["ic_id"])) % 10007)
        inference_ms = None
        if arm_name == "P":
            choice = next(c for c in cands if c["tag"] == "P") if any(c["tag"] == "P" for c in cands) else cands[0]
        elif arm_name == "R":
            others = [c for c in cands if c["tag"] != "P"] or cands
            choice = others[0]
        elif arm_name in ("L-stable", "L-quality"):
            assert model is not None
            choice = select_candidate(model, cands, objective=arm_name)  # type: ignore
            inference_ms = choice["inference_ms"]
        elif arm_name == "H":
            # offline diagnostic: try all, pick best survival — NOT online
            best = None
            best_score = -1
            for c in cands:
                out = execute_candidate(sim, root["snap"], root["ref"], c["params"])
                sc = 4 * int(out["survival_12s"]) + 2 * int(out["lift_success"]) + int(out["stable_recatch"])
                if sc > best_score:
                    best_score = sc
                    best = {**out, "cand_tag": c["tag"], "n_cands": len(cands), "n_exec_diagnostic": len(cands)}
            best["ic_id"] = root["ic_id"]
            best["arm"] = "H"
            best["inference_ms"] = None
            rows.append(best)
            continue
        else:
            raise ValueError(arm_name)
        out = execute_candidate(sim, root["snap"], root["ref"], choice["params"])
        out["ic_id"] = root["ic_id"]
        out["arm"] = arm_name
        out["cand_tag"] = choice.get("tag")
        out["n_cands"] = len(cands)
        out["inference_ms"] = inference_ms
        out["select_proba"] = choice.get("select_proba")
        rows.append(out)
    return rows


def fresh_eval_roots(exclude: set[str], n: int) -> list[dict]:
    sealed = set(SEALED_P64_C_TAGS)
    roots = load_roots(limit=None, seed=7777)
    cand = [r for r in roots if r["ic_id"] not in sealed and r["ic_id"] not in exclude]
    # prefer unselected
    non = [r for r in cand if not r.get("was_accepted_expert")]
    acc = [r for r in cand if r.get("was_accepted_expert")]
    rng = np.random.default_rng(7777)
    rng.shuffle(non)
    rng.shuffle(acc)
    out = non[:n]
    if len(out) < n:
        out += acc[: n - len(out)]
    return sorted(out, key=lambda r: r["ic_id"])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C3_OUT.mkdir(parents=True, exist_ok=True)
    # Prefer the frozen train-time donor split to avoid sibling/root leakage
    split_path = C3_OUT / "data_split.json"
    if split_path.is_file():
        split = json.loads(split_path.read_text())
    else:
        feas = load_feasibility_packs()
        split = split_by_root(feas) if feas else {"train_ics": [], "dev_ics": [], "eval_ics": []}
    exclude_fresh = (
        set(split.get("train_ics", []))
        | set(split.get("dev_ics", []))
        | set(SEALED_P64_C_TAGS)
    )

    # Select objective on development donors only
    train_q_path = C3_OUT / "train_q.json"
    model = None
    ckpt = None
    objective_choice = "L-quality"
    if train_q_path.is_file():
        tq = json.loads(train_q_path.read_text())
        ckpt = pick_checkpoint(tq)
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        model = OutcomeModel(blob["in_dim"], device=device)
        model.load(str(ckpt))
        sim, _ = make_ground_sim()
        from experiments.precision.c3_interception_learn.train_q import closed_loop_dev
        # Synthetic pack stubs keyed by frozen split.dev_ics (execute loads snaps via load_roots)
        dev_packs = [{"ic_id": ic, "rows": []} for ic in split.get("dev_ics", [])]
        s_st = closed_loop_dev(sim, dev_packs, model, objective="L-stable", n_cands=16, max_roots=12)
        s_q = closed_loop_dev(sim, dev_packs, model, objective="L-quality", n_cands=16, max_roots=12)
        score = lambda s: (s.get("survival_12s") or 0) + 0.5 * (s.get("stable_recatch") or 0)
        objective_choice = "L-quality" if score(s_q) >= score(s_st) else "L-stable"
        obj_report = {"L-stable": s_st, "L-quality": s_q, "selected": objective_choice}
    else:
        obj_report = {"selected": None, "note": "no trained model"}

    # Prefer locked split eval donors first, then fill with never-seen fresh roots
    all_roots = {r["ic_id"]: r for r in load_roots(limit=None)}
    eval_roots = []
    for ic in split.get("eval_ics", []):
        if ic in all_roots and ic not in set(SEALED_P64_C_TAGS):
            eval_roots.append(all_roots[ic])
    need = max(0, EVAL_ROOTS_TARGET - len(eval_roots))
    if need:
        fresh = fresh_eval_roots(exclude_fresh | {r["ic_id"] for r in eval_roots}, need)
        eval_roots.extend(fresh)
    eval_roots = sorted(eval_roots, key=lambda r: r["ic_id"])[:EVAL_ROOTS_TARGET]
    # Sanity: no train/dev leakage
    leak = [r["ic_id"] for r in eval_roots if r["ic_id"] in (set(split.get("train_ics", [])) | set(split.get("dev_ics", [])))]
    if leak:
        raise RuntimeError(f"train/dev leakage into eval: {leak[:8]}")

    print(json.dumps({"n_eval_roots": len(eval_roots), "objective": objective_choice}), flush=True)
    sim, _ = make_ground_sim()
    n_cands = 32
    results = {}
    for arm_name in ("P", "R", "L-stable", "L-quality", "H"):
        if arm_name.startswith("L") and model is None:
            results[arm_name] = {"n": 0, "skipped": True}
            continue
        # H is expensive — subsample if many roots
        roots_h = eval_roots if arm_name != "H" else eval_roots[: min(16, len(eval_roots))]
        rows = eval_arm(
            sim,
            roots_h,
            arm_name=arm_name,
            model=model,
            n_cands=n_cands if arm_name != "H" else min(16, n_cands),
        )
        results[arm_name] = {"summary": _agg(rows), "rows": [{
            k: r.get(k) for k in (
                "ic_id", "airborne_recatch", "stable_recatch", "lift_success", "survival_12s",
                "drop_stage", "cand_tag", "inference_ms", "v_rel_at_contact", "n_cands",
            )
        } for r in rows]}
        print(arm_name, results[arm_name]["summary"], flush=True)

    # paired vs P
    paired_reports = {}
    if "P" in results and results["P"].get("rows"):
        for arm_name in ("R", "L-stable", "L-quality"):
            if results.get(arm_name, {}).get("rows"):
                paired_reports[f"{arm_name}_vs_P_survival"] = paired(results["P"]["rows"], results[arm_name]["rows"])
                paired_reports[f"{arm_name}_vs_P_stable"] = paired(
                    results["P"]["rows"], results[arm_name]["rows"], key="stable_recatch"
                )

    out = {
        "objective_selection": obj_report,
        "checkpoint": None if ckpt is None else str(ckpt).replace("\\", "/"),
        "n_eval_roots": len(eval_roots),
        "eval_ics": [r["ic_id"] for r in eval_roots],
        "arms": {k: v.get("summary") for k, v in results.items()},
        "paired": paired_reports,
        "H_note": "H uses multiple executions per root (diagnostic only); others use exactly 1.",
    }
    (C3_OUT / "eval_summary.json").write_text(json.dumps(out, indent=1, default=str))
    (C3_OUT / "eval_rows.json").write_text(json.dumps({k: v.get("rows") for k, v in results.items()}, indent=1))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
