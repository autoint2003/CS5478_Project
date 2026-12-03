"""B4 — clean vs perturbed coverage comparison."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d9_perturbed_oracle_imitation.io_util import write_json
from experiments.precision.d9_perturbed_oracle_imitation.paths import OUT


def _stats(paths: list[Path]) -> dict[str, Any]:
    phase = Counter()
    tokens = Counter()
    n_steps = 0
    actions = []
    wlinfs = []
    for p in paths:
        z = np.load(p, allow_pickle=True)
        raw = np.asarray(z["raw_actions"], np.float32)
        tok = np.asarray(z["tokens"], np.int64)
        ph = [str(x) for x in z["phases_coarse"]]
        n = raw.shape[0]
        n_steps += n
        for i in range(n):
            phase[ph[i] if i < len(ph) else "?"] += 1
            tokens[int(tok[i])] += 1
        actions.append(raw)
        if "wlinf" in z.files:
            wlinfs.extend([float(x) for x in z["wlinf"][:n]])
        elif "recon_actions" in z.files:
            recon = np.asarray(z["recon_actions"], np.float32)
            m = min(len(raw), len(recon))
            wlinfs.extend([float(np.max(np.abs(raw[i] - recon[i]))) for i in range(m)])
    act = np.concatenate(actions, axis=0) if actions else np.zeros((0, 7))
    return {
        "n_episodes": len(paths),
        "n_motion_steps": n_steps,
        "phase_steps": dict(phase),
        "n_unique_tokens": len([k for k in tokens if k < 111]),
        "token_hist_top": tokens.most_common(12),
        "action_std": act.std(axis=0).tolist() if len(act) else None,
        "action_mean_l2": float(np.mean(np.linalg.norm(act, axis=1))) if len(act) else None,
        "mean_wlinf_vs_recon": float(np.mean(wlinfs)) if wlinfs else None,
    }


def compare_coverage(collection: dict) -> dict[str, Any]:
    clean = [OUT / r["npz_relpath"] for r in collection["clean_manifest"]]
    pert = [OUT / r["npz_relpath"] for r in collection["pert_manifest"]]
    sc = _stats(clean)
    sp = _stats(pert)
    # Diversity: action std L2 ratio
    ratio = None
    if sc.get("action_std") and sp.get("action_std"):
        ratio = float(np.linalg.norm(sp["action_std"]) / max(1e-9, np.linalg.norm(sc["action_std"])))
    out = {
        "clean": sc,
        "perturbed": sp,
        "action_std_norm_ratio_pert_over_clean": ratio,
        "pert_applied_episodes": collection.get("coverage", {}).get("pert_applied_eps"),
        "note": (
            "State-distribution similarity is diagnostic only — not proof of "
            "DAgger-equivalent learner-state coverage."
        ),
    }
    write_json(OUT / "COVERAGE_COMPARISON.json", out)
    return out
