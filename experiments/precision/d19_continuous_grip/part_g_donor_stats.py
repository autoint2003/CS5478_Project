"""Part G donor-level uncertainty for the four 2x2 contrasts (donors = independent evaluation units).

Reads per-donor closed-loop rates from d19_results.json["part_e"]["by_arm_donor"] (each rate already pools the 3 seeds
and the donor's ICs), forms paired per-donor deltas, and reports mean delta, number of donors improved / worsened /
tied, a percentile bootstrap CI over donors, and an exact two-sided sign-flip permutation p-value (2^n_donors flips).
With only 5 donors these are descriptive; they are NOT evidence of significance on their own.
"""

from __future__ import annotations

import itertools
import json

import numpy as np

from experiments.precision.d19_continuous_grip.paths import D19_ARM_LABELS, D19_OUT

METRICS = {
    "valid_goal": "goal_completion_bilateral_rate",
    "bilateral_survival": "strict_bilateral_survival_long",
    "any_bilateral_loss": "any_bilateral_loss_rate",
}
CONTRASTS = {
    "B_minus_A_ContGrip_under_SFT": ("B", "A"),
    "D_minus_C_ContGrip_under_DAgger": ("D", "C"),
    "C_minus_A_DAgger_under_M111": ("C", "A"),
    "D_minus_B_DAgger_under_ContGrip": ("D", "B"),
}


def _stats(delta: np.ndarray, rng: np.random.Generator) -> dict:
    n = len(delta)
    boots = np.array([delta[rng.integers(0, n, n)].mean() for _ in range(20000)])
    flips = np.array([np.mean(delta * np.array(s)) for s in itertools.product((-1, 1), repeat=n)])
    p = float(np.mean(np.abs(flips) >= abs(delta.mean()) - 1e-12))
    return {
        "per_donor_delta": [float(x) for x in delta],
        "mean_delta": float(delta.mean()),
        "n_improved": int(np.sum(delta > 1e-12)),
        "n_worsened": int(np.sum(delta < -1e-12)),
        "n_tied": int(np.sum(np.abs(delta) <= 1e-12)),
        "boot95_lo": float(np.quantile(boots, 0.025)),
        "boot95_hi": float(np.quantile(boots, 0.975)),
        "signflip_p_two_sided": p,
    }


def main() -> None:
    res_p = D19_OUT / "d19_results.json"
    blob = json.loads(res_p.read_text(encoding="utf-8"))
    byd = blob["part_e"]["by_arm_donor"]
    donors = sorted(byd[D19_ARM_LABELS["A"]]["per_donor"].keys())
    rng = np.random.default_rng(0)
    out = {"donors": donors, "n_donors": len(donors), "note": "descriptive; 5 donors, 3 seeds pooled per donor"}
    for cname, (a1, a2) in CONTRASTS.items():
        l1, l2 = D19_ARM_LABELS[a1], D19_ARM_LABELS[a2]
        out[cname] = {}
        for mname, key in METRICS.items():
            d = np.array([byd[l1]["per_donor"][dn][key] - byd[l2]["per_donor"][dn][key] for dn in donors], float)
            out[cname][mname] = _stats(d, rng)
    blob["part_g_donor_stats"] = out
    res_p.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    for cname in CONTRASTS:
        for mname in METRICS:
            s = out[cname][mname]
            print(
                f"{cname:36s} {mname:19s} mean={s['mean_delta']:+.3f} CI=[{s['boot95_lo']:+.3f},{s['boot95_hi']:+.3f}] "
                f"+/-/0={s['n_improved']}/{s['n_worsened']}/{s['n_tied']} p={s['signflip_p_two_sided']:.3f}"
            )


if __name__ == "__main__":
    main()
