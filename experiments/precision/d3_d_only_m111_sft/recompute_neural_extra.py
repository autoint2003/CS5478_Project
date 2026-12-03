"""One-shot: recompute open-loop JSONs after neural_extra metric fix."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.precision.d3_d_only_m111_sft.openloop import run_openloop_for_seed  # noqa: E402


def main():
    for seed in (20, 21, 22):
        splits = ("val", "test") if seed == 20 else ("val",)
        for split in splits:
            print(f"=== openloop seed={seed} split={split} ===", flush=True)
            payload = run_openloop_for_seed(seed, split=split)
            for tag in ("A", "B"):
                m = payload[tag]
                print(
                    f"  {tag}: tok={m['token_acc']:.4f} wlinf_enc={m['mean_wlinf_vs_encoded']:.6f} "
                    f"repr={m['representation_only_mean_wlinf']:.6f} "
                    f"neural_extra={m['neural_extra_wlinf_vs_encoded']:.6f}",
                    flush=True,
                )
    print("done", flush=True)


if __name__ == "__main__":
    main()
