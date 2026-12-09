"""Orchestrate R1 parts. Usage: python -m experiments.recatch.r1_hard_root_rl.run_pipeline [stage]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("audit", "all"):
        from experiments.recatch.r1_hard_root_rl import audit as m
        # execute __main__ body
        import runpy
        runpy.run_module("experiments.recatch.r1_hard_root_rl.audit", run_name="__main__")
    if stage in ("diagnose", "all"):
        runpy = __import__("runpy")
        runpy.run_module("experiments.recatch.r1_hard_root_rl.diagnose", run_name="__main__")
    if stage in ("sampling", "all"):
        from experiments.recatch.r1_hard_root_rl.sampling import build_adaptive_pools
        build_adaptive_pools()
    if stage in ("replica21", "all"):
        from experiments.recatch.r1_hard_root_rl.replicate import replicate
        r = replicate(seed=21)
        if r.get("meaningful_learning"):
            print(json.dumps({"next": "replica22_supported"}), flush=True)
    if stage == "replica22":
        from experiments.recatch.r1_hard_root_rl.replicate import replicate
        replicate(seed=22)
    if stage in ("continue", "all"):
        from experiments.recatch.r1_hard_root_rl.continue_train import arm_a_frozen_eval, continue_arm
        from experiments.recatch.r1_hard_root_rl.paths import CONTINUE_STEPS
        arm_a_frozen_eval()
        continue_arm(arm="B", steps=CONTINUE_STEPS)
        continue_arm(arm="C", steps=CONTINUE_STEPS)
    if stage == "continue_B":
        from experiments.recatch.r1_hard_root_rl.continue_train import continue_arm
        from experiments.recatch.r1_hard_root_rl.paths import CONTINUE_STEPS
        continue_arm(arm="B", steps=CONTINUE_STEPS)
    if stage == "continue_C":
        from experiments.recatch.r1_hard_root_rl.continue_train import continue_arm
        from experiments.recatch.r1_hard_root_rl.paths import CONTINUE_STEPS
        continue_arm(arm="C", steps=CONTINUE_STEPS)
    if stage in ("eval", "all"):
        from experiments.recatch.r1_hard_root_rl.evaluate import run_final_eval
        run_final_eval()
    if stage in ("finalize", "all"):
        runpy = __import__("runpy")
        runpy.run_module("experiments.recatch.r1_hard_root_rl.finalize", run_name="__main__")


if __name__ == "__main__":
    main()
