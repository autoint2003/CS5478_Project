"""C3 pipeline: feasibility → (gate) → dataset/train/eval → finalize. Stops after C3."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
MOD = "experiments.precision.c3_interception_learn"
OUT = ROOT / "results" / "experiments" / "c3_interception_learn"


def run(mod: str, *args: str) -> int:
    cmd = [PY, "-m", f"{MOD}.{mod}", *args]
    print("RUN", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def main():
    n_roots = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    n_cands = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    OUT.mkdir(parents=True, exist_ok=True)

    rc = run("feasibility", str(n_roots), str(n_cands))
    if rc != 0:
        sys.exit(rc)
    feas = json.loads((OUT / "feasibility_summary.json").read_text())
    print("GATE", feas.get("gate_stop_before_neural"), "P_R_H", feas.get("P_R_H"), flush=True)

    if feas.get("gate_stop_before_neural"):
        print("STOP before neural: H stable not materially above P.", flush=True)
        run("finalize")
        return

    # Expand dataset on more train roots (bounded)
    rc = run("expand_and_train")
    if rc != 0:
        print("expand_and_train failed; finalize with available artifacts", flush=True)
    else:
        run("evaluate")
    run("finalize")


if __name__ == "__main__":
    main()
