"""D20 Part A (cont.): hand-height actuation authority probe.

From three slip-entry ICs, run the Oracle for 40 steps (past the pre-slip transient), then apply constant extra
hand-frame a[2] offsets for 15 steps and record the realised hand/object world-z velocity. Measurement only.
"""

from __future__ import annotations

import json

import numpy as np

from data_generation.oracles.precision.mechanics.dual_loop import sample_state
from envs.step_legal import step_legal
from experiments.precision.d16_dz_submode_feedback.part_e_closed_loop import select_restart_panel
from experiments.precision.d17_goal_conditioned_feedback.features import extract_raw_phys
from experiments.precision.d17_goal_conditioned_feedback.part_e_closed_loop import _load_val_episode_data
from experiments.precision.d18_slip_dagger.dualloop_local import LocalSlipDualLoop, restore_d18_ic
from experiments.precision.d19_continuous_grip.paths import D17_DATASET_DIR
from experiments.precision.d20_structured_feedback.common import D20_TMP, world_up_in_hand, write_json
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.p34_precision_data_expansion.builder import snapshot_default_dynamics

OFFSETS = (-0.20, -0.05, 0.0, 0.05, 0.20)  # added to the Oracle a[2] (hand-frame vz, normalised)


def main() -> None:
    ns = json.loads((D17_DATASET_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    panel = [p for p in select_restart_panel() if p["condition"] == "slip_dualloop_entry"][:4]
    env = make_env()
    defaults = snapshot_default_dynamics(env.sim)
    out = []
    for it in panel:
        z, caps = _load_val_episode_data(it, ns)
        tr = int(it["t_restart"])
        for off in OFFSETS:
            restore_d18_ic(env, caps[tr], it["traj_id"], defaults)
            dl = LocalSlipDualLoop(); dl.reset_entry(sample_state(env.sim)["fn_tot"])
            z_ref = float(z["raw_ref"][tr][1])
            hz, oz = [], []
            for k in range(60):
                st = sample_state(env.sim)
                prop, a = dl.propose_local_expert(env.sim, st, z_ref)
                rp = extract_raw_phys(env.sim)
                if k >= 40:
                    a = a.copy(); a[2] = np.clip(a[2] + off, -1, 1)
                hz.append(float(rp[1])); oz.append(float(rp[0]))
                step_legal(env.sim, a)
                dl.commit_executed(prop, a)
            hz, oz = np.array(hz), np.array(oz)
            hv = np.diff(hz) / 0.02 * 1e3
            row_z = float(world_up_in_hand(extract_raw_phys(env.sim))[2])
            out.append({"traj": it["traj_id"][-20:], "a2_offset": off, "hand_vz_before_mm_s": float(hv[30:39].mean()),
                        "hand_vz_during_mm_s": float(hv[50:59].mean()),
                        "commanded_extra_vz_world_mm_s": float(off * (3.8 if off >= 0 else 1.0) * row_z * 1e3)})
    write_json(D20_TMP / "part_a_authority.json", out)
    for off in OFFSETS:
        r = [o for o in out if o["a2_offset"] == off]
        print(off, "extra_cmd_world %.0f mm/s" % np.mean([o["commanded_extra_vz_world_mm_s"] for o in r]),
              "dv_hand %.1f mm/s" % np.mean([o["hand_vz_during_mm_s"] - o["hand_vz_before_mm_s"] for o in r]))


if __name__ == "__main__":
    main()
