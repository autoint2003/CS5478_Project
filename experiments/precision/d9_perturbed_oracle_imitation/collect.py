"""Part B — paired clean/perturbed Oracle datasets (train donors only)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d3_d_only_m111_sft.closedloop import load_ic_path_map
from experiments.precision.d9_perturbed_oracle_imitation.io_util import write_json
from experiments.precision.d9_perturbed_oracle_imitation.paths import D2_OUT, MANIFEST_045, OUT, RHO
from experiments.precision.d9_perturbed_oracle_imitation.perturb import PerturbationSpec
from experiments.precision.d9_perturbed_oracle_imitation.runner import run_oracle_episode
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env
from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d2_d_only_imitation_setup.encode_targets import encode_episode_arrays


def _episode_to_npz(ep, *, pert_meta: dict | None, codec: M111Codec) -> dict[str, Any]:
    raw = np.stack([s.raw_action for s in ep.steps], axis=0) if ep.steps else np.zeros((0, 7), np.float32)
    obs = np.stack([s.obs for s in ep.steps], axis=0) if ep.steps else np.zeros((0, 39), np.float32)
    prev = np.stack([s.prev_action for s in ep.steps], axis=0) if ep.steps else np.zeros((0, 7), np.float32)
    phases = np.asarray([s.phase_coarse for s in ep.steps], dtype=object)
    enc = encode_episode_arrays(
        observations=obs,
        prev_actions=prev,
        raw_actions=raw,
        phases_coarse=phases,
        codec=codec,
        terminal_obs=ep.terminal_obs,
        terminal_prev_action=ep.terminal_prev_action,
    )
    enc["traj_id"] = ep.traj_id
    enc["family"] = ep.family
    enc["success_new"] = bool(ep.success_new)
    enc["status"] = ep.status
    enc["perturbation"] = pert_meta
    return enc


def _savez_episode(path: Path, enc: dict[str, Any]) -> None:
    """Write SFT-compatible NPZ; object arrays for variable-length diagnostic fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(enc["n_steps_with_handoff"])
    np.savez_compressed(
        path,
        observations=np.asarray(enc["observations"], np.float32),
        prev_actions=np.asarray(enc["prev_actions"], np.float32),
        tokens=np.asarray(enc["tokens"], np.int64),
        residuals=np.asarray(enc["residuals"], np.float32),
        loss_mask=np.asarray(enc["loss_mask"], np.bool_),
        episode_boundary=np.asarray(enc["episode_boundary"], np.bool_),
        raw_actions=np.asarray(enc["raw_actions"], np.float32),
        recon_actions=np.asarray(enc["recon_actions"], np.float32),
        sequence_position=np.arange(n, dtype=np.int32),
        handoff_id=np.int64(enc["handoff_id"]),
        phases_coarse=np.asarray(enc["phases_coarse"], dtype=object),
        outside_all_balls=np.asarray(enc["outside_all_balls"], np.bool_),
        wlinf=np.asarray(enc["wlinf"], np.float64),
        saturated_dims=np.asarray(enc["saturated_dims"], dtype=object),
        recon_err=np.asarray(enc["recon_err"], np.float32),
    )


def _select_train_ics(n: int = 12) -> list[dict]:
    man = json.loads(MANIFEST_045.read_text(encoding="utf-8"))
    train = [r for r in man["trajectories"] if r["split"] == "train"]
    by: dict[str, list] = {}
    for r in train:
        by.setdefault(str(r.get("family")), []).append(r)
    chosen = []
    # round-robin families, prefer shorter for throughput but keep diversity
    families = ["DTHETA", "COMBINED", "DZ_ONLY", "MASS_FRIC"]
    for fam in families:
        pool = sorted(by.get(fam) or [], key=lambda r: int(r.get("n_motion") or 10**9))
        # take 3 per family if available
        for r in pool[: max(1, n // 4)]:
            if r["traj_id"] not in {c["traj_id"] for c in chosen}:
                chosen.append(r)
    while len(chosen) < n:
        for r in train:
            if r["traj_id"] not in {c["traj_id"] for c in chosen}:
                chosen.append(r)
                break
        else:
            break
    return chosen[:n]


def collect_paired(
    protocol: dict,
    *,
    n_ics: int = 12,
) -> dict[str, Any]:
    path_map = load_ic_path_map()
    codec = M111Codec.load(rho=RHO)
    env = make_env()
    ics = _select_train_ics(n_ics)

    primary = protocol["primary"]
    secondary = protocol.get("secondary_slip") or primary
    spec_dtheta = PerturbationSpec(
        force_N=tuple(primary["force_N"]),
        torque_Nm=tuple(primary.get("torque_Nm") or (0, 0, 0)),
        n_legal_steps=int(primary["n_legal_steps"]),
        trigger_phase_coarse=primary.get("trigger_phase_coarse"),
        label=primary.get("label") or "primary",
    )
    spec_slip = PerturbationSpec(
        force_N=tuple(secondary["force_N"]),
        torque_Nm=tuple(secondary.get("torque_Nm") or (0, 0, 0)),
        n_legal_steps=int(secondary["n_legal_steps"]),
        trigger_phase_coarse=secondary.get("trigger_phase_coarse"),
        label=secondary.get("label") or "secondary",
    )

    clean_dir = OUT / "dataset" / "clean"
    pert_dir = OUT / "dataset" / "perturbed"
    clean_dir.mkdir(parents=True, exist_ok=True)
    pert_dir.mkdir(parents=True, exist_ok=True)

    clean_manifest = []
    pert_manifest = []
    rejected = []
    coverage = {"clean_steps": 0, "pert_steps": 0, "pert_applied_eps": 0, "pert_success": 0}

    for row in ics:
        tid = row["traj_id"]
        fam = str(row.get("family"))
        if tid not in path_map:
            rejected.append({"traj_id": tid, "reason": "missing_ic"})
            continue
        blob = pickle.loads(Path(path_map[tid]).read_bytes())
        print(f"[D9 B] clean {tid}", flush=True)
        ep_c, _, g_c = run_oracle_episode(
            env, blob, traj_id=tid, family=fam, donor_id=row.get("donor_id") or "?", split="train"
        )
        # Choose perturbation trigger by family
        spec = spec_dtheta if fam == "DTHETA" else spec_slip
        if fam == "COMBINED":
            # try DTHETA first; if phases include slip use slip
            spec = spec_dtheta

        print(f"[D9 B] perturbed {tid} spec={spec.label}", flush=True)
        ep_p, plog, g_p = run_oracle_episode(
            env,
            blob,
            traj_id=f"{tid}__pert",
            family=fam,
            donor_id=row.get("donor_id") or "?",
            split="train",
            spec=spec,
        )

        # Usability: keep episodes with any steps; quarantine if zero applied on non-DTHETA
        n_app = 0 if plog is None else len(plog.applied_steps)
        usable = len(ep_p.steps) > 10
        if n_app == 0 and fam != "DTHETA":
            # try alternate trigger
            print(f"  retry with secondary trigger", flush=True)
            ep_p, plog, g_p = run_oracle_episode(
                env,
                blob,
                traj_id=f"{tid}__pert",
                family=fam,
                donor_id=row.get("donor_id") or "?",
                split="train",
                spec=spec_dtheta if spec is spec_slip else spec_slip,
            )
            n_app = 0 if plog is None else len(plog.applied_steps)

        blob_c = _episode_to_npz(ep_c, pert_meta=None, codec=codec)
        stem_c = f"clean_{tid}"
        _savez_episode(clean_dir / f"{stem_c}.npz", blob_c)
        clean_manifest.append(
            {
                "traj_id": tid,
                "family": fam,
                "npz_relpath": f"dataset/clean/{stem_c}.npz",
                "n_steps": int(blob_c["tokens"].shape[0]),
                "success_new": bool(ep_c.success_new),
                "status": ep_c.status,
                "kind": "clean",
            }
        )
        coverage["clean_steps"] += int(blob_c["raw_actions"].shape[0])

        pert_meta = {
            "spec": spec.to_dict(),
            "n_applied": n_app,
            "trigger_t": None if plog is None else plog.trigger_legal_t,
            "phases_at_apply": None if plog is None else list(plog.phases_at_apply),
        }
        if not usable:
            rejected.append({"traj_id": tid, "reason": "too_short", "pert_meta": pert_meta})
            continue

        blob_p = _episode_to_npz(ep_p, pert_meta=pert_meta, codec=codec)
        stem_p = f"pert_{tid}"
        _savez_episode(pert_dir / f"{stem_p}.npz", blob_p)
        # Perturbation schedule lives in the JSON manifest only (not student inputs).
        pert_manifest.append(
            {
                "traj_id": tid,
                "family": fam,
                "npz_relpath": f"dataset/perturbed/{stem_p}.npz",
                "n_steps": int(blob_p["tokens"].shape[0]),
                "success_new": bool(ep_p.success_new),
                "status": ep_p.status,
                "kind": "perturbed",
                "n_applied": n_app,
                "meaningful": n_app > 0,
                "pert_meta": pert_meta,
            }
        )
        coverage["pert_steps"] += int(blob_p["raw_actions"].shape[0])
        if n_app > 0:
            coverage["pert_applied_eps"] += 1
        if ep_p.success_new:
            coverage["pert_success"] += 1

    # Match additional timesteps: truncate the larger set of windows later in training
    out = {
        "n_clean": len(clean_manifest),
        "n_perturbed": len(pert_manifest),
        "n_rejected": len(rejected),
        "coverage": coverage,
        "clean_manifest": clean_manifest,
        "pert_manifest": pert_manifest,
        "rejected": rejected,
        "protocol": protocol,
        "rho": RHO,
    }
    write_json(OUT / "CLEAN_DATASET_MANIFEST.json", {"trajectories": clean_manifest})
    write_json(OUT / "PERTURBED_DATASET_MANIFEST.json", {"trajectories": pert_manifest})
    write_json(OUT / "REJECTED_SEGMENTS.json", {"rejected": rejected})
    write_json(OUT / "COLLECTION_SUMMARY.json", out)
    return out
