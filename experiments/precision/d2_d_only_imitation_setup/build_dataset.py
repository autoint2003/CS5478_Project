"""Part 2–3: generate pinned D-only expert corpus and dual-rho encodings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from experiments.precision.d1_m111_fidelity_attribution.codec import M111Codec
from experiments.precision.d2_d_only_imitation_setup.encode_targets import (
    encode_episode_arrays,
    encoding_stats,
)
from experiments.precision.d2_d_only_imitation_setup.io_util import write_csv, write_json
from experiments.precision.d2_d_only_imitation_setup.panel import (
    DIC,
    discover_corpus,
    donor_disjoint_splits,
    load_ic_blob,
    write_panel,
)
from experiments.precision.d2_d_only_imitation_setup.paths import OUT
from experiments.precision.d2_d_only_imitation_setup.record_expert import (
    episode_to_arrays,
    record_d_expert,
    traj_stem_hash,
)
from experiments.precision.p18_discrete_vocab_audit.replay_harness import make_env


def _save_raw_episode(ep, raw_dir: Path) -> dict[str, Any]:
    stem = traj_stem_hash(ep.traj_id)
    rel = f"dataset/raw/{stem}.npz"
    path = OUT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = episode_to_arrays(ep)
    np.savez_compressed(
        path,
        observations=arr["observations"],
        prev_actions=arr["prev_actions"],
        raw_actions=arr["raw_actions"],
        phases_coarse=np.asarray(arr["phases_coarse"], dtype=object),
        terminal_obs=ep.terminal_obs,
        terminal_prev_action=ep.terminal_prev_action,
        transitions=np.asarray(json.dumps(ep.transitions), dtype=object),
    )
    # sidecar meta
    meta = {
        "traj_id": ep.traj_id,
        "family": ep.family,
        "donor_id": ep.donor_id,
        "split": ep.split,
        "status": ep.status,
        "success_new": bool(ep.success_new),
        "success_12s": bool(ep.success_12s),
        "failures": ep.failures,
        "handoff_reason": ep.handoff_reason,
        "e_pos_mm": ep.e_pos_mm,
        "dtheta_deg": ep.dtheta_deg,
        "phase_seq": ep.phase_seq,
        "n_steps": len(ep.steps),
        "n_result_actions": ep.n_result_actions,
        "cfg_snapshot": ep.cfg_snapshot,
        "obs_version": ep.obs_version,
        "obs_dim": ep.obs_dim,
        "raw_npz_relpath": rel.replace("\\", "/"),
        "npz_stem": stem,
    }
    (raw_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _encode_and_save(
    *,
    meta: dict,
    raw_npz: Path,
    codec: M111Codec,
    out_subdir: str,
) -> dict[str, Any]:
    blob = np.load(raw_npz, allow_pickle=True)
    encoded = encode_episode_arrays(
        observations=blob["observations"],
        prev_actions=blob["prev_actions"],
        raw_actions=blob["raw_actions"],
        phases_coarse=blob["phases_coarse"],
        codec=codec,
        terminal_obs=blob["terminal_obs"] if "terminal_obs" in blob.files else None,
        terminal_prev_action=blob["terminal_prev_action"]
        if "terminal_prev_action" in blob.files
        else None,
    )
    stem = meta["npz_stem"]
    rel = f"dataset/{out_subdir}/{stem}.npz"
    path = OUT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    # Store SFT-compatible core + diagnostics
    np.savez_compressed(
        path,
        observations=encoded["observations"],
        prev_actions=encoded["prev_actions"],
        tokens=encoded["tokens"],
        residuals=encoded["residuals"],
        loss_mask=encoded["loss_mask"],
        episode_boundary=encoded["episode_boundary"],
        raw_actions=encoded["raw_actions"],
        recon_actions=encoded["recon_actions"],
        sequence_position=np.arange(encoded["n_steps_with_handoff"], dtype=np.int32),
        handoff_id=encoded["handoff_id"],
        phases_coarse=np.asarray(encoded["phases_coarse"], dtype=object),
        outside_all_balls=encoded["outside_all_balls"],
        wlinf=encoded["wlinf"],
    )
    row = {
        **{k: meta[k] for k in (
            "traj_id", "family", "donor_id", "split", "status", "success_new",
            "e_pos_mm", "dtheta_deg", "n_result_actions", "npz_stem",
        )},
        "npz_relpath": rel.replace("\\", "/"),
        "raw_npz_relpath": meta["raw_npz_relpath"],
        "rho": float(codec.rho_label),
        "n_motion": encoded["n_motion"],
        "n_steps_with_handoff": encoded["n_steps_with_handoff"],
        "frac_outside": float(np.mean(encoded["outside_all_balls"])) if encoded["n_motion"] else 0.0,
        "mean_wlinf": float(np.mean(encoded["wlinf"])) if encoded["n_motion"] else 0.0,
        "max_wlinf": float(np.max(encoded["wlinf"])) if encoded["n_motion"] else 0.0,
        "phase_seq": meta.get("phase_seq"),
        "skill_group": f"D:{meta['family']}",
        "includes_precision": True,
        "plan_id": "D",
        # keep full encoded arrays for stats aggregation (not written to manifest)
        "_encoded": encoded,
    }
    return row


def build_d_only_dataset(
    *,
    codec: M111Codec,
    rhos: list[float],
    max_per_family: int | None = None,
    require_success: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT / "dataset" / "raw_meta"
    raw_dir.mkdir(parents=True, exist_ok=True)

    corpus = discover_corpus()
    if max_per_family is not None:
        capped: list[DIC] = []
        counts: Counter = Counter()
        for d in sorted(corpus, key=lambda x: (x.family, x.n_stored_actions)):
            if counts[d.family] >= max_per_family:
                continue
            capped.append(d)
            counts[d.family] += 1
        corpus = capped
    if limit is not None:
        corpus = corpus[: int(limit)]

    splits = donor_disjoint_splits(corpus)
    # Flatten with split labels
    assigned: list[tuple[DIC, str]] = []
    for split, rows in splits.items():
        for d in rows:
            assigned.append((d, split))
    write_panel(
        "CORPUS_CANDIDATES.json",
        corpus,
        extra={"role": "d_only_corpus_candidates", "n_donors": len({d.donor_id for d in corpus})},
    )
    write_json(
        OUT / "SPLIT_MANIFEST_CANDIDATES.json",
        {
            split: {
                "n": len(rows),
                "by_family": dict(Counter(r.family for r in rows)),
                "donors": sorted({r.donor_id for r in rows}),
                "traj_ids": [r.traj_id for r in rows],
            }
            for split, rows in splits.items()
        },
    )

    env = make_env()
    raw_metas: list[dict] = []
    skipped: list[dict] = []

    for i, (dic, split) in enumerate(assigned):
        print(
            f"\n[DATA {i+1}/{len(assigned)}] {split} {dic.family} {dic.traj_id}",
            flush=True,
        )
        # Skip if raw already recorded
        stem = traj_stem_hash(dic.traj_id)
        existing = OUT / "dataset" / "raw" / f"{stem}.npz"
        meta_path = raw_dir / f"{stem}.json"
        if existing.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["split"] = split  # ensure current split assignment
            if require_success and not meta.get("success_new"):
                skipped.append({"traj_id": dic.traj_id, "reason": "cached_not_success", **meta})
                print("  reuse raw (not SUCCESS_NEW) → skip encode", flush=True)
                continue
            raw_metas.append(meta)
            print(f"  reuse raw SUCCESS_NEW={meta.get('success_new')} steps={meta.get('n_steps')}", flush=True)
            continue

        blob = load_ic_blob(dic)
        ep = record_d_expert(
            env=env,
            traj_id=dic.traj_id,
            blob=blob,
            family=dic.family,
            donor_id=dic.donor_id,
            split=split,
        )
        print(
            f"  status={ep.status} NEW={int(ep.success_new)} steps={len(ep.steps)} "
            f"theta={ep.dtheta_deg}",
            flush=True,
        )
        if require_success and not ep.success_new:
            skipped.append(
                {
                    "traj_id": dic.traj_id,
                    "family": dic.family,
                    "donor_id": dic.donor_id,
                    "split": split,
                    "status": ep.status,
                    "reason": "oracle_not_success_new",
                    "failures": ep.failures,
                }
            )
            continue
        if len(ep.steps) == 0:
            skipped.append({"traj_id": dic.traj_id, "reason": "empty_actions"})
            continue
        meta = _save_raw_episode(ep, raw_dir)
        raw_metas.append(meta)

    write_json(OUT / "RAW_COVERAGE.json", {
        "n_recorded_success": len(raw_metas),
        "n_skipped": len(skipped),
        "by_family": dict(Counter(m["family"] for m in raw_metas)),
        "by_split": dict(Counter(m["split"] for m in raw_metas)),
        "skipped_head": skipped[:50],
    })
    write_csv(OUT / "RAW_EPISODES.csv", [{k: v for k, v in m.items() if k != "cfg_snapshot"} for m in raw_metas])

    # Encode each rho variant from the SAME raw episodes
    manifests = {}
    stats = {}
    for rho in rhos:
        c = codec.with_rho(float(rho))
        sub = f"encoded_rho_{rho:.2f}"
        rows = []
        encoded_for_stats = []
        for meta in raw_metas:
            raw_path = OUT / meta["raw_npz_relpath"]
            row = _encode_and_save(meta=meta, raw_npz=raw_path, codec=c, out_subdir=sub)
            encoded_for_stats.append(row.pop("_encoded"))
            rows.append(row)
            print(
                f"  encode rho={rho:.2f} {meta['traj_id']} outside={row['frac_outside']:.3f}",
                flush=True,
            )
        st = encoding_stats(
            [
                {
                    "recon_err": e["recon_err"],
                    "wlinf": e["wlinf"],
                    "outside_all_balls": e["outside_all_balls"],
                    "tokens": e["tokens"],
                    "residuals": e["residuals"],
                    "phases_coarse": e["phases_coarse"],
                }
                for e in encoded_for_stats
            ]
        )
        stats[f"rho_{rho:.2f}"] = st
        write_json(OUT / f"ENCODE_STATS_rho_{rho:.2f}.json", st)
        man = {
            "dataset_id": f"d2_d_only_rho_{rho:.2f}",
            "plan_id": "D",
            "rho": float(rho),
            "prototypes": "SELECTED_skill_aware_hybrid (frozen)",
            "obs_dim": 39,
            "window": 160,
            "policy_inputs": ["observations", "prev_actions"],
            "policy_targets": ["tokens", "residuals"],
            "fsm_labels_are_policy_inputs": False,
            "n_trajectories": len(rows),
            "by_split": dict(Counter(r["split"] for r in rows)),
            "by_family": dict(Counter(r["family"] for r in rows)),
            "trajectories": rows,
            "start_distribution": "precision_d_ic_from_p33_p34_donors",
            "excluded_diagnostic_panels": ["d0_dev_12", "d1_robustness_8", "p64_heldout_d"],
        }
        man_path = OUT / f"SFT_MANIFEST_rho_{rho:.2f}.json"
        write_json(man_path, man)
        manifests[f"rho_{rho:.2f}"] = str(man_path.relative_to(OUT)).replace("\\", "/")
        write_csv(OUT / f"ENCODED_EPISODES_rho_{rho:.2f}.csv", rows)

    # Unified split manifest (identical traj sets across rho)
    split_man = {
        split: {
            "n": sum(1 for m in raw_metas if m["split"] == split),
            "by_family": dict(
                Counter(m["family"] for m in raw_metas if m["split"] == split)
            ),
            "donors": sorted({m["donor_id"] for m in raw_metas if m["split"] == split}),
            "traj_ids": [m["traj_id"] for m in raw_metas if m["split"] == split],
        }
        for split in ("train", "val", "test")
    }
    write_json(OUT / "SPLIT_MANIFEST.json", split_man)

    return {
        "n_raw_success": len(raw_metas),
        "n_skipped": len(skipped),
        "manifests": manifests,
        "encode_stats": stats,
        "split_manifest": split_man,
        "raw_metas": raw_metas,
    }
