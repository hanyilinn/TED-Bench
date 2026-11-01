#!/usr/bin/env python3
"""Run a prospectively fixed fold-level AttnSleep/DeepSleepNet confirmation."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    pbytes = a.protocol.read_bytes()
    p = json.loads(pbytes)
    sys.path.insert(0, str(a.project))

    import torch
    import run_sleep_artifact_eval as rs
    from evaluation.metrics import compute_task_metrics
    from protocols.experiment_v2 import _stable_seed
    from tasks.sleep import loader_npz as sleep
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.prepared_cache_v4 import sha256_array, sha256_file

    fold = int(p["fold"])
    split_name = f"fold_{fold:02d}"
    source_dir = (
        a.project / "results_sleep_artifact_eval_v1" / p["dataset"]
        / p["paradigm"] / split_name
    )
    source = json.loads((source_dir / "manifest.json").read_text())
    spec = rs._resolve_split(p["dataset"], p["paradigm"], split_name)
    split_seed = _stable_seed(rs.BASE_SPLIT_SEED, p["dataset"], p["paradigm"], split_name)
    cfg = p["downstream_confirmation"]
    names = [cfg["primary_classifier"], cfg["secondary_bounded_classifier"]]
    classifiers = {}
    for name in names:
        ckpt = rs._classifier_ckpt_path(source_dir, name)
        recorded = source["training"][rs._training_key(name)]["checkpoint"]
        if sha256_file(ckpt) != recorded["sha256"]:
            raise RuntimeError(f"classifier hash mismatch {name}")
        classifiers[name] = rs._load_ckpt(source_dir, name)

    test_people = list(spec["entry"]["test_persons"])
    recs = rs._recordings_of_persons(p["dataset"], test_people)
    data = rs._assemble(p["dataset"], recs, a.project / "prepared_cache_sleep_v1", True)
    clean = np.asarray(data["X"], dtype=np.float32)
    clean_256 = rs._to256(clean)[:, None, :]
    seed = _stable_seed(split_seed, "test", cfg["artifact"])
    injector = NoiseInjectorV2(
        sfreq=256,
        seed=seed,
        artifact_partition="test",
        channel_names=[sleep.DECODE_CHANNEL[p["dataset"]]["name"]],
    )
    injected = injector.inject_dB(
        clean_256, cfg["artifact"], snr_db=[float(cfg["snr_db"])], seed=seed
    )
    noisy_256 = clean_256 + injected["noise"]
    tag = f"sleep_sleepedf78_fold{fold:02d}_shared_domainall_v1"
    den_256 = denoise_overlap_add(
        noisy_256,
        p["model"],
        p["noise_type"],
        tag,
        True,
        a.device,
        trial_batch_size=128,
        window_batch=512,
    )
    noisy = rs._to100(noisy_256[:, 0, :])
    den = rs._to100(den_256[:, 0, :])
    alpha = float(cfg["residual_alpha"])
    mixed = noisy + alpha * (den - noisy)
    waves = {"clean": clean, "noisy": noisy, "denoised": mixed}

    per_rec_person = np.asarray([row["person"] for row in data["per_rec"]])
    epoch_person = per_rec_person[np.asarray(data["rec_ids"], dtype=np.int64)]
    results = {}
    for name, clf in classifiers.items():
        results[name] = {}
        rs._to_device(clf, a.device)
        try:
            for condition, wave in waves.items():
                proba = rs._predict_proba(clf, name, wave, data["rec_ids"])
                pred = np.argmax(proba, axis=1)
                overall = compute_task_metrics(data["y"], pred, proba)
                by_person = {}
                for person in test_people:
                    idx = epoch_person == person
                    by_person[str(person)] = compute_task_metrics(
                        data["y"][idx], pred[idx], proba[idx]
                    )
                results[name][condition] = {"overall": overall, "by_person": by_person}
                print(
                    f"[fold-confirm] {name} {condition} macro_f1={overall['macro_f1']:.6f}",
                    flush=True,
                )
        finally:
            rs._to_device(clf, "cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    decisions = {}
    for name in names:
        clean_f1 = results[name]["clean"]["overall"]["macro_f1"]
        noisy_f1 = results[name]["noisy"]["overall"]["macro_f1"]
        den_f1 = results[name]["denoised"]["overall"]["macro_f1"]
        person_delta = {
            str(person): (
                results[name]["denoised"]["by_person"][str(person)]["macro_f1"]
                - results[name]["noisy"]["by_person"][str(person)]["macro_f1"]
            )
            for person in test_people
        }
        decisions[name] = {
            "macro_f1_clean": clean_f1,
            "macro_f1_noisy": noisy_f1,
            "macro_f1_denoised": den_f1,
            "delta_denoised_minus_noisy": den_f1 - noisy_f1,
            "recovery_ratio": (
                (den_f1 - noisy_f1) / (clean_f1 - noisy_f1)
                if clean_f1 != noisy_f1 else None
            ),
            "person_delta_denoised_minus_noisy": person_delta,
            "positive_person_fraction": float(np.mean(np.asarray(list(person_delta.values())) > 0)),
            "expand": bool(den_f1 > noisy_f1),
        }

    payload = {
        "protocol_id": p["protocol_id"],
        "protocol_sha256": hashlib.sha256(pbytes).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fold": fold,
        "test_people": test_people,
        "test_noise_seed": seed,
        "alpha": alpha,
        "alpha_was_reselected_on_this_fold": False,
        "waveform_sha256": {k: sha256_array(v) for k, v in waves.items()},
        "results": results,
        "decisions": decisions,
        "policy": {
            "AttnSleep": "continue fold expansion only if expand=true",
            "DeepSleepNet": "stop after this bounded confirmation if expand=false",
        },
    }
    (a.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"decisions": decisions}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
