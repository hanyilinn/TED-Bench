#!/usr/bin/env python3
"""Fold-1 frozen-classifier downstream pilot for the validated sleep denoiser."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    plan_bytes = a.plan.read_bytes(); plan = json.loads(plan_bytes)
    sys.path.insert(0, str(a.project))

    import torch
    import run_sleep_artifact_eval as rs
    from evaluation.metrics import compute_all_signal_metrics, compute_task_metrics
    from protocols.experiment_v2 import _stable_seed
    from tasks.sleep import loader_npz as sleep
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.prepared_cache_v4 import sha256_array, sha256_file

    dataset, paradigm, split = plan["dataset"], plan["paradigm"], plan["split"]
    source_dir = a.project / "results_sleep_artifact_eval_v1" / dataset / paradigm / split
    source_manifest_path = source_dir / "manifest.json"
    source = json.loads(source_manifest_path.read_text())
    if source["status"] != "complete":
        raise RuntimeError("source fold is not complete")
    spec = rs._resolve_split(dataset, paradigm, split)
    test_recs = rs._recordings_of_persons(dataset, spec["entry"]["test_persons"])
    test = rs._assemble(dataset, test_recs, a.project / "prepared_cache_sleep_v1", True)
    X100, y, rec_ids = test["X"], test["y"], test["rec_ids"]
    saved_y = np.load(source_dir / "y_true.npy")
    if not np.array_equal(y, saved_y):
        raise RuntimeError("test labels differ from frozen source fold")

    X256 = rs._to256(X100)[:, None, :]
    split_seed = _stable_seed(rs.BASE_SPLIT_SEED, dataset, paradigm, split)
    channel_name = sleep.DECODE_CHANNEL[dataset]["name"]
    injector = NoiseInjectorV2(sfreq=rs.RT_SFREQ, seed=43, artifact_partition="test",
                               channel_names=[channel_name])
    injected = injector.inject_dB(X256, "EOG", snr_db=[0.0],
                                  seed=_stable_seed(split_seed, "test", "EOG"))
    noisy256 = X256 + injected["noise"]
    noisy100 = rs._to100(noisy256[:, 0, :])
    existing = source["conditions"]["EOG_0.0dB"]
    if sha256_array(noisy100) != existing["noisy_sha256"]:
        raise RuntimeError("new noisy waveform does not match frozen benchmark condition")

    task = "sleep_sleepedf78_fold01_shared_domainall_v1"
    den256 = denoise_overlap_add(noisy256, "EEGDnet", "EOG", task, True, a.device,
                                 trial_batch_size=128, window_batch=512)
    den100 = rs._to100(den256[:, 0, :])
    denoised_sha256 = sha256_array(den100)
    signal = compute_all_signal_metrics(noisy256, den256, X256, sfreq=256.0)
    np.save(a.out_dir / "y_true.npy", y)

    summary = {}
    person_rows = []
    for clf_name in plan["classifiers"]:
        ckpt = rs._classifier_ckpt_path(source_dir, clf_name)
        recorded = source["training"][rs._training_key(clf_name)]["checkpoint"]
        if sha256_file(ckpt) != recorded["sha256"]:
            raise RuntimeError(f"classifier checkpoint hash mismatch: {clf_name}")
        clf = rs._load_ckpt(source_dir, clf_name)
        rs._to_device(clf, a.device)
        try:
            proba = rs._predict_proba(clf, clf_name, den100, rec_ids)
        finally:
            rs._to_device(clf, "cpu")
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        pred = np.argmax(proba, axis=1).astype(np.int64)
        metrics = compute_task_metrics(y, pred, proba)
        np.save(a.out_dir / f"{clf_name}_y_pred.npy", pred)
        np.save(a.out_dir / f"{clf_name}_y_proba.npy", proba)
        clean = source["clean"][clf_name]["frozen_clean"]
        noisy = existing["noisy"][clf_name]["frozen_clean"]
        generic = existing["denoisers"]["EEGDnet"]["classifiers"][clf_name]["frozen_clean"]
        headroom = clean["macro_f1"] - noisy["macro_f1"]
        recovery = ((metrics["macro_f1"] - noisy["macro_f1"]) / headroom
                    if headroom > 0 else None)
        summary[clf_name] = {"clean": clean, "noisy": noisy, "generic": generic,
                             "target_adapted": metrics, "macro_f1_recovery_ratio": recovery}
        for rec_id, meta in enumerate(test["per_rec"]):
            mask = rec_ids == rec_id
            rm = compute_task_metrics(y[mask], pred[mask], proba[mask])
            person_rows.append({"classifier": clf_name, "recording": meta["recording"],
                                "person": meta["person"], "night": meta["night"], **rm})

    checks = []
    for clf_name in plan["classifiers"]:
        s = summary[clf_name]
        checks.append({"classifier": clf_name,
                       "target_minus_generic": s["target_adapted"]["macro_f1"] - s["generic"]["macro_f1"],
                       "target_minus_noisy": s["target_adapted"]["macro_f1"] - s["noisy"]["macro_f1"]})
    expansion_pass = (all(c["target_minus_generic"] > 0 for c in checks)
                      and any(c["target_minus_noisy"] > 0 for c in checks)
                      and all(c["target_minus_noisy"] > -0.02 for c in checks))
    with (a.out_dir / "person_recording_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(person_rows[0])); w.writeheader(); w.writerows(person_rows)
    payload = {
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(source_manifest_path.read_bytes()).hexdigest(),
        "test_waveform_parity_verified": True,
        "n_test_epochs": int(len(y)), "denoised_sha256": denoised_sha256,
        "signal_metrics": signal,
        "classifiers": summary, "expansion_checks": checks,
        "pilot_expansion_pass": bool(expansion_pass),
        "scope": plan["scope_guardrail"],
    }
    (a.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
