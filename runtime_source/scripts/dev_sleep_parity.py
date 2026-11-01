#!/usr/bin/env python3
"""Clean sleep-staging parity + recipe-calibration harness (writes NO result root).

Brings up the two vendored decoders on real data at small cost so the sleep branch
can freeze its training recipe and check throughput *before* committing GPU-hours.
Two checks are offered (each independent, run what you need):

  1. --mode within_subject  (default): for each listed person, train both decoders
     on that person's night 1 (head 80 % train / tail 20 % early-stop val, the same
     val scheme the cross-night paradigm uses) and report staging on the unseen
     night 2.  This is the fastest "is the pipeline sane" signal and lands in the
     within-subject accuracy regime (~0.80+ when working).
  2. --mode cross_subject: a subject-wise mini-fold over the first N train subjects
     plus N_val validation subjects, tested on the first --test-subjects subjects.
     Reports accuracy / macro-F1 / kappa and per-epoch wall-clock so we can
     extrapolate to a real 10-/31-fold rollout.

Everything is derived from the read-only source npz through tasks/sleep/loader_npz
(single source of truth); no prepared_cache / results tree is touched.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tasks.sleep import loader_npz as sleep
from classifiers.task_specific.attnsleep_torch import AttnSleepClassifier
from classifiers.task_specific.deepsleepnet_torch import DeepSleepNetClassifier

import sklearn.metrics as skm


def _metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "macro_f1": float(skm.f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "cohen_kappa": float(skm.cohen_kappa_score(y_true, y_pred)),
    }


def _per_class_f1(y_true, y_pred) -> Dict[str, float]:
    report = skm.classification_report(y_true, y_pred, labels=list(range(5)),
                                       output_dict=True, zero_division=0)
    return {sleep.STAGE_NAMES[c]: round(float(report[str(c)]["f1-score"]), 3)
            for c in range(5)}


def _load_records(records: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate recordings into (X, y, rec_ids); rows stay in night order."""
    Xs, ys, rec = [], [], []
    for rec_id, recording in enumerate(records):
        x, y, _ = sleep.load_recording("sleepedf78", recording)
        Xs.append(x)
        ys.append(y)
        rec.append(np.full(len(y), rec_id, dtype=np.int64))
    return (np.concatenate(Xs).astype(np.float32, copy=False),
            np.concatenate(ys).astype(np.int64, copy=False),
            np.concatenate(rec))


def run_classifiers(X_train, y_train, rec_ids, X_val, y_val, val_rec_ids,
                    X_test, y_test, test_rec_ids, device, args, label: str):
    results = {}
    for name in args.classifiers:
        if name == "AttnSleep":
            clf = AttnSleepClassifier(
                device=device, seed=args.seed, epochs=args.attn_epochs,
                patience=args.patience, batch_size=args.attn_batch)
        else:
            clf = DeepSleepNetClassifier(
                device=device, seed=args.seed, cnn_epochs=args.dsn_cnn_epochs,
                seq_epochs=args.dsn_seq_epochs, patience=args.patience,
                cnn_batch_size=args.dsn_cnn_batch, seq_batch_size=args.dsn_seq_batch,
                seq_batches_per_epoch=args.dsn_seq_bpe, val_eval_stride=args.dsn_val_stride)
        t0 = time.time()
        clf.fit(X_train, y_train, X_val=X_val, y_val=y_val,
                rec_ids=rec_ids, val_rec_ids=val_rec_ids, verbose=True)
        fit_s = time.time() - t0
        t0 = time.time()
        if name == "DeepSleepNet":
            pred = clf.predict(X_test, rec_ids=test_rec_ids)
        else:
            pred = clf.predict(X_test)
        pred_s = time.time() - t0
        m = _metrics(y_test, pred)
        print(f"\n== {label} | {name} ==")
        print(f"  fit {fit_s:.1f}s ({fit_s/60:.1f} min), predict {pred_s:.1f}s, "
              f"n_train {len(y_train)} n_test {len(y_test)}")
        print(f"  metrics {m}")
        print(f"  per-class F1 {_per_class_f1(y_test, pred)}")
        results[name] = {"fit_s": fit_s, "predict_s": pred_s, **m}
    return results


def run_within_subject(persons: List[int], device: str, args) -> None:
    print(f"--- within-subject (night1 train -> night2 test) persons {persons} ---")
    all_out = {}
    for person in persons:
        recs = sleep.recordings_of_person("sleepedf78", person)
        if len(recs) != 2:
            print(f"person {person}: {len(recs)} recordings, skipping")
            continue
        n1 = sorted(recs, key=lambda r: sleep.recording_info("sleepedf78", r)["night"])[0]
        n2 = [r for r in recs if r != n1][0]
        X1, y1, _ = _load_records([n1])
        X2, y2, _ = _load_records([n2])
        split = int(len(y1) * 0.8)
        Xtr, ytr = X1[:split], y1[:split]
        Xva, yva = X1[split:], y1[split:]
        rid = np.zeros(len(ytr), dtype=np.int64)
        vrid = np.zeros(len(yva), dtype=np.int64)
        t2 = np.zeros(len(y2), dtype=np.int64)
        out = run_classifiers(Xtr, ytr, rid, Xva, yva, vrid, X2, y2, t2,
                              device, args, label=f"person {person} ({n1}->{n2})")
        all_out[person] = out
    if all_out:
        print("\n--- within-subject clean summary ---")
        for person, out in all_out.items():
            for name, m in out.items():
                print(f"  p{person} {name}: acc {m['accuracy']:.3f} "
                      f"macroF1 {m['macro_f1']:.3f}")


def run_cross_subject(args, device: str) -> None:
    order = sleep.subject_order("sleepedf78")
    n_train = min(args.train_subjects, len(order) - args.test_subjects - args.val_subjects)
    train_p = order[:n_train]
    val_p = order[n_train:n_train + args.val_subjects]
    test_p = order[n_train + args.val_subjects:
                    n_train + args.val_subjects + args.test_subjects]
    def records_of(persons):
        recs = [r for p in persons for r in sleep.recordings_of_person("sleepedf78", p)]
        return sorted(recs, key=lambda r: (sleep.recording_info("sleepedf78", r)["person"],
                                           sleep.recording_info("sleepedf78", r)["night"]))
    print(f"--- cross-subject mini-fold: train {len(train_p)} val {len(val_p)} "
          f"test {len(test_p)} persons ---")
    Xtr, ytr, trids = _load_records(records_of(train_p))
    Xva, yva, vaids = _load_records(records_of(val_p))
    Xte, yte, teids = _load_records(records_of(test_p))
    run_classifiers(Xtr, ytr, trids, Xva, yva, vaids, Xte, yte, teids,
                    device, args, label="cross-subject mini")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["within_subject", "cross_subject"],
                    default="within_subject")
    ap.add_argument("--persons", type=int, nargs="+", default=[400, 401])
    ap.add_argument("--train-subjects", type=int, default=20)
    ap.add_argument("--val-subjects", type=int, default=4)
    ap.add_argument("--test-subjects", type=int, default=2)
    ap.add_argument("--classifiers", nargs="+", choices=["AttnSleep", "DeepSleepNet"],
                    default=["AttnSleep", "DeepSleepNet"])
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attn-epochs", type=int, default=50)
    ap.add_argument("--attn-batch", type=int, default=64)
    ap.add_argument("--dsn-cnn-epochs", type=int, default=20)
    ap.add_argument("--dsn-seq-epochs", type=int, default=15)
    ap.add_argument("--dsn-cnn-batch", type=int, default=256)
    ap.add_argument("--dsn-seq-batch", type=int, default=16)
    ap.add_argument("--dsn-seq-bpe", type=int, default=None,
                    help="seq window batches per epoch (default: windows//batch//2)")
    ap.add_argument("--dsn-val-stride", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    if args.mode == "within_subject":
        run_within_subject(args.persons, args.device, args)
    else:
        run_cross_subject(args, args.device)


if __name__ == "__main__":
    main()
