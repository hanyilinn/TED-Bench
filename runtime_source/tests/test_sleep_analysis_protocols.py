"""Regression tests for the sleep analysis layer's protocol handling.

Both tests here lock down *silent* failures found on 2026-09-14, after the
Phase-2 grid finished and the significance report turned out to cover only
`frozen_clean` and `noise_augmented`:

1. `denoiser_aware` owns one clean model per denoiser, so `clean.denoiser_aware`
   is a {denoiser: metrics} map rather than a metrics dict.  The analyzer
   collapsed it into a single protocol-level cell, which produced a clean row
   carrying `n_epochs` and no metrics at all -- visibly blank in
   clean_baseline_check.csv, and easy to read as "not evaluated yet".
2. The significance layer discovered its paired-test units from the CLEAN store
   alone.  With (1) in place that store had no usable DA cell, so `units_of`
   returned an empty list for the protocol, every DA delta came back empty, and
   `if len(d)` skipped every row: the whole DA arm vanished from the report with
   no warning.  Unit discovery must not be able to lose a protocol because one
   leaf of it is missing.

Run with: python -m unittest tests.test_sleep_analysis_protocols
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "analysis_sleep_artifact_eval"))

import analyze_sleep_artifact_eval as analyzer  # noqa: E402
import paper_significance_sleep as sig  # noqa: E402

DENOISERS = ("EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet")
CONDITIONS = ("EOG_-5.0dB", "EMG_-5.0dB", "ECG_-5.0dB", "motion_-5.0dB")
CLF = "AttnSleep"


def _metrics(value: float) -> dict:
    row = {"accuracy": value, "balanced_accuracy": value, "kappa": value,
           "macro_f1": value}
    for i in range(5):
        row[f"f1_class_{i}"] = value
    return row


def _manifest(frozen_clean: float, aug_clean: float, da_clean: float,
              noisy_frozen: float, denoised_da: float) -> dict:
    """One split's manifest in the real schema, all leaves populated."""
    return {
        "classifiers": [CLF],
        "clean": {
            CLF: {
                "frozen_clean": _metrics(frozen_clean),
                "noise_augmented": _metrics(aug_clean),
                "denoiser_aware": {d: _metrics(da_clean) for d in DENOISERS},
            }
        },
        "conditions": {
            c: {
                "noisy": {CLF: {"frozen_clean": _metrics(noisy_frozen),
                                "noise_augmented": _metrics(noisy_frozen)}},
                "denoisers": {
                    d: {"classifiers": {CLF: {
                        "frozen_clean": _metrics(noisy_frozen),
                        "noise_augmented": _metrics(noisy_frozen),
                        "denoiser_aware": _metrics(denoised_da)}}}
                    for d in DENOISERS
                },
            }
            for c in CONDITIONS
        },
    }


class CleanCellsPerDenoiser(unittest.TestCase):
    """(1) The analyzer must not flatten DA's per-denoiser clean map."""

    def test_da_clean_rows_carry_metrics_and_a_denoiser(self):
        manifest = _manifest(frozen_clean=0.70, aug_clean=0.72, da_clean=0.68,
                             noisy_frozen=0.30, denoised_da=0.65)
        cells = analyzer._clean_cells(manifest, [CLF])
        by_proto = {}
        for clf, proto, den, metrics in cells:
            by_proto.setdefault(proto, []).append((den, metrics))

        self.assertEqual(len(by_proto["frozen_clean"]), 1)
        self.assertEqual(by_proto["frozen_clean"][0][0], "")
        self.assertEqual(by_proto["frozen_clean"][0][1]["macro_f1"], 0.70)

        da = by_proto["denoiser_aware"]
        self.assertEqual(len(da), len(DENOISERS))
        self.assertEqual({den for den, _ in da}, set(DENOISERS))
        for den, metrics in da:
            self.assertTrue(den, "DA clean rows must name their denoiser")
            self.assertEqual(metrics["macro_f1"], 0.68,
                             "DA clean metrics must survive, not come out blank")

    def test_metric_row_reports_the_da_clean_value(self):
        manifest = _manifest(frozen_clean=0.70, aug_clean=0.72, da_clean=0.68,
                             noisy_frozen=0.30, denoised_da=0.65)
        rows = [analyzer.metric_row(clf, proto, "clean", None, den or None, m)
                for clf, proto, den, m in analyzer._clean_cells(manifest, [CLF])]
        da_rows = [r for r in rows if r["protocol"] == "denoiser_aware"]
        self.assertEqual(len(da_rows), len(DENOISERS))
        for row in da_rows:
            self.assertNotEqual(row["macro_f1"], "")
            self.assertIn(row["denoiser"], DENOISERS)


class DenoiserAwareSurvivesTheHeadline(unittest.TestCase):
    """(2) A protocol with no protocol-level clean leaf must still be tested."""

    def _write_long_csv(self, path: Path, n_splits: int = 4) -> None:
        fields = list(analyzer.metric_row(CLF, "frozen_clean", "clean", None,
                                          None, {}))
        fields = ["dataset", "paradigm", "split"] + fields
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for i in range(n_splits):
                split = f"fold_{i + 1:02d}"
                for proto, den in (("frozen_clean", ""),
                                   ("noise_augmented", "")):
                    row = analyzer.metric_row(CLF, proto, "clean", None, None,
                                              _metrics(0.70))
                    row.update(dataset="mass_ss3", paradigm="subject_wise",
                               split=split)
                    writer.writerow(row)
                # denoiser_aware clean: per denoiser, exactly as the fixed
                # analyzer emits it -- and deliberately NOT as a single
                # protocol-level row, which is the shape that used to break
                # unit discovery.
                for den in DENOISERS:
                    row = analyzer.metric_row(CLF, "denoiser_aware", "clean",
                                              None, den, _metrics(0.68))
                    row.update(dataset="mass_ss3", paradigm="subject_wise",
                               split=split)
                    writer.writerow(row)
                for cond in CONDITIONS:
                    for proto in ("frozen_clean", "noise_augmented"):
                        row = analyzer.metric_row(CLF, proto, "noisy", cond,
                                                  None, _metrics(0.30))
                        row.update(dataset="mass_ss3", paradigm="subject_wise",
                                   split=split)
                        writer.writerow(row)
                    for den in DENOISERS:
                        for proto, value in (("frozen_clean", 0.25),
                                             ("noise_augmented", 0.22),
                                             ("denoiser_aware", 0.62)):
                            row = analyzer.metric_row(CLF, proto, "denoised",
                                                      cond, den,
                                                      _metrics(value))
                            row.update(dataset="mass_ss3",
                                       paradigm="subject_wise", split=split)
                            writer.writerow(row)

    def test_units_and_deltas_exist_for_denoiser_aware(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "task_metrics_long.csv"
            self._write_long_csv(path)
            sig.initialize(str(path), "macro_f1")

            units = sig.units_of("mass_ss3", "subject_wise", CLF,
                                 "denoiser_aware")
            self.assertEqual(units, ["fold_01", "fold_02", "fold_03", "fold_04"])

            for fn in (sig.delta_recovery_family, sig.delta_net_family):
                d = fn("mass_ss3", "subject_wise", CLF, "denoiser_aware",
                       "all_noisy")
                self.assertEqual(len(d), 4, f"{fn.__name__} dropped DA units")

            # DA denoised (0.62) beats the frozen raw-noisy reference (0.30).
            d = sig.delta_recovery_family("mass_ss3", "subject_wise", CLF,
                                          "denoiser_aware", "all_noisy")
            self.assertAlmostEqual(float(d.mean()), 32.0, places=6)

    def test_headroom_is_defined_only_for_protocols_that_see_raw_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "task_metrics_long.csv"
            self._write_long_csv(path)
            sig.initialize(str(path), "macro_f1")
            # DA has no raw-noisy leaf, so its headroom is undefined rather than
            # silently equal to frozen_clean's.
            self.assertEqual(
                len(sig.delta_headroom("mass_ss3", "subject_wise", CLF,
                                       "denoiser_aware", "all_noisy")), 0)
            self.assertEqual(
                len(sig.delta_headroom("mass_ss3", "subject_wise", CLF,
                                       "frozen_clean", "all_noisy")), 4)

    def test_protocol_contrast_covers_denoiser_aware(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "task_metrics_long.csv"
            self._write_long_csv(path)
            sig.initialize(str(path), "macro_f1")
            d = sig.delta_protocol("mass_ss3", "subject_wise", CLF, "all_noisy",
                                   "denoiser_aware", "frozen_clean")
            self.assertEqual(len(d), 4)
            # It is the difference of the two recoveries: DA (0.62-0.30 = +0.32)
            # minus frozen (0.25-0.30 = -0.05) = +0.37.
            self.assertAlmostEqual(float(d.mean()), 37.0, places=6)


if __name__ == "__main__":
    unittest.main()
