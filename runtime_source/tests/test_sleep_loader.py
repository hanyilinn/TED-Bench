"""Deterministic single-channel sleep loader + fold-plan invariants.

Checks that mirror the offline verified data facts:
  sleepedf78 : 153 recordings / 78 persons (persons 400..482); 75 persons have two
               nights and 3 (413, 436, 452) a single night; x (n,2,3000) in V;
               decode channel ch0 "EEG Fpz-Cz"; loader scales to micro-volt.
  mass_ss3   : 62 recordings / 62 persons (seq 1..64 minus 43, 49); x (n,3000) uV.

These load two real source files from /data2/zjp0212 to compare content exactly,
so they require the source tree to be mounted (as in this repo's other loader tests).
"""
import unittest
from pathlib import Path

import numpy as np

from tasks.sleep import loader_npz as sl


class RecordingParsingTests(unittest.TestCase):
    def test_sleepedf78_recording_parse(self):
        info = sl.recording_info("sleepedf78", "SC4001E0")
        self.assertEqual(info["person"], 400)
        self.assertEqual(info["night"], 1)
        self.assertEqual(info["n_nights"], 2)
        info = sl.recording_info("sleepedf78", "SC4131E0")  # single-night person
        self.assertEqual(info["person"], 413)
        info = sl.recording_info("sleepedf78", "SC4822E0")
        self.assertEqual(info["person"], 482)
        self.assertEqual(info["night"], 2)

    def test_mass_recording_parse(self):
        info = sl.recording_info("mass_ss3", "01-03-0007-PSG")
        self.assertEqual(info["person"], 7)
        self.assertEqual(info["night"], 1)
        # absent seq 43 is an existence fact (checked in dataset enumeration), not a
        # parse fact: the parser accepts any well-formed stem, rejects malformed ones.
        self.assertEqual(sl.recording_info("mass_ss3", "01-03-0043-PSG")["person"], 43)
        with self.assertRaises(ValueError):
            sl.recording_info("mass_ss3", "SC4001E0")
        with self.assertRaises(ValueError):
            sl.recording_info("mass_ss3", "01-03-0007-PSGX")

    def test_dataset_enumerations(self):
        self.assertEqual(len(sl.list_recordings("sleepedf78")), 153)
        self.assertEqual(len(sl.list_recordings("mass_ss3")), 62)
        self.assertEqual(len(sl.subject_order("sleepedf78")), 78)
        self.assertEqual(len(sl.subject_order("mass_ss3")), 62)
        self.assertEqual(sl.subject_order("sleepedf78")[0], 400)
        self.assertEqual(sl.subject_order("sleepedf78")[-1], 482)


class SubjectWiseFoldInvariantTests(unittest.TestCase):
    def _assert_fold_protocol(self, dataset, n_folds, per_test):
        persons = sl.subject_order(dataset)
        folds = sl.subject_wise_folds(dataset)
        self.assertEqual(len(folds), n_folds)
        seen_test, seen_val = set(), set()
        for entry in folds:
            train, val, test = (set(entry["train_persons"]),
                                set(entry["val_persons"]), set(entry["test_persons"]))
            # disjoint and inside the universe
            self.assertFalse(test & val)
            self.assertFalse(test & train)
            self.assertFalse(val & train)
            self.assertTrue(test | val | train == set(persons))
            per_test(train, val, test, entry)
            # each person is test exactly once, val exactly once
            self.assertFalse(seen_test & test)
            self.assertFalse(seen_val & val)
            seen_test |= test
            seen_val |= val
        self.assertEqual(seen_test, set(persons))
        self.assertEqual(seen_val, set(persons))

    def test_sleepedf78_tenfold(self):
        def check(train, val, test, entry):
            self.assertIn(len(test), (7, 8))
            self.assertIn(len(val), (7, 8))
            self.assertEqual(len(train), 78 - len(test) - len(val))
        self._assert_fold_protocol("sleepedf78", 10, check)

    def test_mass_31fold(self):
        def check(train, val, test, entry):
            self.assertEqual(len(test), 2)
            self.assertEqual(len(val), 2)
            self.assertEqual(len(train), 58)
        self._assert_fold_protocol("mass_ss3", 31, check)

    def test_fold_of_person_consistent(self):
        for dataset in ("sleepedf78", "mass_ss3"):
            for person in sl.subject_order(dataset):
                fold = sl.subject_wise_fold_of_person(dataset, person)
                entry = sl.subject_wise_folds(dataset)[fold - 1]
                self.assertIn(person, entry["test_persons"])
                # person must not appear in this fold's train
                self.assertNotIn(person, entry["train_persons"])


class CrossNightPlanTests(unittest.TestCase):
    def test_150_splits_3_skipped(self):
        plan = sl.cross_night_plan()
        self.assertEqual(len(plan["splits"]), 150)          # 75 persons x 2 dirs
        self.assertEqual(len(plan["skipped_persons"]), 3)   # 413, 436, 452
        self.assertEqual({s["person"] for s in plan["skipped_persons"]}, {413, 436, 452})
        # both directions per person, no overlap of train/test nights
        seen_persons = set()
        for split in plan["splits"]:
            seen_persons.add(split["person"])
            self.assertNotEqual(split["train_recording"], split["test_recording"])
        self.assertEqual(len(seen_persons), 75)

    def test_cross_night_uses_two_distinct_nights(self):
        plan = sl.cross_night_plan()
        for split in plan["splits"]:
            train_n = sl.recording_info("sleepedf78", split["train_recording"])["night"]
            test_n = sl.recording_info("sleepedf78", split["test_recording"])["night"]
            self.assertNotEqual(train_n, test_n)
            self.assertIn(train_n, (1, 2))
            self.assertIn(test_n, (1, 2))


class LoadRecordingContentTests(unittest.TestCase):
    def test_sleepedf78_channel_and_unit_scale(self):
        rec = sl.list_recordings("sleepedf78")[0]
        x, y, meta = sl.load_recording("sleepedf78", rec)
        self.assertEqual(meta["channel"], "EEG Fpz-Cz")
        self.assertEqual(meta["unit"], "uV")
        with np.load(Path(meta["source_path"]), allow_pickle=True) as z:
            raw = np.asarray(z["x"])
            raw_y = np.asarray(z["y"])
        np.testing.assert_array_equal(x, (raw[:, 0, :].astype(np.float32) * 1e6).astype(np.float32))
        np.testing.assert_array_equal(y, raw_y.astype(np.int32))
        self.assertEqual(x.shape[1], sl.EPOCH_POINTS)
        self.assertLessEqual(set(np.unique(y)), set(range(5)))

    def test_mass_identity(self):
        rec = sl.list_recordings("mass_ss3")[0]
        x, y, meta = sl.load_recording("mass_ss3", rec)
        self.assertEqual(meta["channel"], "EEG C3-LER")
        with np.load(Path(meta["source_path"]), allow_pickle=True) as z:
            raw = np.asarray(z["x"])
        np.testing.assert_array_equal(x, raw.astype(np.float32))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(y.dtype, np.int32)

    def test_all_recordings_loadable_geometry(self):
        # Geometry-only sweep across every recording (cheap: no full copy compare).
        for dataset in ("sleepedf78", "mass_ss3"):
            for rec in sl.list_recordings(dataset):
                x, y, meta = sl.load_recording(dataset, rec)
                self.assertEqual(x.shape[1], sl.EPOCH_POINTS)
                self.assertEqual(x.ndim, 2)
                self.assertEqual(len(x), len(y))
                self.assertEqual(meta["n_epochs"], len(y))
                self.assertEqual(sum(meta["class_counts"]), len(y))


class RoundtripFidelityTests(unittest.TestCase):
    def test_resample_100_to_256_and_back_rrmse(self):
        """Clean 100 Hz epoch -> 256 Hz -> 100 Hz must be near lossless."""
        from scipy.signal import resample_poly
        rng = np.random.default_rng(0)
        t = np.arange(sl.EPOCH_POINTS) / sl.FS
        # band-limited-ish synthetic EEG (a few oscillations + noise)
        x = (3 * np.sin(2 * np.pi * 10 * t) + 1.5 * np.sin(2 * np.pi * 1.2 * t)
             + rng.normal(0, 0.1, sl.EPOCH_POINTS)).astype(np.float32)
        up = resample_poly(x.astype(np.float64), up=256, down=100)
        back = resample_poly(up, up=100, down=256)
        back = back[: sl.EPOCH_POINTS]
        rrmse = float(np.sqrt(np.mean((back - x) ** 2)) / np.sqrt(np.mean(x ** 2)))
        self.assertLess(rrmse, 0.05)
        self.assertEqual(len(up), sl.EPOCH_POINTS * 256 // 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
