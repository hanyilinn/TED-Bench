"""The lr/patience override must be plumbed, documented, and off by default.

Motivation (2026-09-14): AttnSleep sits ~10 pp under its published Sleep-EDF-78
macro-F1 while DeepSleepNet sits ~1.5 pp under its own.  The distinguishing
evidence is *when* each peaks -- AttnSleep's best epoch is 2-4 on all ten EDF
folds ({2,2,2,2,3,3,3,4,4,4}) against DeepSleepNet's 2..24, i.e. AttnSleep
reaches its final, poor solution within a few steps and no amount of extra
epochs helps.  That is an optimization signature, so the control is a learning
rate sweep, and it needs a way to change the lr without editing the adapter's
recipe constant -- editing the constant would silently rewrite the recipe the
headline grid was trained with.

What these tests lock down:

1. defaults are untouched: with no override the kwargs equal the adapters'
   module constants, so an ordinary run stays bit-identical to the frozen
   recipe (this is the property that makes the control a control);
2. an override reaches *both* classifiers -- they share one Adam lr -- and is
   coerced, so a string from argparse cannot leak into the optimizer;
3. the override is recorded in run_config.  A control run that is not
   distinguishable from a headline run by its manifest alone is a provenance
   hole: the two would carry the same recipe fingerprint.
4. the Phase-2 parser accepts the same flags, because it calls R's helpers on
   its own namespace (a missing attribute there is an AttributeError at run
   time, not at parse time).

Run with: python -m unittest tests.test_sleep_tuning_override
"""

import argparse
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import run_sleep_artifact_eval as R  # noqa: E402


def _args(**over):
    base = dict(model_seed=42, gpu="0", epochs_override=None, max_fit_epochs=None,
                max_val_epochs=None, max_test_epochs=None, dsn_seq_bpe=None,
                denoise_batch_size=128, from_scratch=False, lr_override=None,
                patience_override=None)
    base.update(over)
    return argparse.Namespace(**base)


class DefaultsAreUntouched(unittest.TestCase):
    def test_no_override_reproduces_the_adapters_constants(self):
        for name, lr, patience in (
                ("AttnSleep", R.ATTN_DEFAULT_LR, R.ATTN_DEFAULT_PATIENCE),
                ("DeepSleepNet", R.DSN_DEFAULT_LR, R.DSN_DEFAULT_PATIENCE)):
            kw = R._classifier_kwargs(_args(), name, seed=42)
            self.assertEqual(kw["lr"], lr)
            self.assertEqual(kw["patience"], patience)

    def test_run_config_reports_no_override(self):
        cfg = R._run_config(_args())
        self.assertIsNone(cfg["lr_override"])
        self.assertIsNone(cfg["patience_override"])


class OverrideReachesBothClassifiers(unittest.TestCase):
    def test_lr_and_patience_are_applied_to_both(self):
        args = _args(lr_override=3e-4, patience_override=30)
        for name in ("AttnSleep", "DeepSleepNet"):
            kw = R._classifier_kwargs(args, name, seed=42)
            self.assertEqual(kw["lr"], 3e-4, name)
            self.assertEqual(kw["patience"], 30, name)
            self.assertIsInstance(kw["lr"], float)

    def test_override_is_recorded_for_provenance(self):
        cfg = R._run_config(_args(lr_override=1e-4, patience_override=25))
        self.assertEqual(cfg["lr_override"], 1e-4)
        self.assertEqual(cfg["patience_override"], 25)

    def test_override_does_not_disturb_the_other_recipe_fields(self):
        plain = R._classifier_kwargs(_args(), "AttnSleep", seed=7)
        tuned = R._classifier_kwargs(_args(lr_override=1e-4), "AttnSleep", seed=7)
        differing = {k for k in plain if plain[k] != tuned[k]}
        self.assertEqual(differing, {"lr"})


class Phase2ParserAcceptsThem(unittest.TestCase):
    def test_phase2_flags_parse(self):
        import run_sleep_phase2_eval as P2

        argv = sys.argv
        try:
            sys.argv = ["x", "--dataset", "sleepedf78", "--paradigm", "subject_wise",
                        "--split", "fold_01", "--lr-override", "3e-4",
                        "--patience-override", "30"]
            ns = P2.parse_args()
        finally:
            sys.argv = argv
        self.assertEqual(ns.lr_override, 3e-4)
        self.assertEqual(ns.patience_override, 30)
        # The helpers Phase 2 borrows from R must work on Phase 2's namespace.
        self.assertEqual(
            R._classifier_kwargs(ns, "AttnSleep", seed=42)["lr"], 3e-4)
        self.assertEqual(R._run_config(ns)["lr_override"], 3e-4)


if __name__ == "__main__":
    unittest.main()
