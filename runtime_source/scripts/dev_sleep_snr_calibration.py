#!/usr/bin/env python3
"""What SNR the sleep branch's `_snr_dB` labels actually deliver, measured.

Why this exists.  `NoiseInjectorV2.inject()` calibrates the artifact against
`rms(bandpass_1-45(clean))` -- it bandpasses the clean EEG at 1-45 Hz before
measuring it (see `_preprocess_eeg`).  The sleep runner does not use the
injector's `noisy` output; it takes the residual and adds it to the *raw*
256 Hz signal:

    noisy_256 = X_test_256 + injected["noise"] * scale      # run_sleep_artifact_eval.py

so the 1-45 Hz filter never bounds the decode signal, but it *does* set how much
noise gets added.  Two consequences, both measurable:

  1. calibration offset  the numerator is rms(1-45 Hz clean) while the decode
     signal is the raw clean, whose rms is inflated by sub-1 Hz drift.  In sleep
     that drift is 33% (EDF) / 47% (MASS) of the power, so the injected noise is
     quieter than the label claims.
  2. artifact-rate offset  the artifact is generated at 256 Hz and the decode
     grid is 100 Hz (Nyquist 50), so whatever the artifact has above 50 Hz never
     reaches a classifier.  EOG/ECG/motion are low-frequency and keep their rms;
     EMG is broadband and loses about half of it.  This is *sleep-specific*:
     SSVEP uses the same residual convention but never downsamples the artifact,
     so it has no per-artifact-type split.

Neither effect changes the sign of anything measured inside a single condition --
every comparison in the grid is made at one realised SNR.  What they change is
what the SNR axis means, and whether artifacts are comparable to each other:
EMG is injected ~5.8 dB weaker than EOG/ECG at the same nominal label, so the
per-artifact ranking must be read with that in mind.

Reports realised SNR at the decode grid for every (dataset, noise type) at the
nominal 0 dB reference, plus the two factors separately.  Sampled epochs from one
representative recording per dataset, so these are estimates: the drift share
differs by recording, and the calibration offset moves by ~1-2 dB across subsets
of the same recording.  The *rate* factor (see `rate keep`) does not move -- it is
a property of the filter, not of the data -- and that is the one that breaks
per-artifact comparability.

Run: python scripts/dev_sleep_snr_calibration.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import scipy.signal as ss

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy.signal import butter, sosfiltfilt  # noqa: E402

from tasks.sleep import loader_npz as sleep  # noqa: E402
from utils.noise_injector_v2 import NoiseInjectorV2  # noqa: E402

RT_UP, RT_DOWN = 64, 25          # 100 -> 256, matching the runner
RT_SFREQ = 256.0
N_EPOCHS = 256
NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")
# One representative recording per dataset: the offset is a property of the
# filter and the drift share, not of the subject.
PROBE = {"sleepedf78": "SC4001E0", "mass_ss3": "01-03-0001-PSG"}


def _bandpass(x: np.ndarray, lo: float, hi: float, fs: float,
              order: int = 3) -> np.ndarray:
    """The injector's own 1-45 Hz design, order 3, zero-phase."""
    sos = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band",
                 output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def _sample_epochs(dataset: str) -> np.ndarray:
    """(n, 3000) micro-volt epochs, deterministic subset, decode channel only."""
    rec = PROBE[dataset]
    x, _, _ = sleep.load_recording(dataset, rec)
    rng = np.random.RandomState(0)
    idx = rng.choice(len(x), min(N_EPOCHS, len(x)), replace=False)
    return np.asarray(x[idx], dtype=np.float32)


def main() -> int:
    print(f"{'dataset':11s} {'noise':7s} {'nominal':>8s} {'realised':>9s} "
          f"{'bp gain':>8s} {'rate keep':>10s}")
    rows = []
    for dataset in ("sleepedf78", "mass_ss3"):
        x100 = _sample_epochs(dataset)
        x256 = ss.resample_poly(x100, RT_UP, RT_DOWN, axis=-1)[:, None, :]
        c100 = float(np.sqrt(np.mean(x100 ** 2)))
        # factor 1: how much rms the injector's own 1-45 Hz filter removes
        bp_gain = float(np.sqrt(np.mean(_bandpass(x256, 1.0, 45.0,
                                                  RT_SFREQ) ** 2))
                        / np.sqrt(np.mean(x256 ** 2)))
        injector = NoiseInjectorV2(
            sfreq=RT_SFREQ, seed=43, artifact_partition="test",
            channel_names=[sleep.DECODE_CHANNEL[dataset]["name"]])
        for noise_type in NOISE_TYPES:
            inj = injector.inject_dB(x256, noise_type, snr_db=[0.0], seed=7)
            noise = inj["noise"]
            n256 = float(np.sqrt(np.mean(noise ** 2)))
            n100 = float(np.sqrt(np.mean(
                ss.resample_poly(noise[:, 0, :], RT_DOWN, RT_UP, axis=-1) ** 2)))
            realised = 20.0 * np.log10(c100 / n100)
            rate_keep = n100 / n256
            print(f"{dataset:11s} {noise_type:7s} {0.0:+8.1f} {realised:+9.2f} "
                  f"{20 * np.log10(bp_gain):+8.2f} {rate_keep:10.1%}")
            rows.append((dataset, noise_type, realised, bp_gain, rate_keep))
        print()

    spread = {}
    for dataset, noise_type, realised, _, _ in rows:
        spread.setdefault(dataset, []).append((noise_type, realised))
    print("per-artifact-type spread at the same nominal label "
          "(this is the confound):")
    for dataset, vals in spread.items():
        vals.sort(key=lambda v: -v[1])          # descending realised SNR
        easiest, harshest = vals[0], vals[-1]
        print(f"  {dataset:11s} " + "  ".join(f"{n} {r:+.2f}" for n, r in vals)
              + f"   -> {easiest[0]} is {easiest[1] - harshest[1]:.2f} dB "
                f"easier than the harshest ({harshest[0]})")
    print("\nNote: EMG is the *easiest* condition on the realised axis.  Its "
          "negative\nrecovery is therefore not explained by a harsh artifact "
          "-- it is a statement\nabout what the denoisers do at mild noise.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
