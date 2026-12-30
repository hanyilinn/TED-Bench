"""The v2.1 nominal 0-dB test realizations, shared by evaluation and the CPU audit."""
from functools import lru_cache
import importlib.util
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _import_noise_injector_v2():
    """Load the bundled injector without touching TSception's top-level utils module."""
    path = Path(__file__).resolve().parents[2] / "src/mtb_eeg/_runtime/utils/noise_injector_v2.py"
    spec = importlib.util.spec_from_file_location("_snr10_noise_injector_v2", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load noise injector from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NoiseInjectorV2


def resolve_noise_dir(legacy_root):
    directory = Path(legacy_root) / "denoisers" / "noise_source"
    return directory if directory.is_dir() else None


def noise_dir_kwargs(legacy_root):
    directory = resolve_noise_dir(legacy_root)
    return {"noise_dir": directory} if directory is not None else {}


def test_noises(clean, injector, artifacts, seed_for, *, raw=None, inband_sfreq=None):
    """Yield singles first, then the composite made from the original EOG and EMG."""
    from ssvep_metrics_utils import make_composite_noise, make_inband_scaled_noise

    components = {}
    for art in artifacts:
        result = injector.inject_dB(clean if raw is None else raw, art,
                                    snr_db=[0.0], seed=seed_for(art))
        if raw is None:
            noise = result["noise"]
        else:
            noise = (result["noisy"][:len(clean)].astype(np.float32) - clean).astype(np.float32)
        del result
        if inband_sfreq is not None:
            noise = make_inband_scaled_noise(clean, noise, 0.0, sfreq=inband_sfreq)
        if art in ("EOG", "EMG"):
            components[art] = noise
        yield art, noise
    eog, emg = components["EOG"], components["EMG"]
    if inband_sfreq is None:
        composite = make_composite_noise(eog, emg, snr_db=0.0, x_clean=clean)
    else:
        composite = make_inband_scaled_noise(clean, 0.7071 * eog + 0.7071 * emg,
                                            0.0, sfreq=inband_sfreq)
    yield "EOG+EMG", composite


def seeded_test_noises(runtime, clean, artifacts, fold_seed, sfreq, channels, *, inband=False, noise_dir=None):
    NoiseInjectorV2 = _import_noise_injector_v2()

    injector = NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test",
                               channel_names=channels, **({} if noise_dir is None else {'noise_dir': noise_dir}))
    if injector.artifact_partition != "test":
        raise AssertionError("Evaluation requires held-out test artifacts")
    yield from test_noises(clean, injector, artifacts,
                           lambda art: runtime._stable_seed(fold_seed, "test", art),
                           inband_sfreq=sfreq if inband else None)


def deap_test_noises(base, registry, source, subject, clean, artifacts):
    NoiseInjectorV2 = _import_noise_injector_v2()

    v_raw, _ = base.load_subject(source, "V", subject)
    raw = base.segments_to_continuous(v_raw)
    injector = NoiseInjectorV2(
        sfreq=128.0, seed=base.stable_seed(20260926, "v2_test_injector", subject),
        noise_dir=Path(registry["noise_root"]), artifact_partition="test",
        split_seed=1, channel_names=list(base.CHANNELS))
    if injector.artifact_partition != "test":
        raise AssertionError("Evaluation requires held-out test artifacts")
    yield from test_noises(clean, injector, artifacts,
                           lambda art: base.stable_seed(20260926, subject, art), raw=raw)


def calibrate_decoder100_v2(clean100, noise256, to100):
    """Match per-epoch AC standard deviations after the actual decoder resampling."""
    calibrated = np.empty_like(noise256)
    for i in range(0, len(clean100), 128):
        sl = slice(i, i + 128)
        clean_std = np.std(clean100[sl], axis=-1, dtype=np.float64)
        noise_std = np.std(to100(noise256[sl, 0, :]), axis=-1, dtype=np.float64)
        if (not np.all(np.isfinite(clean_std) & np.isfinite(noise_std))
                or np.any((noise_std == 0) & (clean_std > 0))):
            raise ValueError("Cannot calibrate nonfinite or AC-silent noise")
        scale = np.divide(clean_std, noise_std, out=np.zeros_like(clean_std), where=noise_std > 0)
        calibrated[sl] = noise256[sl] * scale[:, None, None]
    return calibrated


def calibrate_decoder100(clean100, noise256, to100):
    """Match each epoch's uncentered mean-square power at the decoder input."""
    calibrated = np.empty_like(noise256)
    for i in range(0, len(clean100), 128):
        sl = slice(i, i + 128)
        noise100 = to100(noise256[sl, 0, :])
        pc = np.mean(np.square(clean100[sl], dtype=np.float64), axis=-1)
        pn = np.mean(np.square(noise100, dtype=np.float64), axis=-1)
        if not np.all(np.isfinite(pc) & np.isfinite(pn)) or np.any((pn == 0) & (pc > 0)):
            raise ValueError("Cannot calibrate nonfinite power or silent noise on a non-silent epoch")
        # A silent clean epoch has zero target noise power, including when both are silent.
        ratio = np.divide(pc, pn, out=np.zeros_like(pc), where=pn > 0)
        calibrated[sl] = noise256[sl] * np.sqrt(ratio)[:, None, None]
    return calibrated


def prepare_conditions(clean, noise_iter, predict, single_snrs, composite_snrs, calibrate=None,
                       *, remix_composite=False):
    """Score identical 0-dB realizations and calibrated baselines for every method."""
    noises, scores = {}, {}
    for art, noise in noise_iter:
        if remix_composite and art == "EOG+EMG":
            # Equal AC powers at 100 Hz. Recalibration below handles covariance.
            noise = 0.7071 * noises["EOG"] + 0.7071 * noises["EMG"]
        if calibrate is not None:
            noise = calibrate(noise)
        noises[art] = noise
        for snr in composite_snrs if art == "EOG+EMG" else single_snrs:
            noisy = (clean + noise * (10.0 ** (-0.05 * snr))).astype(np.float32)
            scores[f"{art}_{snr:.1f}dB"] = predict(noisy)
    return noises, scores
