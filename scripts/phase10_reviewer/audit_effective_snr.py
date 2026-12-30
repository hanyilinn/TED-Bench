"""CPU audit of v2.1 test realizations at nominal 0 dB, before learned layers."""
from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
from mtb_eeg._runtime.benchmark_v1.deap_extension import context as deap_context
ensure_runtime_on_path()
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

MTB = package_root()
LEGACY = paths().cache_root
COUNTS = {"mi_bci": 9, "openbmi_mi": 54, "emotion_deap": 20,
          "sleep": 5, "ssvep_bench": 35}


def mi_units(root, dataset):
    import run_mi_v2_artifact_eval as R
    from classifiers.external.ifnet import _filter_bank
    from run_openbmi_snr10 import OPENBMI_SM20_CHANNELS
    from run_snr10_benchmark import ARTIFACTS, MI_CHANNELS, seeded_test_noises

    prefix, fallback = ("A", MI_CHANNELS) if dataset == "mi_bci" else ("S", OPENBMI_SM20_CHANNELS)
    for number in range(1, COUNTS[dataset] + 1):
        subject = f"{prefix}{number:02d}"
        split = root / "results_mi_v2_artifact_eval" / dataset / "cross_session" / subject
        src = json.loads((split / "manifest.json").read_text())
        meta = src["split_meta"]
        folder = root / meta["cache_root"] / src["split"]
        arrays = json.loads((folder / "manifest.json").read_text())["arrays"]
        x = np.asarray(R.load_array(folder, arrays["session2_clean"], verify_hash=False), np.float32)
        window = R._Window(*src["window"])
        def crop(z):
            return R._window(window, z)
        domains = {"EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass": crop,
                   "IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank":
                       lambda z: _filter_bank(crop(z).astype(np.float64), 256.0)}
        noises = seeded_test_noises(R, x, ARTIFACTS, meta["fold_seed"], 256.,
                                    list(meta.get("channels") or []) or fallback)
        yield subject, x, noises, domains


def sleep_units(root):
    import run_sleep_artifact_eval as R
    import torch
    from classifiers.task_specific.attnsleep_torch import _per_epoch_zscore
    from classifiers.task_specific.deepsleepnet_torch import _zscore
    from run_snr10_benchmark import ARTIFACTS, _load_mod, seeded_test_noises
    from tasks.sleep import loader_npz

    ds = "mass_ss3"
    ns = SimpleNamespace(dataset=ds, cache_dir=root / "prepared_cache_sleep_v1",
                         verify_cache_hashes=False)
    helpers = _load_mod("mtb_sleep_v21", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    def native(z):
        return R._to100(z[:, 0, :])[:, None, :]
    domains = {"AttnSleep and DeepSleepNet, native 100 Hz after _to100, before epoch z-score": native,
               "AttnSleep, 100 Hz, independent epoch z-score": lambda z: _per_epoch_zscore(native(z)),
               "DeepSleepNet, 100 Hz, independent epoch z-score":
                   lambda z: _zscore(torch.from_numpy(native(z))).numpy()}
    for i in range(1, 6):
        fold = f"fold_{i:02d}"
        raw, _, _ = helpers.load_test_only(ns, R._resolve_split(ds, "subject_wise", fold))
        x = R._to256(raw)[:, None, :]
        del raw
        seed = R._stable_seed(R.BASE_SPLIT_SEED, ds, "subject_wise", fold)
        noises = seeded_test_noises(R, x, ARTIFACTS, seed, 256., [loader_npz.DECODE_CHANNEL[ds]["name"]])
        yield fold, x, noises, domains


def emotion_units(root):
    import torch
    sys.path.insert(0, str(runtime_root()))
    from benchmark_v1.control_common import read
    from benchmark_v1.deap_extension import runtime
    from run_snr10_benchmark import ARTIFACTS, deap_test_noises

    exp = paths().cache_root / "deap"
    registry = deap_context()
    cwd = Path.cwd()
    try:
        base, source, _ = runtime(registry, "0")  # creates a device descriptor only
    finally:
        os.chdir(cwd)
    def segments(z):
        return z.reshape(len(z), 28, 15, 512).transpose(0, 2, 1, 3)
    def decoder_input(z):
        # Use the deployment's actual logits_for_trials preprocessing. The probe
        # collects its input batches without computing any learned activations.
        batches = []

        class InputProbe(torch.nn.Module):
            def forward(self, batch):
                batches.append(batch.detach().cpu().numpy())
                return batch.new_zeros((len(batch), 2))

        base.logits_for_trials(InputProbe().eval(), segments(z), torch.device("cpu"))
        return np.concatenate(batches)

    domains = {"TSception and DeepConvNet, 128 Hz, 4 s segments before window z-score, no post-injection bandpass": segments,
               "TSception and DeepConvNet, 128 Hz, 28 × 512 window at network input after logits_for_trials preprocessing":
                   decoder_input}
    for sub in sorted(map(int, registry["subjects"])):
        subject = f"sub{sub:02d}"
        x = np.load(exp / "run_r1/cache" / subject / "clean.npy", allow_pickle=False).astype(np.float32)
        yield subject, x, deap_test_noises(base, registry, source, sub, x, ARTIFACTS), domains


def ssvep_units(root):
    import run_ssvep_artifact_eval as R
    from scipy.signal import sosfiltfilt
    from classifiers.task_specific.cnnformer_torch import filter_sub_bands
    from run_snr10_benchmark import (ARTIFACTS, list_ssvep_subjects, load_ssvep_subject_bundle,
                                    seeded_test_noises)

    for sub in list_ssvep_subjects(root, "ssvep_bench"):
        b = load_ssvep_subject_bundle(root, "ssvep_bench", sub, device="cpu", load_decoders=True)
        x, fs = b["X_test"], b["sfreq"]
        dec = b["decoders"]
        cnn = dec["frozen_clean/none/CNNFormer"][0]  # shared P1/P2 crops in predict_decoders
        former = dec["frozen_clean/none/SSVEPformer"][0]
        fb = dec["frozen_clean/none/FBCCA"][0]
        def cnn_input(z):
            bands = filter_sub_bands(z, cnn._sub_band_filters)
            crops = np.stack([cnn._fixed_window(band) for band in bands], axis=-1)
            return cnn._torch_inputs(crops).numpy()
        def spectrum(z):
            return former._model.complex_spectrum(former._torch_windows(former._to_windows(z))).numpy()
        def fb_input(z):
            crop = fb._slice_window(z)
            return np.stack([sosfiltfilt(s, crop, axis=-1) for s in fb._sub_bands])
        domains = {f"CNNFormer, {fs:g} Hz, 6–50, 14–50 and 22–50 Hz full-trial filters then fixed 1 s crop": cnn_input,
                   f"SSVEPformer, {fs:g} Hz, 8–64 Hz filter, fixed crop and complex FFT bins": spectrum,
                   f"FBCCA, {fs:g} Hz, fixed 1 s crop then five sub-bands ending at 96 Hz": fb_input}
        noises = seeded_test_noises(R, x, ARTIFACTS, int(b["fold_seed"]), fs, b["channels"], inband=True)
        yield sub, x, noises, domains


def power(x, transform):
    total, count = 0., 0
    for start in range(0, len(x), 32):
        z = np.asarray(transform(x[start:start + 32]))
        total += np.sum(np.square(z, dtype=np.float64))
        count += z.size
    if count == 0 or not np.isfinite(total) or total <= 0:
        raise ValueError("Undefined decoder-domain power")
    return total / count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-root", type=Path, default=LEGACY)
    p.add_argument("--mtb-root", type=Path, default=MTB)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=list(COUNTS), help="Names separated by spaces or commas")
    args = p.parse_args()
    datasets = [v for group in args.datasets for v in group.split(",")]
    if set(datasets) - COUNTS.keys() or len(set(datasets)) != len(datasets):
        p.error("expected unique datasets from " + ", ".join(COUNTS))
    root = args.legacy_root.resolve()
    sys.path[:0] = [str(root), str(args.mtb_root / "src"), str(args.mtb_root / "scripts/phase9_snr10_v21")]
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(4)
    sources = {"sleep": sleep_units, "emotion_deap": emotion_units, "ssvep_bench": ssvep_units}
    rows = []
    for dataset in datasets:
        units = sources[dataset](root) if dataset in sources else mi_units(root, dataset)
        values = defaultdict(list)
        for unit, clean, noises, domains in units:
            clean_power = {name: power(clean, fn) for name, fn in domains.items()}
            for art, noise in noises:
                for name, fn in domains.items():
                    db = 10 * np.log10(clean_power[name] / power(noise, fn))
                    values[art, name].append(db)
            print(f"{dataset} {unit} complete", flush=True)
        if not values or any(len(v) != COUNTS[dataset] for v in values.values()):
            raise ValueError(f"Incomplete audit for {dataset}")
        for (art, domain), vals in values.items():
            avg = float(np.mean(vals))
            rows.append(dict(dataset=dataset, artifact=art, nominal_db=0, effective_db_mean=avg,
                             effective_db_sd=np.std(vals, ddof=1), offset_db=avg,
                             decoder_domain_description=domain))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "audit_effective_snr.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    lines = ["# Decoder-domain SNR at nominal 0 dB", "",
             "Power is pooled over samples within each subject or fold. Subjects or folds have equal "
             "weight in the reported dB mean and sample SD. Offset equals the mean minus 0 dB. "
             "Independent z-scoring drives both component powers toward one. The pre-z-score "
             "rows quantify physical SNR at the same input rate and window.", "",
             "| Dataset | Artifact | Decoder domain | Mean ± SD (dB) |",
             "|---|---|---|---:|"]
    for r in rows:
        lines.append("| {dataset} | {artifact} | {decoder_domain_description} | "
                     "{effective_db_mean:.3f} ± {effective_db_sd:.3f} |".format(**r))
    (args.out_dir / "audit_effective_snr.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
