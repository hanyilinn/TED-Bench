"""Shared SSVEP Phase-3 utilities: harmonic retention, in-band/composite injection, decoder loading."""
from __future__ import annotations

from mtb_eeg.config import decoder_root, mi_cache, paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass


def load_ssvep_subject_bundle(
    legacy_root: Path,
    dataset: str,
    subject: str,
    device: str = "cpu",
    load_decoders: bool = True,
) -> Dict[str, object]:
    """Load cached split, metadata, and frozen MTB-EEG v1.0 decoders for one SSVEP subject."""
    root = legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import run_ssvep_artifact_eval as R
    from classifiers.task_specific.ssvep_fbcca import FBCCAClassifier

    win_dir = decoder_root(root, "results_ssvep_artifact_eval_win1p0") / dataset / "cross_block" / subject
    loso_dir = decoder_root(root, "results_ssvep_artifact_eval_win1p0_loso") / dataset / "cross_block" / subject
    prot_dir = decoder_root(root, "results_ssvep_artifact_eval_win1p0_protocols") / dataset / "cross_block" / subject

    src_win = json.loads((win_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = src_win["split_meta"]
    ns = SimpleNamespace(
        task=dataset,
        subject=subject,
        cache_dir=root / "prepared_cache_ssvep_v1",
        verify_cache_hashes=False,
    )
    data, _ = R._load_split(ns)

    bundle: Dict[str, object] = {
        "X_fit": np.asarray(data["X_fit"], dtype=np.float32),
        "y_fit": np.asarray(data["y_fit"], dtype=np.int64),
        "X_val": np.asarray(data["X_val"], dtype=np.float32),
        "y_val": np.asarray(data["y_val"], dtype=np.int64),
        "X_test": np.asarray(data["X_test"], dtype=np.float32),
        "y_test": np.asarray(data["y_test"], dtype=np.int64),
        "meta": meta,
        "channels": list(meta["channels"]),
        "freqs": np.asarray(meta["freqs"], dtype=np.float64),
        "sfreq": float(meta["sfreq"]),
        "fold_seed": int(meta["fold_seed"]),
        "stim_onset_s": float(meta["stim_onset_s"]),
        "stim_len_s": float(meta["stim_len_s"]),
    }

    if not load_decoders:
        return bundle

    def _load_ckpt(manifest_dir: Path, tr_key: str, tr_entry: dict):
        ckpt_meta = tr_entry.get("checkpoint")
        if not isinstance(ckpt_meta, dict) or "path" not in ckpt_meta:
            return None
        fname = str(ckpt_meta["path"])
        for cand in (
            manifest_dir / "classifier_checkpoints" / tr_key / fname,
            manifest_dir / "classifier_checkpoints" / fname,
            manifest_dir / fname,
        ):
            if cand.is_file():
                with cand.open("rb") as h:
                    return pickle.load(h)
        return None

    decoders = {}
    fbcca = FBCCAClassifier(freqs=meta["freqs"], window_s=1.0, sfreq=float(meta["sfreq"]), device="cpu")
    fbcca.fit(bundle["X_test"][:1], bundle["y_test"][:1])
    decoders["frozen_clean/none/FBCCA"] = (fbcca, "cpu")

    for key, tr in src_win.get("training", {}).items():
        if "CNNFormer" in key:
            clf = _load_ckpt(win_dir, key, tr)
            if clf is not None:
                decoders["frozen_clean/none/CNNFormer"] = (clf, device)

    if (loso_dir / "manifest.json").is_file():
        src_loso = json.loads((loso_dir / "manifest.json").read_text(encoding="utf-8"))
        for key, tr in src_loso.get("training", {}).items():
            clf = _load_ckpt(loso_dir, key, tr)
            if clf is not None:
                decoders["frozen_clean/none/SSVEPformer"] = (clf, device)

    if (prot_dir / "manifest.json").is_file():
        src_prot = json.loads((prot_dir / "manifest.json").read_text(encoding="utf-8"))
        for key, tr in src_prot.get("training", {}).items():
            if tr.get("protocol") == "noise_augmented" or key.startswith("noise_augmented/"):
                clf = _load_ckpt(prot_dir, key, tr)
                if clf is not None:
                    decoders["noise_augmented/none/CNNFormer"] = (clf, device)

    # Move torch decoders to target device ONCE (avoid per-call GPU<->CPU thrashing)
    for k, (clf, dev) in list(decoders.items()):
        mdl = getattr(clf, "_model", None)
        if mdl is not None:
            mdl.to(dev)
            mdl.eval()
            clf.device = dev

    bundle["decoders"] = decoders
    return bundle


def _fast_fbcca_predict(fbcca_clf, x_f32: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Bit-identical symmetric Cholesky/eigvalsh FBCCA (CPU/GPU float64)."""
    import torch

    fbcca_clf._ensure_engine()
    windowed = fbcca_clf._slice_window(x_f32)  # [B, 9, L] float64
    b_sz, n_ch, n_time = windowed.shape
    flat = windowed.reshape(b_sz * n_ch, n_time)
    t_dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    # Cache GPU/float64 templates and Cholesky factor of Syy^{-1} once per FBCCA instance
    cache_key = (str(t_dev), n_time)
    if getattr(fbcca_clf, "_gpu_cache_key", None) != cache_key:
        tpl_t = torch.from_numpy(fbcca_clf._templates).to(device=t_dev, dtype=torch.float64)
        syy_inv_t = torch.from_numpy(fbcca_clf._syy_inv).to(device=t_dev, dtype=torch.float64)
        syy_inv_t = 0.5 * (syy_inv_t + syy_inv_t.transpose(-1, -2))
        ry_t = torch.linalg.cholesky(syy_inv_t)  # [F, 2H, 2H], Syy^{-1} = Ry @ Ry^T
        fbcca_clf._gpu_tpl = tpl_t
        fbcca_clf._gpu_ry = ry_t
        fbcca_clf._gpu_ry_t = ry_t.transpose(-1, -2).contiguous()
        fbcca_clf._gpu_eye = (1e-4 * torch.eye(n_ch, device=t_dev, dtype=torch.float64)).unsqueeze(0)
        fbcca_clf._gpu_cache_key = cache_key

    tpl_t = fbcca_clf._gpu_tpl
    ry_t = fbcca_clf._gpu_ry
    ry_tr = fbcca_clf._gpu_ry_t
    eye_t = fbcca_clf._gpu_eye
    n_freq = tpl_t.shape[0]
    total = torch.zeros((b_sz, n_freq), device=t_dev, dtype=torch.float64)

    with torch.no_grad():
        for sos, w in zip(fbcca_clf._sub_bands, fbcca_clf._weights):
            band_np = signal.sosfiltfilt(sos, flat, axis=-1).reshape(b_sz, n_ch, n_time)
            band = torch.from_numpy(np.ascontiguousarray(band_np)).to(device=t_dev, dtype=torch.float64)
            sxx = (band @ band.transpose(-1, -2)) / float(n_time) + eye_t  # [B, 9, 9]
            l_chol = torch.linalg.cholesky(sxx)  # [B, 9, 9]
            sxy = torch.einsum("bcl,fdl->bfcd", band, tpl_t) / float(n_time)  # [B, F, 9, 2H]
            z = torch.linalg.solve_triangular(
                l_chol.unsqueeze(1).expand(-1, n_freq, -1, -1), sxy, upper=False
            )  # [B, F, 9, 2H]
            ztz = z.transpose(-1, -2) @ z  # [B, F, 2H, 2H]
            sym = ry_tr.unsqueeze(0) @ ztz @ ry_t.unsqueeze(0)  # [B, F, 2H, 2H] symmetric PSD
            sym = 0.5 * (sym + sym.transpose(-1, -2))
            r2 = torch.linalg.eigvalsh(sym)[..., -1].clamp_min(0.0)  # [B, F]
            total.add_(r2, alpha=float(w))
    return total.argmax(dim=-1).cpu().numpy().astype(np.int64)


def predict_decoders(
    decoders: Dict[str, Tuple[object, str]],
    x_arr: np.ndarray,
    y_true: np.ndarray,
    legacy_root: Path,
) -> Dict[str, Dict[str, float]]:
    """Fast GPU-resident single-pass decoder evaluation (exact parity with R._predict_metrics)."""
    import torch

    del legacy_root
    out: Dict[str, Dict[str, float]] = {}
    x_f32 = np.asarray(x_arr, dtype=np.float32)
    y_int = np.asarray(y_true, dtype=np.int64)

    # Pick GPU device if any decoder uses CUDA (to accelerate FBCCA eigvalsh too)
    cuda_dev = next((d for _, d in decoders.values() if str(d).startswith("cuda")), "cpu")

    # Cache shared 3-band filtered crops across frozen_clean & noise_augmented CNNFormers
    cnn_crops_cache = None

    for k, (clf, dev) in sorted(decoders.items()):
        if k.endswith("/FBCCA"):
            pred = _fast_fbcca_predict(clf, x_f32, device=cuda_dev)
        elif k.endswith("/CNNFormer"):
            mdl = getattr(clf, "_model", None)
            if mdl is not None and getattr(clf, "device", None) != dev:
                mdl.to(dev)
                mdl.eval()
                clf.device = dev
            if cnn_crops_cache is None:
                from classifiers.task_specific.cnnformer_torch import N_BANDS, filter_sub_bands
                banded = filter_sub_bands(x_f32, clf._sub_band_filters)
                cnn_crops_cache = np.stack([clf._fixed_window(banded[b]) for b in range(N_BANDS)], axis=-1)
            with torch.no_grad():
                xb = clf._torch_inputs(cnn_crops_cache)
                logits = clf._model(xb).cpu().numpy()
            pred = np.argmax(logits, axis=1).astype(np.int64)
        else:
            mdl = getattr(clf, "_model", None)
            if mdl is not None and getattr(clf, "device", None) != dev:
                mdl.to(dev)
                mdl.eval()
                clf.device = dev
            pred = np.asarray(clf.predict(x_f32), dtype=np.int64)
        out[k] = {
            "balanced_accuracy": float(balanced_accuracy_score(y_int, pred)),
            "accuracy": float(accuracy_score(y_int, pred)),
            "macro_f1": float(f1_score(y_int, pred, average="macro", zero_division=0)),
        }
    return out


def compute_harmonic_retention(
    x_out: np.ndarray,
    x_clean: np.ndarray,
    y_true: np.ndarray,
    freqs: Sequence[float],
    sfreq: float = 256.0,
    start_s: float = 0.64,
    window_s: float = 1.0,
    n_harmonics: int = 4,
    nfft: int = 1280,
) -> Dict[str, float]:
    """Measure per-harmonic amplitude retention and complex phase coherence on the 1.0 s decode window.

    Uses zero-padded 0.2 Hz resolution FFT (matching SSVEPformer) on ``[start_s, start_s + window_s]``.
    For each harmonic ``h = 1..n_harmonics``:
      - ``h{h}_amp_ratio``: median over trials of ``|Z(h*f0)| / |X_clean(h*f0)|`` (1.0 = exact preservation)
      - ``h{h}_complex_cos``: mean over trials of ``Re(<Z, X_clean>) / (|Z| |X_clean|)`` across 9 channels
        (1.0 = exact phase & spatial alignment; <0 = phase inversion)
      - ``inband_8_80_snr_db`` & ``inband_8_80_cc``: signal fidelity inside SSVEP passband [8, 80 Hz]
    """
    start = int(start_s * sfreq)
    length = int(round(window_s * sfreq))
    c_win = np.asarray(x_clean[:, :, start : start + length], dtype=np.float64)
    o_win = np.asarray(x_out[:, :, start : start + length], dtype=np.float64)

    # Zero-padded complex FFT (0.2 Hz resolution at 256 Hz when nfft=1280)
    c_fft = np.fft.rfft(c_win, n=nfft, axis=-1)
    o_fft = np.fft.rfft(o_win, n=nfft, axis=-1)
    f_grid = np.fft.rfftfreq(nfft, d=1.0 / sfreq)
    freq_arr = np.asarray(freqs, dtype=np.float64)

    metrics: Dict[str, float] = {}
    for h in range(1, n_harmonics + 1):
        amp_ratios = []
        phase_cos = []
        for idx in range(len(y_true)):
            target_f = float(freq_arr[int(y_true[idx])]) * h
            if target_f >= sfreq * 0.48:
                continue
            b = int(np.argmin(np.abs(f_grid - target_f)))
            vc = c_fft[idx, :, b]  # (C,) complex
            vo = o_fft[idx, :, b]  # (C,) complex
            nc = float(np.linalg.norm(vc))
            no = float(np.linalg.norm(vo))
            if nc < 1e-10:
                continue
            amp_ratios.append(no / nc)
            if no > 1e-10:
                cos_val = float(np.real(np.vdot(vc, vo)) / (nc * no))
                phase_cos.append(cos_val)
        metrics[f"h{h}_amp_ratio"] = float(np.median(amp_ratios)) if amp_ratios else float("nan")
        metrics[f"h{h}_complex_cos"] = float(np.mean(phase_cos)) if phase_cos else float("nan")

    # In-band [8, 80 Hz] SNR & CC over full trial
    c_ib = apply_zero_phase_bandpass(x_clean, sfreq=sfreq, low_hz=8.0, high_hz=80.0, order=4)
    o_ib = apply_zero_phase_bandpass(x_out, sfreq=sfreq, low_hz=8.0, high_hz=80.0, order=4)
    sig_pow = float(np.mean(np.square(c_ib)))
    err_pow = float(np.mean(np.square(o_ib - c_ib)))
    metrics["inband_8_80_snr_db"] = float(10.0 * np.log10((sig_pow + 1e-12) / (err_pow + 1e-12)))
    c_flat = c_ib.reshape(-1)
    o_flat = o_ib.reshape(-1)
    c_c = c_flat - c_flat.mean()
    o_c = o_flat - o_flat.mean()
    denom = float(np.linalg.norm(c_c) * np.linalg.norm(o_c))
    metrics["inband_8_80_cc"] = float(np.dot(c_c, o_c) / denom) if denom > 1e-12 else 0.0
    return metrics


def make_inband_scaled_noise(
    x_clean: np.ndarray,
    raw_noise: np.ndarray,
    snr_db: float,
    sfreq: float = 256.0,
    band_hz: Tuple[float, float] = (8.0, 80.0),
) -> np.ndarray:
    """Scale ``raw_noise`` so that its RMS inside ``band_hz`` matches ``x_clean`` at ``snr_db``."""
    c_ib = apply_zero_phase_bandpass(x_clean, sfreq=sfreq, low_hz=band_hz[0], high_hz=band_hz[1], order=4)
    n_ib = apply_zero_phase_bandpass(raw_noise, sfreq=sfreq, low_hz=band_hz[0], high_hz=band_hz[1], order=4)
    rms_c = float(np.sqrt(np.mean(np.square(c_ib))))
    rms_n = float(np.sqrt(np.mean(np.square(n_ib))))
    if rms_n < 1e-12:
        return np.zeros_like(raw_noise, dtype=np.float32)
    scale = (rms_c / rms_n) * (10.0 ** (-0.05 * float(snr_db)))
    return (raw_noise * scale).astype(np.float32)


def make_composite_noise(
    noise_eog_0db: np.ndarray,
    noise_emg_0db: np.ndarray,
    snr_db: float,
    x_clean: np.ndarray,
) -> np.ndarray:
    """Equal-energy composite EOG+EMG noise scaled to broadband ``snr_db`` matching stress_worker."""
    raw = 0.70710678 * noise_eog_0db + 0.70710678 * noise_emg_0db
    rms_c = float(np.sqrt(np.mean(np.square(x_clean))))
    rms_n = float(np.sqrt(np.mean(np.square(raw))))
    scale = (rms_c / max(rms_n, 1e-12)) * (10.0 ** (-0.05 * float(snr_db)))
    return (raw * scale).astype(np.float32)


def list_ssvep_subjects(legacy_root: Path, dataset: str) -> List[str]:
    win_root = decoder_root(legacy_root.resolve(), "results_ssvep_artifact_eval_win1p0") / dataset / "cross_block"
    return sorted(p.name for p in win_root.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
