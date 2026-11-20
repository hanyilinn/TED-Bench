"""Wrapper for built-in neural EEG denoising architectures (local or HuggingFace Hub)."""
from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.signal import resample_poly

from mtb_eeg.config import MTBConfig
from mtb_eeg.denoiser.base import BaseDenoiser, overlap_add_1d

NEURAL_ARCHITECTURES = (
    "EEGDnet",
    "EEGIFNet",
    "SimpleCNN",
    "ResCNN",
    "CT_DCENet",
    "EEGDiR",
    "GCTNet",
    "DuoCL",
    "ComplexCNN",
    "NovelCNN",
    "FCNN",
)


def _resample_last_axis(
    x: np.ndarray, src_sfreq: float, dst_sfreq: float, target_len: Optional[int] = None
) -> np.ndarray:
    if abs(float(src_sfreq) - float(dst_sfreq)) < 1e-6:
        return np.asarray(x, dtype=np.float32)
    src_i = int(round(src_sfreq * 100))
    dst_i = int(round(dst_sfreq * 100))
    g = math.gcd(src_i, dst_i)
    up, down = dst_i // g, src_i // g
    out = resample_poly(np.asarray(x, dtype=np.float64), up, down, axis=-1).astype(np.float32)
    if target_len is not None:
        if out.shape[-1] > target_len:
            out = out[..., :target_len]
        elif out.shape[-1] < target_len:
            out = np.pad(out, ((0, 0), (0, 0), (0, target_len - out.shape[-1])), mode="edge")
    return out


class NeuralDenoiser(BaseDenoiser):
    """Adapter around the 11 reference 1D neural EEG denoisers in MTB-EEG."""

    mode = "oracle_artifact"
    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        model_name: str,
        config: Optional[MTBConfig] = None,
        weights_dir: Optional[Path] = None,
        device: str = "cuda",
        denoiser_sfreq: Optional[float] = 256.0,
        window_size: int = 512,
        hop_size: int = 256,
        batch_windows: int = 1024,
        checkpoint_suffix: str = "_best.pkl",
        name: Optional[str] = None,
    ) -> None:
        if model_name not in NEURAL_ARCHITECTURES:
            raise ValueError(f"Unknown model_name '{model_name}'. Choose from {NEURAL_ARCHITECTURES}")
        self.model_name = model_name
        self.name = name or model_name
        self.config = config or MTBConfig.from_env()
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.device = device
        self.denoiser_sfreq = float(denoiser_sfreq) if denoiser_sfreq is not None else None
        self.window_size = int(window_size)
        self.hop_size = int(hop_size)
        self.batch_windows = int(batch_windows)
        self.checkpoint_suffix = checkpoint_suffix
        self._cache: Dict[str, object] = {}

    def _ensure_models_on_path(self) -> None:
        if self.config.legacy_root is not None:
            models_dir = self.config.legacy_root / "denoisers" / "models"
            if models_dir.is_dir() and str(models_dir) not in sys.path:
                sys.path.insert(0, str(models_dir))
            if str(self.config.legacy_root) not in sys.path:
                sys.path.insert(0, str(self.config.legacy_root))

    def _resolve_checkpoint(self, filename: str) -> Path:
        candidates = []
        if self.weights_dir is not None:
            candidates.append(self.weights_dir / filename)
        if self.config.weights_root is not None:
            candidates.append(self.config.weights_root / "denoisers" / filename)
        if self.config.legacy_root is not None:
            candidates.append(self.config.legacy_root / "denoisers" / "checkpoints" / filename)
        for c in candidates:
            if c.is_file():
                return c
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=self.config.hf_baselines_repo,
                filename=f"denoisers/{filename}",
            )
            return Path(downloaded)
        except Exception as exc:
            raise FileNotFoundError(
                f"Checkpoint '{filename}' not found locally ({candidates}) and HF download failed: {exc}"
            ) from exc

    def _load_model(self, artifact_type: str):
        if artifact_type in self._cache:
            return self._cache[artifact_type]

        import torch

        self._ensure_models_on_path()
        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")

        if self.model_name == "EEGIFNet":
            from denoisers.models.EEGIFNet import MA_INet, MA_MNet

            inet = MA_INet().to(dev)
            mnet = MA_MNet().to(dev)
            p_i = self._resolve_checkpoint(f"{artifact_type}_INet{self.checkpoint_suffix}")
            p_m = self._resolve_checkpoint(f"{artifact_type}_MNet{self.checkpoint_suffix}")
            inet.load_state_dict(torch.load(p_i, map_location=dev))
            mnet.load_state_dict(torch.load(p_m, map_location=dev))
            inet.eval()
            mnet.eval()
            bundle = ("EEGIFNet", inet, mnet, dev)
            self._cache[artifact_type] = bundle
            return bundle

        from denoisers.inference import _MODEL_META

        meta = _MODEL_META[self.model_name]
        mod = importlib.import_module(meta["module"])
        cls = getattr(mod, meta["class"])
        model = cls(**meta["kwargs"]).to(dev)
        ckpt = self._resolve_checkpoint(f"{artifact_type}_{self.model_name}{self.checkpoint_suffix}")
        state = torch.load(ckpt, map_location=dev)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.eval()
        bundle = (self.model_name, model, None, dev)
        self._cache[artifact_type] = bundle
        return bundle

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del channel_names, task
        if not artifact_type:
            raise ValueError(f"Oracle denoiser '{self.name}' requires artifact_type (EOG/EMG/ECG/motion)")

        arr = np.asarray(x, dtype=np.float32)
        orig_len = arr.shape[-1]
        work_sfreq = self.denoiser_sfreq or float(sfreq)
        work = _resample_last_axis(arr, sfreq, work_sfreq)

        # When legacy root is configured with default checkpoints, use exact legacy forward path for bit-level parity.
        if self.weights_dir is None and self.config.legacy_root is not None:
            self._ensure_models_on_path()
            from utils.denoising_windows import denoise_overlap_add

            n_ch = max(1, int(work.shape[1]))
            tbs = (
                max(2, 128 // n_ch)
                if self.model_name in ("GCTNet", "CT_DCENet", "DuoCL", "EEGDiR", "ComplexCNN", "NovelCNN")
                else max(8, 512 // n_ch)
            )
            out_work = denoise_overlap_add(
                work,
                model_name=self.model_name,
                noise_type=artifact_type,
                task_name="generic",
                use_finetuned=False,
                device=self.device,
                window_size=self.window_size,
                hop_size=self.hop_size,
                trial_batch_size=tbs,
            )
            return _resample_last_axis(out_work, work_sfreq, sfreq, target_len=orig_len)

        import torch

        kind, m1, m2, dev = self._load_model(artifact_type)

        def _win_fn(flat_2d: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                inp = torch.from_numpy(np.ascontiguousarray(flat_2d, dtype=np.float32)).to(dev)
                if kind == "EEGIFNet":
                    # Exact EEGIFNet two-branch fusion matching denoisers/inference.py
                    self._ensure_models_on_path()
                    from denoisers.inference import _infer_eegifnet

                    out = _infer_eegifnet(m1, m2, inp)
                else:
                    try:
                        out = m1(inp.unsqueeze(1))
                    except Exception:
                        out = m1(inp)
                    if isinstance(out, (tuple, list)):
                        out = out[0]
                    if out.ndim == 3 and out.shape[1] == 1:
                        out = out.squeeze(1)
                return out.detach().cpu().numpy().astype(np.float32)

        out_work = overlap_add_1d(
            work, _win_fn, window_size=self.window_size, hop_size=self.hop_size, batch_windows=self.batch_windows
        )
        return _resample_last_axis(out_work, work_sfreq, sfreq, target_len=orig_len)

    def count_parameters(self, artifact_type: str = "EOG") -> Optional[int]:
        try:
            _, m1, m2, _ = self._load_model(artifact_type)
            total = sum(p.numel() for p in m1.parameters())
            if m2 is not None:
                total += sum(p.numel() for p in m2.parameters())
            return int(total)
        except Exception:
            return None

    def clear_cache(self) -> None:
        self._cache.clear()
