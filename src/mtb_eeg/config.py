"""Environment-driven path and protocol configuration (zero hardcoded machine paths)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def package_root() -> Path:
    """Return repository root when editable-installed, else package parent."""
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], here.parents[1], here.parent):
        if (candidate / "configs" / "protocol_v1.yaml").is_file():
            return candidate
    return here.parents[1]


def runtime_root() -> Path:
    """Return bundled standalone runtime directory (`src/mtb_eeg/_runtime`)."""
    return Path(__file__).resolve().parent / "_runtime"


def ensure_runtime_on_path(config: Optional["MTBConfig"] = None) -> Path:
    """Make legacy root (when configured) or bundled `_runtime` cleanly importable."""
    rt = runtime_root()
    candidates = []
    if config is not None and config.legacy_root is not None:
        candidates.append(config.legacy_root)
        candidates.append(config.legacy_root / "experiments" / "benchmark_snr_m7_p2_20261105" / "signal_review_code_r1")
    else:
        if config is not None and config.weights_root is not None:
            candidates.append(config.weights_root)
            candidates.append(config.weights_root / "models")
        if rt.is_dir():
            candidates.append(rt)
            candidates.append(rt / "denoisers" / "models")
    for p in reversed(candidates):
        if p.is_dir():
            sp = str(p)
            if sp in sys.path:
                sys.path.remove(sp)
            sys.path.insert(0, sp)
    return config.legacy_root if (config is not None and config.legacy_root is not None) else rt


def load_protocol(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the YAML benchmark protocol specification."""
    cfg_path = Path(path) if path is not None else package_root() / "configs" / "protocol_v1.yaml"
    with cfg_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass
class MTBConfig:
    """Runtime path resolution via explicit args or environment variables."""

    data_root: Optional[Path] = None
    cache_root: Optional[Path] = None
    weights_root: Optional[Path] = None
    legacy_root: Optional[Path] = None
    hf_decoders_repo: str = "hanyilinn/mtb-eeg-decoders-v1"
    hf_baselines_repo: str = "hanyilinn/mtb-eeg-baselines-v1"
    protocol_path: Optional[Path] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides: Any) -> "MTBConfig":
        def _opt_path(env_key: str) -> Optional[Path]:
            val = os.environ.get(env_key, "").strip()
            return Path(val).expanduser().resolve() if val else None

        kwargs: Dict[str, Any] = {
            "data_root": _opt_path("MTB_EEG_DATA_ROOT"),
            "cache_root": _opt_path("MTB_EEG_CACHE_ROOT"),
            "weights_root": _opt_path("MTB_EEG_WEIGHTS_ROOT"),
            "legacy_root": _opt_path("MTB_EEG_LEGACY_ROOT"),
            "hf_decoders_repo": os.environ.get("MTB_EEG_HF_DECODERS", "hanyilinn/mtb-eeg-decoders-v1"),
            "hf_baselines_repo": os.environ.get("MTB_EEG_HF_BASELINES", "hanyilinn/mtb-eeg-baselines-v1"),
        }
        for k, v in overrides.items():
            if v is not None:
                kwargs[k] = Path(v).expanduser().resolve() if (k.endswith("_root") or k.endswith("_path")) else v
        return cls(**kwargs)

    def resolve_noise_dir(self) -> Path:
        candidates = []
        for root in (self.data_root, self.weights_root, self.legacy_root):
            if root is not None:
                candidates.extend([root / "noise_source", root / "denoisers" / "noise_source"])
        for c in candidates:
            if c.is_dir():
                return c
        raise FileNotFoundError(
            "Artifact noise_source directory not found. Set MTB_EEG_DATA_ROOT, MTB_EEG_WEIGHTS_ROOT, or MTB_EEG_LEGACY_ROOT."
        )

    def resolve_subdir(self, *relative_candidates: str, required: bool = True) -> Path:
        """Resolve a data/checkpoint directory across legacy_root, data_root, weights_root, and cache_root."""
        bases = [b for b in (self.legacy_root, self.data_root, self.weights_root, self.cache_root) if b is not None]
        for base in bases:
            for rel in relative_candidates:
                cand = base / rel
                if cand.is_dir():
                    return cand
        if required:
            raise FileNotFoundError(
                f"Could not find any of {relative_candidates} under {[str(b) for b in bases]}. "
                "Set MTB_EEG_DATA_ROOT / MTB_EEG_WEIGHTS_ROOT or MTB_EEG_LEGACY_ROOT."
            )
        return (bases[0] / relative_candidates[0]) if bases else Path(relative_candidates[0])
