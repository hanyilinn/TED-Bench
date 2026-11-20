"""Environment-driven path and protocol configuration (zero hardcoded machine paths)."""
from __future__ import annotations

import os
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
        if self.data_root is not None:
            candidates.append(self.data_root / "noise_source")
        if self.weights_root is not None:
            candidates.append(self.weights_root / "noise_source")
        if self.legacy_root is not None:
            candidates.append(self.legacy_root / "denoisers" / "noise_source")
        for c in candidates:
            if c.is_dir():
                return c
        raise FileNotFoundError(
            "Artifact noise_source directory not found. Set MTB_EEG_DATA_ROOT or MTB_EEG_LEGACY_ROOT."
        )
