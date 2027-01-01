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

    candidates.extend([rt, rt / "denoisers" / "models"])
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
    if path is None and not cfg_path.is_file():
        cfg_path = Path(__file__).with_name("protocol_v1.yaml")
    with cfg_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass
class MTBConfig:
    """Runtime path resolution via explicit args or environment variables."""

    data_root: Optional[Path] = None
    cache_root: Optional[Path] = None
    weights_root: Optional[Path] = None
    legacy_root: Optional[Path] = None
    hf_decoders_repo: str = "hhhhuyslc/TED-Bench-decoders"
    hf_finetuned_repo: str = "hhhhuyslc/TED-Bench-baselines-finetuned"
    hf_baselines_repo: str = "hhhhuyslc/TED-Bench-baselines-pretrained"
    output_root: Optional[Path] = None
    protocol_path: Optional[Path] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides: Any) -> "MTBConfig":
        def _opt_path(env_key: str) -> Optional[Path]:
            val = os.environ.get(env_key, "").strip()
            return Path(val).expanduser().resolve() if val else None

        home = _opt_path("TED_BENCH_HOME") or Path.home() / ".ted-bench"

        def folder(kind: str) -> Path:
            for key in (f"TED_BENCH_{kind}_DIR", f"MTB_EEG_{kind}_DIR", f"MTB_EEG_{kind}_ROOT"):
                value = _opt_path(key)
                if value is not None:
                    return value
            return home / kind.lower()

        kwargs: Dict[str, Any] = {
            "output_root": folder("OUTPUT"),
            "data_root": folder("DATA"),
            "cache_root": folder("CACHE"),
            "weights_root": folder("WEIGHTS"),
            "legacy_root": _opt_path("MTB_EEG_LEGACY_ROOT"),
            "hf_decoders_repo": os.environ.get("MTB_EEG_HF_DECODERS", "hhhhuyslc/TED-Bench-decoders"),
            "hf_baselines_repo": os.environ.get("MTB_EEG_HF_BASELINES", "hhhhuyslc/TED-Bench-baselines-pretrained"),
        }
        for k, v in overrides.items():
            if v is not None:
                kwargs[k] = Path(v).expanduser().resolve() if (k.endswith("_root") or k.endswith("_path")) else v
        return cls(**kwargs)

    def resolve_noise_dir(self) -> Path:
        candidates = []
        for root in (self.cache_root, self.data_root, self.weights_root, self.legacy_root):
            if root is not None:
                candidates.extend([root / "noise_source", root / "denoisers" / "noise_source"])
        for c in candidates:
            if c.is_dir():
                return c
        raise FileNotFoundError(
            "Artifact noise_source directory not found. Run ted-bench prepare artifacts."
        )

    def resolve_subdir(self, *relative_candidates: str, required: bool = True) -> Path:
        """Resolve a data/checkpoint directory across legacy_root, data_root, weights_root, and cache_root."""
        bases = [b for b in (self.legacy_root, self.weights_root, self.cache_root, self.data_root) if b is not None]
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

def paths() -> MTBConfig:
    """Resolve paths at call time, including in script entry points."""
    return MTBConfig.from_env()


def load_v3():
    return load_protocol(Path(__file__).with_name("protocol_v3.yaml"))

def decoder_root(root: Path, bundle: str) -> Path:
    """Prefer a caller-supplied combined layout, then the separate decoder tree."""
    combined = root / bundle
    return combined if combined.is_dir() else paths().weights_root / bundle


def mi_cache(root: Path, manifest: dict) -> Path:
    """Relocate old manifest pointers by dataset without following absolute paths."""
    dataset = "mi_bci" if manifest["split"].startswith("A") else "openbmi_mi"
    folder = ("prepared_cache_clean_cross_session_sm20" if dataset == "openbmi_mi"
              else "prepared_cache_clean_cross_session_v1")
    for base in (root, paths().cache_root):
        local = base / folder / dataset
        if (local / manifest["split"] / "manifest.json").is_file():
            return local
    recorded = Path(manifest["split_meta"]["cache_root"])
    if recorded.is_absolute() or ".." in recorded.parts:
        raise FileNotFoundError(f"Prepare {dataset} in {paths().cache_root / folder}")
    return root / recorded
