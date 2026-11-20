"""Task adapter interface for pluggable downstream EEG evaluation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class SplitBundle:
    """Self-contained evaluation unit (one subject or CV fold) with frozen decoders."""

    task: str
    dataset: str
    paradigm: str
    split_id: str
    unit_id: str
    sfreq: float
    metric: str
    measurement_domain: str
    X_clean: np.ndarray  # [N, C, T]
    y_test: np.ndarray  # [N]
    channel_names: Optional[List[str]] = None
    X_calibration: Optional[np.ndarray] = None  # Train-only clean EEG for calibration-based denoisers (e.g. ASR)
    classes: Optional[List[int]] = None
    endpoint: str = "default"
    interface: str = "native"
    # Mapping (decoder_name, protocol_name) -> callable(X_3d) -> float task score
    evaluators: Dict[tuple, Callable[[np.ndarray], float]] = field(default_factory=dict)
    # Callable(artifact_type, snr_db) -> np.ndarray [N, C, T] noisy test EEG
    corrupt_fn: Optional[Callable[[str, float], np.ndarray]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class TaskAdapter(ABC):
    """Abstract adapter providing splits, frozen decoders, and deterministic corruption."""

    task_name: str

    @abstractmethod
    def list_splits(
        self,
        dataset: Optional[str] = None,
        paradigm: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """List available evaluation splits."""

    @abstractmethod
    def load_split(
        self,
        dataset: str,
        paradigm: str,
        split_id: str,
        protocols: Sequence[str] = ("frozen_clean", "noise_augmented"),
        device: str = "cuda:0",
    ) -> SplitBundle:
        """Load test data, train-only calibration pool, frozen decoders, and corruption generator."""
