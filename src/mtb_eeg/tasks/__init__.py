"""Downstream EEG task adapters (all 4 MTB-EEG tasks + portable synthetic suite)."""
from __future__ import annotations

from mtb_eeg.tasks.base import SplitBundle, TaskAdapter
from mtb_eeg.tasks.emotion import EmotionDEAPTaskAdapter
from mtb_eeg.tasks.mi import MITaskAdapter
from mtb_eeg.tasks.sleep import SleepTaskAdapter
from mtb_eeg.tasks.ssvep import SSVEPTaskAdapter
from mtb_eeg.tasks.synthetic import SyntheticTaskAdapter

__all__ = [
    "SplitBundle",
    "TaskAdapter",
    "SyntheticTaskAdapter",
    "MITaskAdapter",
    "SleepTaskAdapter",
    "EmotionDEAPTaskAdapter",
    "SSVEPTaskAdapter",
]
