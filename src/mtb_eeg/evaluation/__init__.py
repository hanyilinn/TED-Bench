"""Evaluation engine exports."""
from __future__ import annotations

from mtb_eeg.evaluation.runner import aggregate_task_rows, evaluate, evaluate_split

__all__ = ["evaluate", "evaluate_split", "aggregate_task_rows"]
