#!/usr/bin/env python3
"""Synthetic leakage and loss-parity checks, before any FACED model outcomes."""
import numpy as np
import torch
from torch import nn

from run_emotion_faced_v1_trial_mixup_pilot import mixed_batch, weighted_soft_ce


def main() -> None:
    logits = torch.tensor([[1.5, -0.5], [-1.0, 1.0], [0.1, 0.4]], dtype=torch.float32)
    labels = torch.tensor([0, 1, 1])
    weights = torch.tensor([1.2, 0.8])
    actual = weighted_soft_ce(logits, torch.nn.functional.one_hot(labels, 2).float(), weights)
    reference = nn.CrossEntropyLoss(weight=weights)(logits, labels)
    assert torch.allclose(actual, reference, atol=1e-7), (actual, reference)
    y = np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int64)
    x = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1, 1, 1)
    ids = torch.tensor([0, 1, 3], dtype=torch.int64)
    mixed, targets, partners, coefficients = mixed_batch(
        ids, x, y, np.random.default_rng(17), torch.device("cpu"))
    assert set(partners.tolist()).issubset(set(range(6)))
    assert all(y[a] != y[b] for a, b in zip(ids.tolist(), partners.tolist()))
    assert torch.allclose(targets.sum(1), torch.ones(3), atol=1e-6)
    expected = coefficients * ids.numpy() + (1 - coefficients) * partners
    assert np.allclose(mixed.flatten().numpy(), expected, atol=1e-6)
    assert set(coefficients > 0) == {True} and set(coefficients < 1) == {True}
    print("PASS: one-hot CE parity, opposite-class train-only partners, mixture arithmetic")


if __name__ == "__main__":
    main()
