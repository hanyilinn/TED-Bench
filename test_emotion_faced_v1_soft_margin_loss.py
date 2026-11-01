#!/usr/bin/env python3
"""Check soft-margin loss scaling against the archived hard-label objective."""
import numpy as np
import torch
from torch.nn import functional as F

from run_emotion_faced_v1_soft_margin_dev import soft_weighted_ce


def main() -> None:
    logits = torch.tensor([[1.4, -0.2], [-0.3, 0.9], [0.1, -1.2],
                           [0.4, 0.5], [-0.8, 0.1]], dtype=torch.float64,
                          requires_grad=True)
    labels = torch.tensor([0, 1, 0, 1, 1], dtype=torch.long)
    weights = torch.tensor([1.25, 0.8333333333333334], dtype=torch.float64)
    one_hot = F.one_hot(labels, 2).to(torch.float64)
    hard = F.cross_entropy(logits, labels, weight=weights)
    soft_equivalent = soft_weighted_ce(logits, one_hot, weights)
    assert torch.allclose(hard, soft_equivalent, rtol=1e-14, atol=1e-14)
    hard_grad = torch.autograd.grad(hard, logits, retain_graph=True)[0]
    soft_grad = torch.autograd.grad(soft_equivalent, logits)[0]
    assert torch.allclose(hard_grad, soft_grad, rtol=1e-14, atol=1e-14)
    ratings = np.array([0.0, 3.0, 3.4, 3.5, 3.6, 4.0, 7.0])
    q1 = np.clip(0.5 + ratings - 3.5, 0.0, 1.0)
    assert np.allclose(q1, [0.0, 0.0, 0.4, 0.5, 0.6, 1.0, 1.0])
    print("PASS: hard-label loss/value/gradient equivalence and fixed soft-target mapping")


if __name__ == "__main__":
    main()
