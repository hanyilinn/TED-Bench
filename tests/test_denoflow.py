"""Unit tests for DenoFlow multi-channel rectified-flow denoiser and complex-spectral loss."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mtb_eeg import (
    DenoFlowDenoiser,
    RectifiedFlowDenoiser,
    frequency_balanced_complex_spectral_loss,
)
from mtb_eeg.denoiser.denoflow import SSVEP_COMPLEX_BANDS_HZ


class TestDenoFlow(unittest.TestCase):
    def test_identity_initialization_and_shapes(self) -> None:
        torch.manual_seed(0)
        for n_ch, length in ((9, 768), (22, 1000), (1, 512)):
            model = RectifiedFlowDenoiser(
                n_channels=n_ch,
                window_size=256,
                steps=4,
                pre_channels=8,
                base_channels=16,
                num_transformer_layers=1,
                nhead=4,
                dim_feedforward=64,
                dropout=0.0,
            )
            den = DenoFlowDenoiser(
                model,
                name=f"DenoFlow_c{n_ch}",
                device="cpu",
                window_size=256,
                hop_size=128,
                passband_hz=None,
            )
            x = np.random.default_rng(42).normal(size=(2, n_ch, length)).astype(np.float32)
            out = den(x, sfreq=256.0)
            self.assertEqual(out.shape, x.shape)
            # Zero-initialized final_conv => exact identity at step 0
            np.testing.assert_allclose(out, x, atol=1e-5)

    def test_rollout_and_complex_spectral_loss_gradients(self) -> None:
        torch.manual_seed(1)
        model = RectifiedFlowDenoiser(
            n_channels=9,
            window_size=256,
            steps=2,
            pre_channels=8,
            base_channels=16,
            num_transformer_layers=1,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
        )
        clean = torch.randn(3, 1, 9, 256)
        noisy = clean + 0.5 * torch.randn_like(clean)
        pred_v, tgt_v = model.velocity_target(clean, noisy)
        gen = model.rollout(noisy, steps=2)
        loss = (
            torch.nn.functional.mse_loss(pred_v, tgt_v)
            + torch.nn.functional.mse_loss(gen, clean)
            + frequency_balanced_complex_spectral_loss(gen, clean, sfreq=256.0, bands_hz=SSVEP_COMPLEX_BANDS_HZ)
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_complex_spectral_loss_penalizes_phase_shift(self) -> None:
        sfreq = 256.0
        t = torch.arange(256, dtype=torch.float32) / sfreq
        # Same magnitude at 12 Hz + 24 Hz, but pi/2 phase shift -> complex loss must be large
        ref = (torch.sin(2 * np.pi * 12.0 * t) + 0.3 * torch.sin(2 * np.pi * 24.0 * t)).view(1, 1, 256)
        shifted = (torch.cos(2 * np.pi * 12.0 * t) + 0.3 * torch.cos(2 * np.pi * 24.0 * t)).view(1, 1, 256)
        loss_same = frequency_balanced_complex_spectral_loss(ref, ref, sfreq=sfreq)
        loss_shift = frequency_balanced_complex_spectral_loss(shifted, ref, sfreq=sfreq)
        self.assertLess(loss_same.item(), 1e-6)
        self.assertGreater(loss_shift.item(), 0.5)

    def test_checkpoint_roundtrip_and_passband(self) -> None:
        model = RectifiedFlowDenoiser(
            n_channels=9,
            window_size=256,
            steps=4,
            pre_channels=8,
            base_channels=16,
            num_transformer_layers=1,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
        )
        den = DenoFlowDenoiser(
            model,
            name="DenoFlow_Test",
            device="cpu",
            passband_hz=(6.0, 90.0),
        )
        x = np.random.default_rng(7).normal(size=(2, 9, 1024)).astype(np.float32)
        y1 = den(x, sfreq=256.0)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "denoflow.pt"
            den.save_checkpoint(ckpt, extra_meta={"tag": "unit_test"})
            den2 = DenoFlowDenoiser.from_checkpoint(ckpt, device="cpu")
            y2 = den2(x, sfreq=256.0)
            np.testing.assert_allclose(y1, y2, atol=1e-6)
            self.assertEqual(den2.count_parameters(), den.count_parameters())
            self.assertEqual(den2.spatial, "multi_channel")
            self.assertEqual(den2.mode, "blind")


if __name__ == "__main__":
    unittest.main()
