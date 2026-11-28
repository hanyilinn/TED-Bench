"""Unit tests for STANDNet and EEGDfus denoiser implementations."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mtb_eeg.denoiser.eegdfus import EEGDfusDDPM, EEGDfusDenoiser
from mtb_eeg.denoiser.standnet import PureLIFNode, SNNConvBlock, STANDNet, STANDNetDenoiser


class TestSTANDNetAndEEGDfus(unittest.TestCase):
    def test_standnet_closed_form_eval_lif_exact_parity(self) -> None:
        torch.manual_seed(0)
        blk = SNNConvBlock(4, 8, kernel_size=5, dropout=0.0).eval()
        x = torch.randn(3, 4, 64) * 3.0
        with torch.no_grad():
            y_fast = blk(x, T=8)
            conv_out = blk.bn(blk.conv(x))
            lif = PureLIFNode(tau=2.0, v_threshold=1.0, v_reset=0.0)
            s = torch.zeros_like(conv_out)
            for _ in range(8):
                s = s + lif(conv_out)
            y_loop = s / 8.0
        torch.testing.assert_close(y_fast, y_loop, atol=0.0, rtol=0.0)

    def test_standnet_forward_backward_and_checkpoint(self) -> None:
        model = STANDNet(hidden_channels=(8, 16, 8), kernel_size=5, T=4)
        x = torch.randn(2, 1, 64, requires_grad=True)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 1, 64))
        loss = y.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        den = STANDNetDenoiser(
            model, name="STAND_Test", device="cpu", denoiser_sfreq=256.0,
            window_size=64, hop_size=32, batch_windows=4, use_amp=False,
        )
        arr = np.random.randn(2, 3, 100).astype(np.float32)
        out = den(arr, sfreq=256.0)
        self.assertEqual(out.shape, arr.shape)
        self.assertTrue(np.isfinite(out).all())

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stand.pt"
            den.save_checkpoint(p)
            den2 = STANDNetDenoiser.from_checkpoint(p, device="cpu", name="STAND_Test2")
            out2 = den2(arr, sfreq=256.0)
            np.testing.assert_allclose(out, out2, atol=1e-5)

    def test_eegdfus_forward_backward_ddim_ddpm_and_checkpoint(self) -> None:
        model = EEGDfusDDPM(feats=8, signal_length=64, num_steps=10, schedule="quadratic")
        clean = torch.randn(2, 1, 64)
        noisy = clean + 0.5 * torch.randn(2, 1, 64)
        loss = model.training_loss(clean, noisy)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        out_ddim = model.denoise_ddim(noisy, ddim_steps=5, seed=0, use_amp=False)
        out_ddim2 = model.denoise_ddim(noisy, ddim_steps=5, seed=0, use_amp=False)
        self.assertEqual(tuple(out_ddim.shape), (2, 1, 64))
        torch.testing.assert_close(out_ddim, out_ddim2)

        out_ddpm = model.denoise_ddpm(noisy, seed=0, use_amp=False)
        self.assertEqual(tuple(out_ddpm.shape), (2, 1, 64))

        den = EEGDfusDenoiser(
            model, name="EEGDfus_Test", device="cpu", denoiser_sfreq=256.0,
            window_size=64, hop_size=32, sampler="ddim", ddim_steps=5, batch_windows=4, use_amp=False,
        )
        arr = np.random.randn(2, 2, 80).astype(np.float32)
        out = den(arr, sfreq=256.0)
        self.assertEqual(out.shape, arr.shape)
        self.assertTrue(np.isfinite(out).all())

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eegdfus.pt"
            den.save_checkpoint(p)
            den2 = EEGDfusDenoiser.from_checkpoint(p, device="cpu", name="EEGDfus_Test2")
            out2 = den2(arr, sfreq=256.0)
            np.testing.assert_allclose(out, out2, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
