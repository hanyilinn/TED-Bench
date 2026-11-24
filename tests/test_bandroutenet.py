"""Unit tests for the faithful BandRouteNet (BRAANetV2) denoiser port."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mtb_eeg.denoiser.bandroutenet import (
    BandRouteLoss,
    BandRouteNet,
    BandRouteNetConfig,
    BandRouteNetDenoiser,
    default_band_defs_for_fs,
)


class TestBandRouteNet(unittest.TestCase):
    def test_forward_shapes_and_channel_independence(self) -> None:
        cfg = BandRouteNetConfig(fs=256.0, signal_length=256, base_channels=16, latent_channels=32, routing_hidden=16)
        model = BandRouteNet(cfg).eval()
        x = torch.randn(2, 4, 256)
        with torch.no_grad():
            out = model(x)
            out_ch0 = model(x[:, :1, :])
        self.assertEqual(tuple(out["y_hat"].shape), (2, 4, 256))
        self.assertEqual(tuple(out["y_hat_bands"].shape), (2, 4, 6, 256))
        # Official BandRouteNet processes channels strictly independently
        self.assertTrue(torch.allclose(out["y_hat"][:, :1, :], out_ch0["y_hat"], atol=1e-5))

    def test_loss_and_gradients_for_256hz_and_128hz(self) -> None:
        for fs, length in ((256.0, 256), (128.0, 512)):
            cfg = BandRouteNetConfig(fs=fs, signal_length=length, base_channels=16, latent_channels=32, routing_hidden=16)
            self.assertEqual(len(default_band_defs_for_fs(fs)), 6)
            model = BandRouteNet(cfg)
            crit = BandRouteLoss(cfg, model.band_decomp)
            x = torch.randn(3, 1, length)
            y = torch.randn(3, 1, length)
            out = model(x)
            loss = crit(out, y)["loss"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            grad_norm = sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0)

    def test_wrapper_overlap_add_and_checkpoint_roundtrip(self) -> None:
        cfg = BandRouteNetConfig(fs=256.0, signal_length=256, base_channels=16, latent_channels=32, routing_hidden=16)
        den = BandRouteNetDenoiser(
            BandRouteNet(cfg),
            name="BandRouteNet_Test",
            window_size=256,
            hop_size=128,
            passband_hz=(6.0, 90.0),
        )
        rng = np.random.default_rng(7)
        x = rng.standard_normal((2, 3, 400)).astype(np.float32)
        y1 = den(x, sfreq=256.0)
        self.assertEqual(y1.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(y1)))

        with tempfile.TemporaryDirectory() as td:
            cp = den.save_checkpoint(Path(td) / "brn.pt", extra_meta={"tag": "unit"})
            den2 = BandRouteNetDenoiser.from_checkpoint(cp)
            y2 = den2(x, sfreq=256.0)
            self.assertEqual(den2.name, "BandRouteNet_Test")
            self.assertTrue(np.allclose(y1, y2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
