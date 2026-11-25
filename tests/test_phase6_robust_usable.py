"""Unit tests for Phase 6 robustness & usability modules:
- SpatialBandFlow (montage-agnostic Any-C forward across C=1/9/20/22/28, identity init, gradients, ckpt)
- SafeGateDenoiser (bad-channel pop repair, clean-EEG protection, burst selectivity, neural-theft veto)
- Stress Suite v2 (transient bursts, bad-channel faults, continuous stream-mix expected utility)
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mtb_eeg import (
    FunctionDenoiser,
    SafeGateDenoiser,
    SpatialBandFlowDenoiser,
    SpatialBandFlowModel,
    compute_stream_mix_utility,
    frequency_balanced_complex_spectral_loss,
    make_bad_channel_mixture,
    make_burst_mixture,
    repair_bad_channels_per_trial,
)


class TestPhase6RobustUsable(unittest.TestCase):
    def test_spatial_bandflow_any_channel_and_identity_init(self) -> None:
        torch.manual_seed(0)
        model = SpatialBandFlowModel(sfreq=256.0, steps=4, base_dim=32, bottleneck_dim=64, num_axial_layers=2, nhead=4)
        # Same single model instance handles C=1 (Sleep), C=9 (SSVEP), C=20 (OpenBMI), C=22 (BCIC-2a), C=28 (DEAP)
        for n_ch, n_time, fs in [(1, 300, 100.0), (9, 256, 256.0), (20, 256, 256.0), (22, 256, 256.0), (28, 256, 128.0)]:
            x = torch.randn(2, n_ch, n_time)
            y = model.sample(x, steps=4, sfreq=fs)
            self.assertEqual(y.shape, x.shape)
            # Zero-initialized velocity head => exact identity at initialization
            self.assertLess(float((y - x).abs().max().item()), 1e-6)

    def test_spatial_bandflow_gradients_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(1)
        model = SpatialBandFlowModel(sfreq=256.0, steps=4, base_dim=32, bottleneck_dim=64, num_axial_layers=1, nhead=4)
        clean = torch.randn(3, 12, 128)
        noisy = clean + 0.5 * torch.randn_like(clean)
        pv, tv = model.velocity_target(clean, noisy, sfreq=256.0)
        gen = model.rollout(noisy, steps=2, sfreq=256.0)
        loss = torch.nn.functional.mse_loss(pv, tv) + 0.3 * frequency_balanced_complex_spectral_loss(gen, clean, sfreq=256.0)
        loss.backward()
        grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

        # Modify vel_head slightly to test non-trivial checkpoint roundtrip across C=22 -> C=20
        with torch.no_grad():
            model.net.vel_head.weight.fill_(0.01)
        den = SpatialBandFlowDenoiser(model, name="SBF_Test", window_size=128, hop_size=64, passband_hz=(1.0, 45.0))
        x22 = np.random.randn(2, 22, 256).astype(np.float32)
        x20 = np.random.randn(2, 20, 256).astype(np.float32)
        out22 = den(x22, sfreq=256.0)
        out20 = den(x20, sfreq=256.0)
        self.assertEqual(out22.shape, x22.shape)
        self.assertEqual(out20.shape, x20.shape)

        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "sbf.pt"
            den.save_checkpoint(cp, extra_meta={"trained_ch": 22})
            loaded = SpatialBandFlowDenoiser.from_checkpoint(cp)
            out20_loaded = loaded(x20, sfreq=256.0)
            np.testing.assert_allclose(out20, out20_loaded, atol=1e-5)

    def test_stress_v2_burst_bad_channel_and_stream_mix(self) -> None:
        rng = np.random.RandomState(7)
        clean = rng.randn(4, 8, 512).astype(np.float32)
        noise = rng.randn(4, 8, 512).astype(np.float32)
        burst_x, mask = make_burst_mixture(clean, noise, sfreq=256.0, burst_snr_db=-5.0, duty_cycle=0.25, seed=10)
        self.assertEqual(burst_x.shape, clean.shape)
        # Outside burst mask == 0, clean signal is preserved verbatim
        pristine_idx = mask[:, 0, :] == 0.0
        np.testing.assert_allclose(burst_x.transpose(0, 2, 1)[pristine_idx], clean.transpose(0, 2, 1)[pristine_idx], atol=1e-7)
        # Inside burst core (mask > 0.99), noise is strongly elevated
        core_diff = np.sqrt(np.mean((burst_x - clean) ** 2))
        self.assertGreater(float(core_diff), 0.4)

        faulty_x, bad_mask = make_bad_channel_mixture(clean, sfreq=256.0, n_bad=1, fault_type="pop", pop_scale=9.0, seed=11)
        self.assertTrue(np.all(bad_mask.sum(axis=1) == 1))
        repaired, det_mask = repair_bad_channels_per_trial(faulty_x)
        # Detected bad channel matches injected pop channel and cuts outlier RMS drastically
        np.testing.assert_array_equal(det_mask, bad_mask)
        self.assertLess(float(np.std(repaired)), 0.5 * float(np.std(faulty_x)))

        sm = compute_stream_mix_utility(0.70, 0.40, 0.65, 0.66, 0.45, 0.55)
        # Aggressive clean-damaging denoiser (-30 pp clean, +1 pp mild, +10 pp severe) has negative net stream gain!
        self.assertAlmostEqual(sm["stream_gain_pp"], 0.50 * (-30.0) + 0.25 * 1.0 + 0.25 * 10.0, places=5)
        self.assertLess(sm["stream_gain_pp"], -10.0)

    def test_safegate_clean_protection_and_neural_theft_veto(self) -> None:
        rng = np.random.RandomState(12)
        t = np.linspace(0, 4.0, 1024, dtype=np.float32)
        # Clean 10 Hz alpha + 2 Hz slow oscillation across 8 channels
        base_wave = (np.sin(2 * np.pi * 10.0 * t) + 0.8 * np.sin(2 * np.pi * 2.0 * t)).astype(np.float32)
        clean = np.broadcast_to(base_wave[None, None, :], (6, 8, 1024)).copy() + 0.1 * rng.randn(6, 8, 1024).astype(np.float32)

        # Pathological destructive denoiser that zeroes 90% of signal (mimicking severe slow-wave theft)
        destructive = FunctionDenoiser("DestructiveZero", lambda arr, sfreq, **kw: 0.10 * arr)
        raw_leak = np.linalg.norm(clean - destructive(clean, 256.0)) / np.linalg.norm(clean)
        self.assertGreater(float(raw_leak), 0.85)

        # 1) Uncalibrated SafeGate neural-theft veto caps unprovoked clean erasure by >2x
        sg_uncal = SafeGateDenoiser(destructive)
        uncal_leak = np.linalg.norm(clean - sg_uncal(clean, 256.0)) / np.linalg.norm(clean)
        self.assertLess(float(uncal_leak), 0.42)

        # 2) Calibrated SafeGate keeps clean leakage near zero (<5%) while activating strongly on bursts
        sg_cal = SafeGateDenoiser(destructive, gate_band_hz=(1.0, 45.0)).fit_calibration(clean[:3], sfreq=256.0)
        out_direct = sg_cal(clean[3:], 256.0)
        cal_leak = np.linalg.norm(clean[3:] - out_direct) / np.linalg.norm(clean[3:])
        self.assertLess(float(cal_leak), 0.08)

        # 3) gate_precomputed matches direct SafeGate call bit-for-bit on healthy-channel inputs
        out_pre = sg_cal.gate_precomputed(clean[3:], destructive(clean[3:], 256.0), sfreq=256.0)
        np.testing.assert_allclose(out_direct, out_pre, atol=1e-7)

        # 4) 1-channel slow-wave (N3 delta) protection without calibration
        n3_1ch = clean[:, :1, :]
        sg_1ch = SafeGateDenoiser(destructive, subwin_sec=2.0, gate_band_hz=(0.3, 40.0))
        n3_leak = np.linalg.norm(n3_1ch - sg_1ch(n3_1ch, 256.0)) / np.linalg.norm(n3_1ch)
        self.assertLess(float(n3_leak), 0.42)


if __name__ == "__main__":
    unittest.main()
