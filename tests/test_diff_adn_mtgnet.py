"""Unit tests for faithful Diff-ADN and MTGNet implementations."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from mtb_eeg.denoiser.diff_adn import DiffADN, DiffADNDenoiser
from mtb_eeg.denoiser.mtgnet import MTGNet, MTGNetDenoiser


class TestDiffADNAndMTGNet(unittest.TestCase):
    def test_diff_adn_params_forward_backward_and_plugin(self) -> None:
        m = DiffADN()
        p_s1 = sum(p.numel() for p in m.stage1.parameters())
        p_enc = sum(p.numel() for p in m.encoder.parameters())
        p_ref = sum(p.numel() for p in m.refine_head.parameters())
        p_gate = sum(p.numel() for p in m.update_gate.parameters())
        p_sev = sum(p.numel() for p in m.severity_estimator.parameters())
        p_tot = sum(p.numel() for p in m.parameters())
        print(f"[Diff-ADN params] stage1={p_s1:,} enc={p_enc:,} ref={p_ref:,} gate={p_gate:,} sev={p_sev:,} total={p_tot:,}")
        # Update gate exact match with paper Section 3.4 (2,353)
        self.assertEqual(p_gate, 2353)
        # Compact total footprint close to paper's 259,572 (0.260M)
        self.assertGreater(p_tot, 200_000)
        self.assertLess(p_tot, 340_000)

        x = torch.randn(4, 512)
        y = x + 0.5 * torch.randn(4, 512)
        losses = m.compute_training_loss(x, y, is_emg=True)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        # Verify gradients flow through Stage I, Stage II, and Severity Estimator
        self.assertIsNotNone(m.stage1.cnn_tf_logit.grad)
        self.assertIsNotNone(m.velocity_head.weight.grad)
        self.assertIsNotNone(m.severity_estimator.conv1.weight.grad)

        # Verify plugin wrapper end-to-end
        den = DiffADNDenoiser(m.eval(), device="cpu", passband_hz=(0.5, 45.0))
        arr = np.random.randn(2, 4, 600).astype(np.float32)
        out = den(arr, sfreq=250.0, artifact_type="EOG")
        self.assertEqual(out.shape, arr.shape)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_mtgnet_params_lora_forward_backward_and_plugin(self) -> None:
        m = MTGNet()
        p_tot = sum(p.numel() for p in m.parameters())
        p_guid = sum(p.numel() for p in m.guidance.parameters())
        p_lora = sum(p.numel() for n, p in m.named_parameters() if ("lora_A" in n or "lora_B" in n))
        print(f"[MTGNet params] total={p_tot/1e6:.2f}M guidance={p_guid/1e6:.3f}M lora={p_lora/1e6:.3f}M")
        self.assertGreater(p_tot, 8_000_000)
        self.assertLess(p_tot, 18_000_000)
        self.assertGreater(p_lora, 40_000)

        x = torch.randn(2, 512)
        y = x + 0.5 * torch.randn(2, 512)
        losses = m.compute_training_loss(x, y, train_guidance=True)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        self.assertIsNotNone(m.guidance.mlp[0].weight.grad)

        # Verify LoRA freeze leaves ONLY LoRA weights trainable
        n_lora_tr = m.freeze_backbone_for_lora()
        self.assertEqual(n_lora_tr, p_lora)
        trainable = [n for n, p in m.named_parameters() if p.requires_grad]
        self.assertTrue(all(("lora_A" in n or "lora_B" in n) for n in trainable))

        # Verify plugin wrapper end-to-end
        den = MTGNetDenoiser(m.eval(), device="cpu", passband_hz=(0.5, 45.0), batch_windows=4)
        arr = np.random.randn(1, 2, 512).astype(np.float32)
        out = den(arr, sfreq=256.0, artifact_type="EMG")
        self.assertEqual(out.shape, arr.shape)
        self.assertTrue(np.all(np.isfinite(out)))


if __name__ == "__main__":
    unittest.main()
