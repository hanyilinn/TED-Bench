"""Offline coverage of the eight additional Phase 7 single-channel models."""
from __future__ import annotations

import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/phase7_unified_benchmark")]

import model_factory as factory
from mtb_eeg.denoiser import ASNet, DenoiseMamba, E4D, EORNet, MSTPNet, PureMamba1, PureMamba2SSD, TaskEEGDiT

COUNTS = {
    "DenoiseMamba": 2_610_580,
    "ASNet": 602_802,
    "EORNet": 8_064_129,
    "MSTPNet": 20_554_833,
    "EDGeNet": 85_782,
    "BGMSCA": 400_833,
    "E4D": 12_061_953,
    "TaskEEGDiT": 3_863_905,
}
GENERATIVE = ("E4D", "TaskEEGDiT")
CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def cpu_runtime():
    threads = torch.get_num_threads()
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        try:
            yield
        finally:
            torch.set_num_threads(threads)
            random.setstate(py_state)
            np.random.set_state(np_state)


def check_gradients(model, loss):
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    bad = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert not bad


def test_registry():
    assert factory.NEW_REPRO_6_MODELS == tuple(COUNTS)[2:]
    assert factory.NEW_REPRO_8_MODELS == tuple(COUNTS)
    assert factory.CORE_11_MODELS == (
        "SimpleCNN",
        "ResCNN",
        "EEGDnet",
        "EEGIFNet",
        "CT_DCENet",
        "DuoCL",
        "GCTNet",
        "EEGDiR",
        "EEGDfus",
        "STAND_Net",
        "BandRouteNet",
    )
    assert set(COUNTS).isdisjoint(factory.CORE_11_MODELS)
    assert {"Diff_ADN", "MTGNet", "DenoFlow_1D"} <= factory.MODEL_TRAIN_DEFAULTS.keys()


def test_published_roster():
    published = factory.BENCHMARK_21_PUBLISHED_MODELS
    assert len(published) == len(set(published)) == 21
    assert published == factory.CORE_11_MODELS + ("Diff_ADN", "MTGNet") + factory.NEW_REPRO_8_MODELS
    assert set(published).isdisjoint({"DenoFlow", "DenoFlow_1D", "DenoFlow_MC"})


def test_asnet_official_equivalence(tmp_path):
    staged = (
        Path.home() / ".gemini/antigravity/brain/daa21b0d-3409-4db3-b156-43a237762ec3"
        / "scratch/official_repos/ASNet/ASNet.py"
    )
    source = Path(os.environ.get("ASNET_OFFICIAL_SOURCE", staged))
    if not source.is_file():
        pytest.skip("Set ASNET_OFFICIAL_SOURCE to the author's ASNet.py to compare weights")
    reference = runpy.run_path(str(source))["ASNet"]().eval()
    with torch.no_grad():
        # The default zero scales bypass both attention residuals.
        for name, param in reference.named_parameters():
            if name.endswith((".beta", ".gamma")):
                param.uniform_(-0.5, 0.5)
        path = tmp_path / "weights/asnet/EOG_ASNet_best.pt"
        path.parent.mkdir(parents=True)
        torch.save(reference.state_dict(), path)
        model = factory.load_pretrained_eegdn_model(
            "ASNet", "EOG", legacy_root=tmp_path, mtb_root=tmp_path, device=CPU
        )
        assert isinstance(model, ASNet)
        x = torch.randn(2, 512)
        expected = reference(x)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=1e-6)
        torch.testing.assert_close(model(x[:, None])[:, 0], expected, rtol=0, atol=1e-6)


def test_mamba2_against_sequential_recurrence():
    # Exercise multiple SSD blocks and a partial final block.
    m = PureMamba2SSD(8, d_state=3, n_heads=4, expand=2)
    u = torch.randn(2, 73, 8)
    z, xbc, delta = m.in_proj(u).split((16, 22, 4), -1)
    xbc = F.silu(m.conv1d(xbc.transpose(1, 2))[..., :73]).transpose(1, 2)
    x, b, c = xbc.split((16, 3, 3), -1)
    x = x.reshape(2, 73, 4, 4)
    dt = F.softplus(delta + m.dt_bias)
    a = torch.exp(-dt * m.A_log.exp())
    state = torch.zeros(2, 4, 4, 3)
    ys = []
    for t in range(u.size(1)):
        drive = x[:, t] * dt[:, t, :, None]
        state = a[:, t, :, None, None] * state + drive[..., None] * b[:, t, None, None, :]
        ys.append((state * c[:, t, None, None, :]).sum(-1) + m.D[:, None] * x[:, t])
    expected = m.out_proj(torch.stack(ys, 1).flatten(2) * F.silu(z))
    actual = m(u)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(m(u[:, :37]), expected[:, :37])
    params = tuple(m.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params)
    )


@pytest.mark.parametrize("length", (520, 1024))
def test_denoisemamba_stage_lengths(length):
    model = DenoiseMamba(signal_length=length).eval()
    x = torch.randn(1, 1, length)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_mamba_parameters_and_reference_scan():
    m = PureMamba1(17, d_state=3)
    shapes = {
        "A_log": (34, 3),
        "D": (34,),
        "in_proj.weight": (68, 17),
        "conv1d.weight": (34, 1, 4),
        "conv1d.bias": (34,),
        "x_proj.weight": (8, 34),
        "dt_proj.weight": (34, 2),
        "dt_proj.bias": (34,),
        "out_proj.weight": (17, 34),
    }
    assert {k: tuple(v.shape) for k, v in m.state_dict().items()} == shapes
    assert m.dt_proj.weight.abs().max() <= 2**-0.5
    dt = F.softplus(m.dt_proj.bias)
    assert dt.min() >= 0.001 and dt.max() <= 0.1
    u = torch.randn(2, 9, 17)
    x, z = m.in_proj(u).chunk(2, -1)
    x = F.silu(m.conv1d(x.transpose(1, 2))[..., :9]).transpose(1, 2)
    rank, b, c = m.x_proj(x).split([2, 3, 3], dim=-1)
    dt = F.softplus(m.dt_proj(rank))
    da = torch.einsum("bld,dn->bldn", dt, -m.A_log.exp()).exp()
    dbu = torch.einsum("bld,bln,bld->bldn", dt, b, x)
    state = torch.zeros_like(dbu[:, 0])
    ys = []
    for i in range(9):
        state = state * da[:, i] + dbu[:, i]
        ys.append(torch.einsum("bdn,bn->bd", state, c[:, i]))
    expected = m.out_proj((torch.stack(ys, 1) + x * m.D) * F.silu(z))
    torch.testing.assert_close(m(u), expected)
    torch.testing.assert_close(m(u[:, :5]), expected[:, :5])


@pytest.mark.parametrize("name", COUNTS)
def test_forward_and_backward(name):
    model = factory.instantiate_model(name, ROOT, CPU)
    assert sum(p.numel() for p in model.parameters()) == COUNTS[name]
    noisy = torch.randn(2, 512)
    model.eval()
    with torch.no_grad():
        out = model(noisy)
        out3 = model(noisy[:, None])
        assert out.shape == noisy.shape and out3.shape == (2, 1, 512)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, out3[:, 0])
    model.train()
    clean = torch.randn_like(noisy)
    if name in GENERATIVE:
        loss = model.training_loss(clean[:, None], noisy[:, None])
    else:
        loss = F.mse_loss(model(noisy), clean)
    check_gradients(model, loss)


def test_presets():
    x = torch.randn(1, 1, 512)
    model = MSTPNet(preset="eog")
    assert sum(p.numel() for p in model.parameters()) == 15_475_517
    assert model(x).shape == x.shape
    x = x.expand(1, 3, 512)
    assert EORNet(chan=3)(x).shape == x.shape


@pytest.mark.parametrize("name", GENERATIVE)
def test_seed_and_default_evaluations(name):
    m = factory.instantiate_model(name, ROOT, CPU)
    x = torch.randn(2, 512)
    calls = []
    hook = m.model.register_forward_hook(lambda *args: calls.append(1))
    state = torch.random.get_rng_state()
    out = factory.forward_1d_model(m, name, x)
    hook.remove()
    assert len(calls) == (8 if name == "E4D" else 10)
    sample = m.denoise_ode if name == "E4D" else m.denoise_ddim
    assert torch.equal(out, sample(x, seed=0))
    assert not torch.equal(out, sample(x, seed=1))
    assert torch.equal(torch.random.get_rng_state(), state)
    assert m.model.training


@pytest.mark.parametrize("method,nfe", [("euler", 1), ("heun", 2), ("rk4", 4)])
def test_ode_methods(method, nfe):
    model = E4D(n_feats=4, d_model=16, n_channels=16, e_layers=1, d_ff=16)
    calls = []
    model.model.register_forward_hook(lambda *args: calls.append(1))
    x = torch.randn(2, 16)
    out = factory.forward_1d_model(model, "E4D", x, ode_method=method, ode_steps=2)
    assert len(calls) == nfe * 2
    assert torch.isfinite(out).all()


def test_task_conditioned():
    m = factory.instantiate_model(
        "TaskEEGDiT",
        ROOT,
        CPU,
        task_condition=True,
        num_classes=2,
        spectral_prototypes=torch.rand(2, 257),
        q_num_steps=4,
    )
    assert sum(p.numel() for p in m.parameters()) == 3_901_281
    clean, noisy = torch.randn(2, 512), torch.randn(2, 512)
    label = torch.arange(2)
    check_gradients(m, m.training_loss(clean, noisy, label=label))
    with pytest.raises(ValueError, match="label"):
        m.training_loss(clean, noisy)
    with pytest.raises(ValueError, match="OneDResCNN"):
        m.training_loss(clean, noisy, label=label, lambda_content=1)
    # Author initialization zeros the residual FiLM heads. Activate one to test label routing.
    with torch.no_grad():
        m.model.condition_beta.weight.copy_(torch.eye(64))
    out = m.denoise_ddim(noisy[:, None], label=label)
    assert out.shape == noisy.shape and torch.isfinite(out).all()
    assert not torch.equal(out, m.denoise_ddim(noisy, label=label.flip(0)))
    ddpm = factory.forward_1d_model(m, "TaskEEGDiT", noisy, task_sampler="ddpm", label=label)
    assert torch.isfinite(ddpm).all()
    assert torch.equal(ddpm, m.denoise_ddpm(noisy, label=label))


@pytest.mark.parametrize("name", COUNTS)
def test_overlap_add(name):
    model = factory.instantiate_model(name, ROOT, CPU)
    den = factory.UnifiedSingleChannelDenoiser(name, blind_model=model, device="cpu")
    assert den.count_parameters() == COUNTS[name]
    for length in (768, 1024):
        x = np.random.default_rng(length).standard_normal((2, 4, length)).astype("f")
        out = den(x, sfreq=256)
        assert out.shape == x.shape and out.dtype == np.float32
        assert np.isfinite(out).all()


@pytest.mark.parametrize("name", COUNTS)
def test_checkpoint_and_finetune(name, tmp_path):
    initial = factory.instantiate_model(name, tmp_path, CPU)
    path = tmp_path / "weights" / name.lower() / f"EOG_{name}_best.pt"
    path.parent.mkdir(parents=True)
    torch.save({"state_dict": initial.state_dict()}, path)
    x = torch.randn(2, 512)
    loaded = factory.load_pretrained_eegdn_model(
        name,
        "EOG",
        legacy_root=tmp_path,
        mtb_root=tmp_path,
        device=CPU,
    )
    with torch.no_grad():
        out = factory.forward_1d_model(loaded, name, x)
        assert out.shape == x.shape and torch.isfinite(out).all()
        torch.testing.assert_close(out, initial.eval()(x))
    first_name, first_weight = next(initial.named_parameters())
    del initial, loaded
    batches = []

    def sample(n):
        batches.append(n)
        return np.random.randn(n, 512), np.random.randn(n, 512)

    ckpt = tmp_path / "ft.pt"
    options = dict(
        legacy_root=tmp_path,
        mtb_root=tmp_path,
        device="cpu",
        passband_hz=None,
        spec_bands_hz=factory.TASK_COMPLEX_BANDS_HZ["mi"],
        steps=2,
        batch_size=2,
        ckpt_path=ckpt,
    )
    den, stats = factory.finetune_blind_denoiser(name, sample, **options)
    assert stats["steps"] == 2 and 0 < stats["final_ema_loss"] < float("inf")
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert (saved["ema_state_dict"] is not None) == (name in GENERATIVE)
    expected = saved["ema_state_dict"] or saved["state_dict"]
    assert not torch.equal(first_weight, expected[first_name])
    if name in GENERATIVE:
        assert not torch.equal(expected[first_name], saved["state_dict"][first_name])
    reused, info = factory.finetune_blind_denoiser(name, sample, **options)
    assert info["reused_ckpt"] and batches == [2, 2]
    for wrapper in (den, reused):
        assert wrapper.count_parameters() == COUNTS[name]
        for k, value in wrapper._blind_model.state_dict().items():
            assert torch.equal(value, expected[k]), k


@pytest.mark.parametrize("name", COUNTS)
def test_autocast(name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtypes = [torch.bfloat16] if device.type == "cpu" else [torch.float16]
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    # CPU BF16 is emulated on older hosts. Exercise the same operations with
    # narrower channels here, retaining full-size CUDA and float32 coverage.
    small = {
        "MSTPNet": dict(N=16, F=16, H=16, stack_num=1, local_layers=2, global_layers=1),
        "EORNet": dict(emb_size=8, depth=1),
        "E4D": dict(n_feats=8, e_layers=1),
    }
    options = small.get(name, {}) if device.type == "cpu" else {}
    model = factory.instantiate_model(name, ROOT, device, **options)
    clean, noisy = torch.randn(2, 512, device=device), torch.randn(2, 512, device=device)
    for dtype in dtypes:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype):
            if name in GENERATIVE:
                loss = model.training_loss(clean, noisy)
            else:
                loss = F.mse_loss(model(noisy).float(), clean)
        check_gradients(model, loss)
        if name in GENERATIVE:
            assert torch.isfinite(factory.forward_1d_model(model, name, noisy, use_amp=True)).all()


def test_flow_matching_interpolation_and_mean():
    model = E4D(n_feats=4, d_model=16, n_channels=16, e_layers=1, d_ff=16).eval()
    clean = torch.randn(2, 1, 16)
    noisy = torch.randn_like(clean)
    state = torch.random.get_rng_state()
    t = torch.rand(2, 1, 1)
    z = torch.randn_like(clean)
    sigma = (1 - t) + t * 0.0001
    xt = sigma * z + (1 - sigma) * clean
    expected = F.l1_loss(model(xt, noisy, t), clean - z, reduction="mean")
    torch.random.set_rng_state(state)
    torch.testing.assert_close(model.training_loss(clean, noisy), expected)


def test_diffusion_spectrum_and_noise_intervals():
    model = TaskEEGDiT().eval()
    clean = torch.randn(2, 1, 512)
    noisy = torch.randn_like(clean)
    state = torch.random.get_rng_state()
    steps, level = model.sample_continuous_noise_level(2, CPU)
    assert steps.min() <= 500 < steps.max()
    assert (model.sqrt_alphas_cumprod_prev[steps] <= level[:, 0]).all()
    assert (level[:, 0] <= model.sqrt_alphas_cumprod_prev[steps - 1]).all()
    eps = torch.randn_like(clean)
    a = level[:, :, None]
    sigma = (1 - a.square()).sqrt()
    xt = a * clean + sigma * eps
    pred = model.model(xt, noisy, None, level)
    xhat = (xt - sigma * pred) / a

    def spectrum(x):
        power = torch.fft.rfft(x.float(), dim=-1).abs().square()
        return power / (power.sum(-1, keepdim=True) + 1e-8)

    signal = (clean * 1000).half()
    torch.testing.assert_close(model.normalized_power_spectrum(signal), spectrum(signal))
    expected = F.l1_loss(eps, pred) + 100 * F.mse_loss(spectrum(xhat), spectrum(clean))
    torch.random.set_rng_state(state)
    torch.testing.assert_close(model.training_loss(clean, noisy, lambda_style=100), expected)
