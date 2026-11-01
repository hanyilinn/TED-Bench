#!/usr/bin/env python3
"""Feature-preserving fine-tuning of the shared denoisers on SEED.

Why this exists
---------------
The published emotion grid is negative on EMG and motion while matching the MI
arm on ECG (see EMOTION_MI_PARITY_OBJECTIVE.md).  Two measurements localise the
cause to the *objective*, not the architecture:

1. Band attribution on dep_1 (DGCNN and GCBNet, both agreeing): taking only
   beta or only gamma from the denoised-EMG features reproduces the entire
   collapse, and restoring gamma alone recovers the cell to at-or-above clean.
   So the damage is carried by the beta/gamma DE features -- exactly EMG's band.

2. Direct per-band DE measurement (dep_1 / dep_2, EEGDnet / CT_DCENet): the
   denoised gamma band is the largest deviation from clean in *both*
   directions -- 0.43 vs clean 2.15 on dep_2 (80% over-suppression) and 3.42 vs
   clean 2.66 on dep_1 (under-suppression).  The baseline fine-tuning objective
   is plain waveform MSE (denoisers/finetune.py: criterion = nn.MSELoss()), and
   an MSE-optimal denoiser regresses toward the conditional mean, which is
   precisely a loss of band power.

So ``build_ft_corpus`` + ``finetune_one`` adapt the denoiser *domain* but keep
the objective that causes the damage.  This script keeps the domain adaptation
and adds the missing term.

Objective
---------
    L = MSE(f(x_noisy), x_clean)                      # denoising (as before)
      + lam_band * MSE(logBP(f(x_noisy)), logBP(x_clean))
      + lam_id   * MSE(f(x_clean), x_clean)           # near-identity on clean

``logBP`` is the log band power in the five DE bands the downstream extractor
uses ([1,4] [4,8] [8,14] [14,31] [31,50] Hz), computed with an rFFT over the
512-point / 256 Hz window.  It is a differentiable surrogate for the DE-LDS
feature the frozen decoder actually consumes.

Everything else -- the data flow, the per-channel standardization, the noise
injection protocol, RMSprop at lr=1e-5 -- is inherited unchanged from
``denoisers.finetune`` so the fine-tuned checkpoint is a drop-in replacement
and the comparison against the base grid stays apples-to-apples.

Splits
------
The corpus is read from ``build_ft_corpus.py`` output, which (after the S6 fix)
reproduces the published grid manifest's train/val/test partition exactly for
every part.  The corpus contains only the classifier-TRAIN/val trials, so the
part's TEST trials never enter fine-tuning -- the red line.

Usage
-----
  CUDA_VISIBLE_DEVICES=1 python3 finetune_featpres.py \
      --parts 1 2 3 --models EEGDnet CT_DCENet --noise-types EMG \
      --lam-band 1.0 --lam-id 1.0 --epochs 15
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'denoisers'))

HERE = Path(__file__).resolve().parent           # .../emotion_libeer/stage1_idea2_ft
PROJ = HERE.parents[1]                           # .../09_Benchmark_EEGDenoise

# The five DE bands, in the order LibEER's de_extraction emits them.
BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 31.0), (31.0, 50.0))
FS = 256.0


def band_log_power(x: torch.Tensor, weights: torch.Tensor | None = None
                   ) -> torch.Tensor:
    """(B, T) real signal @256 Hz -> (B, 5) log band power.

    A differentiable stand-in for the downstream DE feature: rFFT, mean power
    per band, log.  Mean (not sum) keeps the scale independent of band width.
    """
    spec = torch.fft.rfft(x, dim=-1)
    power = spec.real ** 2 + spec.imag ** 2                       # (B, F)
    freqs = torch.fft.rfftfreq(x.shape[-1], d=1.0 / FS).to(x.device)
    out = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        if not bool(m.any()):
            out.append(torch.zeros(x.shape[0], device=x.device))
            continue
        out.append(torch.log(power[:, m].mean(-1) + 1e-8))
    bp = torch.stack(out, dim=-1)                                 # (B, 5)
    if weights is not None:
        bp = bp * weights
    return bp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    ap.add_argument('--parts', type=int, nargs='+', required=True)
    ap.add_argument('--models', nargs='+', default=['EEGDnet', 'CT_DCENet'])
    ap.add_argument('--noise-types', nargs='+', default=['EMG'])
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--batch-size', type=int, default=256)
    # Scale note: the denoising MSE is O(0.1) on the per-channel-standardized
    # windows, while a log-band-power MSE is O(1-4) because log power sits near
    # -5 with O(1) deviations.  lam_band therefore has to be well below 1 to
    # stay comparable to the denoising term; 1.0 was measured to be ~200x too
    # strong in the smoke test (val MSE drifted 0.1038 -> 0.1068 as the model
    # was pulled away from denoising).
    ap.add_argument('--lam-band', type=float, default=0.05)
    ap.add_argument('--lam-id', type=float, default=1.0)
    ap.add_argument('--band-weights', type=float, nargs=5,
                    default=[1.0, 1.0, 1.0, 1.0, 1.0],
                    help='per-band weight, delta..gamma')
    ap.add_argument('--tag', default='fp', help='checkpoint task suffix')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--corpus-root', type=Path, default=None)
    ap.add_argument('--ckpt-root', type=Path, default=None)
    a = ap.parse_args(argv)

    import denoisers.finetune as ft
    from denoisers.finetune import (_load_pretrained, _model_forward,
                                    _prepare_batch, _validate)
    from utils.noise_injector_v2 import NoiseInjectorV2

    device = torch.device(a.device)
    corpus_root = a.corpus_root or (HERE / 'corpus')
    ckpt_root = a.ckpt_root or (PROJ / 'denoisers' / 'checkpoints_finetuned')
    w = torch.tensor(a.band_weights, dtype=torch.float32, device=device)

    for part in a.parts:
        npz = corpus_root / a.dataset / f'p{part}.npz'
        if not npz.exists():
            print(f'[fp] skip part {part}: no corpus {npz}', flush=True)
            continue
        z = np.load(npz)
        X_train, X_val = z['X_train'], z['X_val']
        save_dir = ckpt_root / f'emotion_{a.dataset}_p{part}_{a.tag}'
        save_dir.mkdir(parents=True, exist_ok=True)

        for model_name in a.models:
            for noise_type in a.noise_types:
                out_path = save_dir / f'{noise_type}_{model_name}_finetuned.pkl'
                if out_path.exists():
                    print(f'[fp] skip existing {out_path}', flush=True)
                    continue
                t0 = time.time()
                seed = 20240904 + part * 131 + hash((model_name, noise_type)) % 997
                torch.manual_seed(seed)
                np.random.seed(seed % (2 ** 31))

                model = _load_pretrained(model_name, noise_type, device)
                params = [p for m in (model if isinstance(model, tuple) else (model,))
                          for p in m.parameters() if p.requires_grad]
                opt = torch.optim.RMSprop(params, lr=a.lr, alpha=0.9)
                mse = nn.MSELoss()

                val_injector = NoiseInjectorV2(sfreq=256, seed=seed,
                                               artifact_partition='validation')
                val_loader = ft._prepare_val_loader(X_val, val_injector,
                                                    noise_type, a.batch_size)
                best = float('inf')
                best_state = None

                for ep in range(a.epochs):
                    inj = NoiseInjectorV2(sfreq=256, seed=seed + ep * 1000,
                                          artifact_partition='train')
                    loader = _prepare_batch(X_train, inj, noise_type, a.batch_size)
                    tot = nb = 0
                    acc = np.zeros(3)
                    for noisy, clean in loader:
                        noisy, clean = noisy.to(device), clean.to(device)
                        opt.zero_grad()
                        out = _model_forward(model, model_name, noisy)
                        l_den = mse(out, clean)
                        l_band = (mse(band_log_power(out, w),
                                      band_log_power(clean, w))
                                  if a.lam_band else torch.zeros((), device=device))
                        if a.lam_id:
                            cid = _model_forward(model, model_name,
                                                 clean.unsqueeze(1))
                            l_id = mse(cid, clean)
                        else:
                            l_id = torch.zeros((), device=device)
                        loss = l_den + a.lam_band * l_band + a.lam_id * l_id
                        loss.backward()
                        opt.step()
                        tot += float(loss.item()); nb += 1
                        acc += [float(l_den), float(l_band), float(l_id)]
                    vl = _validate(model, model_name, val_loader, device)
                    if vl < best:
                        best = vl
                        best_state = _snapshot(model)
                    acc /= max(nb, 1)
                    print(f'[fp] p{part} {model_name}/{noise_type} ep{ep+1}/'
                          f'{a.epochs} loss={tot/max(nb,1):.5f} '
                          f'(den={acc[0]:.5f} band={acc[1]:.5f} id={acc[2]:.5f}) '
                          f'val={vl:.5f} ({time.time()-t0:.1f}s)', flush=True)

                if best_state is not None:
                    _restore(model, best_state)
                torch.save(_snapshot(model), out_path)
                print(f'[fp] DONE {out_path} best_val={best:.5f} '
                      f'({time.time()-t0:.1f}s)', flush=True)
    return 0


def _snapshot(model):
    """state_dict for a plain model, or {i_net, m_net} for EEGIFNet."""
    if isinstance(model, tuple):
        return {'i_net': model[0].state_dict(), 'm_net': model[1].state_dict()}
    return model.state_dict()


def _restore(model, state):
    if isinstance(model, tuple):
        model[0].load_state_dict(state['i_net'])
        model[1].load_state_dict(state['m_net'])
    else:
        model.load_state_dict(state)


if __name__ == '__main__':
    raise SystemExit(main())
