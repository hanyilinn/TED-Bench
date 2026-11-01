#!/usr/bin/env python3
"""The canonical feature-preserving fine-tune step, shared by every arm.

Why this file exists rather than a third copy of the loop
--------------------------------------------------------
The first two arms each carried their own copy of the training loop, and the
copies had already diverged from intent in a way that mattered: both used

    best_state = _snapshot(model)   # -> model.state_dict()

and `state_dict()` returns *references* to the live parameters, not copies.  So
`best_state` kept tracking every later update and the final
`_restore(model, best_state)` was an identity operation: the "best-val model
selection" did nothing and every saved checkpoint was the LAST epoch.  Measured
on the 135 completed fp0.05 tasks (from the per-epoch val series in
queue_featpres/logs/): the argmin of val was the last epoch in 103 of them, and
where it was not, saving last instead of best cost a mean of 0.0013 val MSE
(max 0.0063).  Small, but it is not what the code says it does, and it is the
kind of quantity that silently differs between arms.

So the step lives here once, with a snapshot that actually copies, and arms call
it.  `finetune_featpres.py` still has its own inline copy because a queue was
running against it when this was written; it should be repointed at `train_one`
once that queue drains, at which point the legacy copy disappears.

Reference numbers the next arm is designed against (all from the logs above):
  * val was still falling at epoch 15 in 97 of 116 EEGDnet tasks, mean
    -0.00066/epoch; one window of 15 more epochs projects ~9% lower val MSE.
  * EEGDnet costs ~43 s/epoch at 1004 windows; cost is linear in window count.

CORRECTION (2026-09-12): an earlier version of this docstring said a per-part
task sees "~4 steps/epoch, so 15 epochs is ~60 gradient steps", and concluded
the arms were step-starved.  That step count was wrong by 61x.  `_prepare_batch`
reshapes [N, C, T] -> [N*C, 1, T], so the loader holds one row per (window,
channel): 1004 windows x 62 channels = 244 batches/epoch at batch_size 256,
measured directly (probe_steps_per_epoch.py).  A 15-epoch per-part task is therefore
3,660 gradient steps, not 60, and the arm is not step-starved.

What survives the correction is the *data* argument, which is stronger than the
step argument it was standing on: a per-part task sees 1004 windows from ONE
subject-session -- 244 x 15 steps over an extremely narrow distribution.  The
val curve still falling at epoch 15 says the truncated 15-epoch schedule has not
converged, not that the model lacks steps.  So the shared arm below is justified
by the diversity of its 45 parts rather than by a step deficit: its 8000-window
x 25-epoch budget is ~48,000 steps, ~13x the per-part count.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# The loss and the band layout come from finetune_featpres rather than being
# restated: a second definition of the objective is exactly how two arms stop
# being comparable.  Importing it runs only module-level constants and function
# definitions (its work is behind an `if __name__` guard).
from finetune_featpres import band_log_power


def snapshot(model) -> dict:
    """state_dict with the tensors *cloned*, so it can be restored later.

    The clone is the whole point.  `model.state_dict()` alone aliases the live
    parameters; see the module docstring.
    """
    if isinstance(model, tuple):
        return {k: {n: t.detach().clone() for n, t in m.state_dict().items()}
                for k, m in zip(('i_net', 'm_net'), model)}
    return {n: t.detach().clone() for n, t in model.state_dict().items()}


def restore(model, state) -> None:
    if isinstance(model, tuple):
        model[0].load_state_dict(state['i_net'])
        model[1].load_state_dict(state['m_net'])
    else:
        model.load_state_dict(state)


def train_one(X_train, X_val, model_name, noise_type, *, seed, epochs, lr,
              batch_size, lam_band, lam_id, band_weights, device, out_path,
              label, log_every=1):
    """Train one feature-preserving denoiser; save the best-val state.

        L = MSE(f(x_noisy), x_clean)
          + lam_band * MSE(logBP(f(x_noisy)), logBP(x_clean))
          + lam_id   * MSE(f(x_clean), x_clean)

    Everything else (per-channel standardisation, injection protocol, RMSprop at
    lr, epoch-wise reseeding) is inherited from denoisers.finetune so a
    checkpoint from here is a drop-in replacement for a published one.

    Returns (best_val, seconds).
    """
    import denoisers.finetune as ft
    from denoisers.finetune import (_load_pretrained, _model_forward,
                                    _prepare_batch, _validate)
    from utils.noise_injector_v2 import NoiseInjectorV2

    device = torch.device(device)
    w = torch.tensor(band_weights, dtype=torch.float32, device=device)
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))

    model = _load_pretrained(model_name, noise_type, device)
    params = [p for m in (model if isinstance(model, tuple) else (model,))
              for p in m.parameters() if p.requires_grad]
    opt = torch.optim.RMSprop(params, lr=lr, alpha=0.9)
    mse = nn.MSELoss()

    val_injector = NoiseInjectorV2(sfreq=256, seed=seed,
                                   artifact_partition='validation')
    val_loader = ft._prepare_val_loader(X_val, val_injector, noise_type,
                                        batch_size)
    best = float('inf')
    best_state = None

    for ep in range(epochs):
        inj = NoiseInjectorV2(sfreq=256, seed=seed + ep * 1000,
                              artifact_partition='train')
        loader = _prepare_batch(X_train, inj, noise_type, batch_size)
        tot = nb = 0
        acc = np.zeros(3)
        for noisy, clean in loader:
            noisy, clean = noisy.to(device), clean.to(device)
            opt.zero_grad()
            out = _model_forward(model, model_name, noisy)
            l_den = mse(out, clean)
            l_band = (mse(band_log_power(out, w), band_log_power(clean, w))
                      if lam_band else torch.zeros((), device=device))
            if lam_id:
                cid = _model_forward(model, model_name, clean.unsqueeze(1))
                l_id = mse(cid, clean)
            else:
                l_id = torch.zeros((), device=device)
            loss = l_den + lam_band * l_band + lam_id * l_id
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
            acc += [float(l_den), float(l_band), float(l_id)]
        vl = _validate(model, model_name, val_loader, device)
        if vl < best:
            best = vl
            best_state = snapshot(model)
        acc /= max(nb, 1)
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f'[fp] {label} {model_name}/{noise_type} ep{ep+1}/{epochs} '
                  f'loss={tot/max(nb,1):.5f} (den={acc[0]:.5f} '
                  f'band={acc[1]:.5f} id={acc[2]:.5f}) val={vl:.5f} '
                  f'best={best:.5f} ({time.time()-t0:.1f}s)', flush=True)

    if best_state is not None:
        restore(model, best_state)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(snapshot(model), out_path)
    print(f'[fp] DONE {out_path} best_val={best:.5f} '
          f'({time.time()-t0:.1f}s)', flush=True)
    return best, time.time() - t0
