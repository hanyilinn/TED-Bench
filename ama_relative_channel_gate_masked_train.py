#!/usr/bin/env python3
"""Efficient masked-channel trainer for the frozen AMA-relative protocol.

The first row-wise implementation represented each selected channel as an
independent pseudo-trial.  That changes neither the frozen selection masks nor
the selected examples, but it makes ``NoiseInjectorV2`` synthesize a separate
noise field for hundreds of thousands of pseudo-trials and is unnecessarily
slow.  This trainer keeps the original [window, 62 channels, 512] structure,
generates exactly the benchmark-style multi-channel synthetic field once per
window, and applies the already-frozen channel mask only when calculating the
loss/validation rows.

Consequently, all three arms have identical source windows, full-channel noise
realizations, SNR draws, model initialization, optimization seed and *selected*
channel-row count.  They differ solely in which precommitted channel identities
contribute to the loss: AMA-relative good, quality-blind topology-spread, or
quality-blind random.  No test waveform is read.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from ama_relative_channel_gate import (
    CONFIG, DEFAULT_PROTOCOL, HERE, PROJECT, _part_blocks, _print_protocol_summary,
    _read_protocol, _record_index, _training_metadata, _write_new_json,
)

# The trainer is executed from ``emotion_libeer/stage1_idea2_ft``, whereas the
# reusable denoiser and noise-injector packages live at the benchmark project
# root.  Make that dependency explicit rather than relying on a caller-set
# ``PYTHONPATH``.
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def build_windows_and_masks(protocol: dict, corpus_dir: Path, arm: str):
    """Return full multi-channel source windows plus the frozen boolean mask."""
    field = {"good": "good_channels", "blind": "blind_channels",
             "random": "random_channels"}[arm]
    records = _record_index(protocol)
    xs, ms = {"train": [], "val": []}, {"train": [], "val": []}
    for part in protocol["config"]["parts"]:
        meta = __import__("json").loads((corpus_dir / f"p{part}.json").read_text())
        with np.load(corpus_dir / f"p{part}.npz") as z:
            arrays = {"train": np.asarray(z["X_train"]),
                      "val": np.asarray(z["X_val"])}
        for split, x in arrays.items():
            for trial, block in _part_blocks(x, meta, split):
                r = records[(part, split, trial)]
                wi = np.asarray(r["selected_window_indices"], dtype=np.int64)
                ci = np.asarray(r[field], dtype=np.int64)
                picked = np.ascontiguousarray(block[wi], dtype=np.float32)
                mask = np.zeros((len(wi), picked.shape[1]), dtype=bool)
                mask[:, ci] = True
                if picked.shape[1] != r["n_channels"] or int(mask.sum()) != len(wi) * len(ci):
                    raise AssertionError((part, split, trial, picked.shape, mask.sum(), r))
                xs[split].append(picked)
                ms[split].append(mask)
        del arrays
        gc.collect()
    X, V = np.concatenate(xs["train"], axis=0), np.concatenate(xs["val"], axis=0)
    MX, MV = np.concatenate(ms["train"], axis=0), np.concatenate(ms["val"], axis=0)
    if X.shape[:2] != MX.shape or V.shape[:2] != MV.shape or X.shape[-1] != 512:
        raise AssertionError((X.shape, V.shape, MX.shape, MV.shape))
    selected = {"train": int(MX.sum()), "val": int(MV.sum())}
    if selected["train"] + selected["val"] != protocol["row_count_per_arm"][arm]:
        raise AssertionError((selected, protocol["row_count_per_arm"][arm]))
    return X, V, MX, MV, selected


def _masked_loader(clean_eeg, mask, injector, noise_type, batch_size, *, validation):
    """Use the canonical benchmark mixer, then retain only frozen mask rows."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    import denoisers.finetune as ft

    full = (ft._prepare_val_loader(clean_eeg, injector, noise_type, batch_size)
            if validation else
            ft._prepare_batch(clean_eeg, injector, noise_type, batch_size))
    noisy_t, clean_t = full.dataset.tensors
    keep = torch.from_numpy(mask.reshape(-1)).bool()
    if len(keep) != len(noisy_t):
        raise AssertionError((len(keep), len(noisy_t), clean_eeg.shape, mask.shape))
    return DataLoader(TensorDataset(noisy_t[keep], clean_t[keep]),
                      batch_size=batch_size, shuffle=not validation, drop_last=False)


def _snapshot(model):
    if isinstance(model, tuple):
        return {k: {n: t.detach().clone() for n, t in m.state_dict().items()}
                for k, m in zip(("i_net", "m_net"), model)}
    return {n: t.detach().clone() for n, t in model.state_dict().items()}


def _restore(model, state):
    if isinstance(model, tuple):
        model[0].load_state_dict(state["i_net"])
        model[1].load_state_dict(state["m_net"])
    else:
        model.load_state_dict(state)


def train_masked(X, V, MX, MV, *, cfg: dict, seed: int, device: str, out_path: Path,
                 arm: str):
    """Canonical FT objective with a fixed channel-loss mask."""
    import torch
    import torch.nn as nn
    import denoisers.finetune as ft
    from denoisers.finetune import _load_pretrained, _model_forward, _validate
    from utils.noise_injector_v2 import NoiseInjectorV2
    from finetune_featpres import band_log_power

    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))
    model = _load_pretrained(cfg["model"], cfg["noise_type"], dev)
    params = [p for m in (model if isinstance(model, tuple) else (model,))
              for p in m.parameters() if p.requires_grad]
    opt = torch.optim.RMSprop(params, lr=float(cfg["lr"]), alpha=0.9)
    mse = nn.MSELoss()
    weights = torch.tensor(cfg["band_weights"], dtype=torch.float32, device=dev)
    val_inj = NoiseInjectorV2(sfreq=256, seed=seed, artifact_partition="validation")
    val_loader = _masked_loader(V, MV, val_inj, cfg["noise_type"],
                                int(cfg["batch_size"]), validation=True)
    best, best_state, t0 = float("inf"), None, time.time()

    for ep in range(int(cfg["epochs"])):
        inj = NoiseInjectorV2(sfreq=256, seed=seed + ep * 1000,
                               artifact_partition="train")
        loader = _masked_loader(X, MX, inj, cfg["noise_type"],
                                int(cfg["batch_size"]), validation=False)
        tot = nb = 0
        acc = np.zeros(3, dtype=float)
        for noisy, clean in loader:
            noisy, clean = noisy.to(dev), clean.to(dev)
            opt.zero_grad()
            out = _model_forward(model, cfg["model"], noisy)
            l_den = mse(out, clean)
            l_band = mse(band_log_power(out, weights), band_log_power(clean, weights))
            cid = _model_forward(model, cfg["model"], clean.unsqueeze(1))
            l_id = mse(cid, clean)
            loss = l_den + float(cfg["lam_band"]) * l_band + float(cfg["lam_id"]) * l_id
            loss.backward()
            opt.step()
            tot += float(loss.item())
            acc += (float(l_den.item()), float(l_band.item()), float(l_id.item()))
            nb += 1
        vl = _validate(model, cfg["model"], val_loader, dev)
        if vl < best:
            best, best_state = vl, _snapshot(model)
        acc /= max(nb, 1)
        print(f"[ama-mask] {arm} ep{ep+1}/{cfg['epochs']} loss={tot/max(nb,1):.5f} "
              f"(den={acc[0]:.5f} band={acc[1]:.5f} id={acc[2]:.5f}) "
              f"val={vl:.5f} best={best:.5f} elapsed={time.time()-t0:.1f}s",
              flush=True)
        # Release the epoch's full [windows,channels,time] noisy buffers before
        # the next noise realization.  Validation remains fixed and is retained.
        del loader
        gc.collect()
    if best_state is None:
        raise AssertionError("no validation epoch completed")
    _restore(model, best_state)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_snapshot(model), out_path)
    return best, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("dry-run", "train"), required=True)
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--arm", choices=("good", "blind", "random"), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    protocol = _read_protocol(a.protocol)
    _print_protocol_summary(protocol)
    corpus = HERE / "corpus" / protocol["config"]["dataset"]
    X, V, MX, MV, counts = build_windows_and_masks(protocol, corpus, a.arm)
    print(f"[ama-mask] arm={a.arm} X={X.shape} V={V.shape} "
          f"selected_train={counts['train']} selected_val={counts['val']}", flush=True)
    if a.mode == "dry-run":
        return 0
    cfg = protocol["config"]
    ckpt = (PROJECT / "denoisers" / "checkpoints_finetuned" /
            f"emotion_{cfg['dataset']}_shared_{a.tag}" /
            f"{cfg['noise_type']}_{cfg['model']}_finetuned.pkl")
    outmeta = HERE / "results" / f"ama_rel_gate_v1_masked_train_{a.tag}.json"
    if ckpt.exists() or outmeta.exists():
        raise SystemExit(f"[ama-mask] refuses overwrite: checkpoint={ckpt.exists()} meta={outmeta.exists()}")
    stable = zlib.crc32(f"{cfg['model']}/{cfg['noise_type']}/ama-rel-mask-v1".encode()) % 997
    seed = int(cfg["training_seed"]) + stable
    print(f"[ama-mask] TRAIN arm={a.arm} tag={a.tag} seed={seed} device={a.device}",
          flush=True)
    best, secs = train_masked(X, V, MX, MV, cfg=cfg, seed=seed, device=a.device,
                              out_path=ckpt, arm=a.arm)
    if not ckpt.exists() or ckpt.stat().st_size == 0:
        raise SystemExit(f"[ama-mask] missing checkpoint after training: {ckpt}")
    metadata = _training_metadata(protocol, a.arm, a.tag, counts, best, secs)
    metadata["trainer"] = "masked-channel trainer; benchmark-style full-channel noise then loss mask"
    metadata["mask_row_counts"] = counts
    _write_new_json(outmeta, metadata)
    print(f"[ama-mask] DONE checkpoint={ckpt} metadata={outmeta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
