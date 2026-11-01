#!/usr/bin/env python3
"""Stage-1 (idea-2) FT feature materialisation for the downstream pilot.

For each sampled part p and each of its TEST trials (per build_ft_corpus.py
splits), denoise the grid-identical noisy 256 Hz waveform with the part's
fine-tuned denoiser (checkpoints_finetuned/emotion_seed_p{p}) and cache the
DE-LDS feature under the shared emotion feature root with the new condition tag
``('denoised_ft', 'p{p}', den, noise, snr)`` ->
``emotion_features_v1/ft_p{p}_{den}_{noise}_{snr}dB/{s}_{sb}_t{t}.npy``.

The cache is additive (a distinct directory per part-tag), so it never touches
the base-grid ``den_*`` features.  Window count is asserted to equal the clean
feature's, exactly as prepare_denoised_features does.

Usage (after run_ft.py checkpoints exist for the sampled parts):
  CUDA_VISIBLE_DEVICES=1 python3 emotion_libeer/stage1_idea2_ft/prep_ft_features.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

import libeer_common as lc

INJECT_BASE_SEED = 20240904
DENOISE_BS = 16

# Rows per model call in denoise_overlap_add's batched path.  Without it the
# denoiser is called once per (window, channel): one SEED trial is 235 windows x
# 62 channels = 14,570 calls and measured 127.1 s, against 2.9 s for the DE-LDS
# extraction that follows -- i.e. 97% of the cell's cost was per-call overhead.
# Batching the rows into one tall series batch measured 0.17-0.27 s for the same
# trial, and the two agree to 5.1e-07 relative (float32 rounding), so this is the
# same operator computed the same way, not an approximation of it.
# See utils/denoising_windows.py::denoise_overlap_add(window_batch=...).
#
# 256, not 4096: EEGDnet attends over the 512 window points, so its activation
# memory is O(rows x 512^2) -- 4096 rows needs ~4.3 GB for the score tensor
# alone, and five shards per GPU at that size took CUDA OOM at 2026-09-12T01:48
# (denoisers/models/EEGDnet.py:118, `x += self.pos_embedding`).  At 256 the
# score tensor is ~270 MB and the measured cost is still ~0.3 s per trial,
# against 127 s unbatched -- the per-call overhead this removes is fixed cost,
# so the batch only has to be big enough to stop paying it per window.
WINDOW_BATCH = 256
HERE = Path(__file__).resolve().parent


def _trial_seed(s0, sb, t, cond) -> int:
    raw = f'emotion_v1/{s0}/{sb}/{t}/{lc.condtag(cond)}'
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


_CLASSICAL = None


def _classical_ops():
    """name -> operator, for the no-learning control arms.

    Imported from classical_denoise_a2.py rather than redefined here: those
    operators exist precisely so that the A1 (downstream) and A2 (signal-domain)
    verdicts can be compared on the *same* filter, and two copies of a
    Butterworth would eventually drift apart.  Any name passed to --denoisers
    that appears in this dict is applied as a classical operator instead of
    being looked up as a checkpoint.
    """
    global _CLASSICAL
    if _CLASSICAL is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                               / 'analysis_emotion_artifact_eval'
                               / 'emotion_mi_parity'))
        from classical_denoise_a2 import build_operators
        _CLASSICAL = build_operators()
    return _CLASSICAL


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--parts', type=int, nargs='+',
                   default=[1, 10, 19, 27, 36, 45])
    p.add_argument('--noise-types', nargs='+', default=['EOG', 'EMG'])
    p.add_argument('--denoisers', nargs='+', default=['EEGDnet', 'CT_DCENet'])
    p.add_argument('--snr', type=float, nargs='+', default=list(lc.SNR_DB))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tag', default='',
                   help='checkpoint task suffix, e.g. "fp0.05" for '
                        'checkpoints_finetuned/emotion_seed_p{p}_fp0.05/. The '
                        'condition tag becomes p{p}<tag> so the cache lands in '
                        'a distinct ft_* directory and never collides with the '
                        'base fine-tuned features.')
    p.add_argument('--no-batch', action='store_true',
                   help=f'use the one-call-per-(window,channel) path, i.e. '
                        f'window_batch=0 instead of {WINDOW_BATCH}. Only for '
                        f'verifying the batched path against it; it is ~500x '
                        f'slower.')
    p.add_argument('--emit-windows', action='store_true',
                   help='also store finite float32 200 Hz waveform windows '
                        'under EMOTION_WINDOW_ROOT for waveform decoders')
    p.add_argument('--shared', action='store_true',
                   help='materialise against the SHARED arm instead of the '
                        'per-part one: checkpoints_finetuned/'
                        'emotion_seed_shared_<tag>/ (finetune_shared.py), with '
                        'feature tag "shared_<tag>". The CSV condition label is '
                        'unchanged (ft<tag>_...), so pooled_a1.py --tags <tag> '
                        'reads it with no change -- but the CLAIM differs, and '
                        'the per-part and shared numbers are different '
                        'quantities: per-part is adaptation on one part, shared '
                        'is one SEED-adapted denoiser applied to all. Report '
                        'both, never merge them into one mean.')
    a = p.parse_args(argv)

    if a.shared and not a.tag:
        raise SystemExit('[ftfeat] --shared needs --tag: the shared checkpoint '
                         'directory is emotion_seed_shared_<tag>.')

    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    lc.set_dataset(a.dataset)
    MODS = lc.load_libeer_modules()
    dmod, pre = MODS[1], MODS[-1]
    injector = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED)
    cls_ops = _classical_ops()
    splits = json.loads((HERE / 'corpus' / a.dataset / 'splits.json').read_text())

    total = 0
    for sp in a.parts:
        meta = splits[str(sp)]
        s, sb = meta['session'], meta['subject']
        trials = lc.read_subject_trials(s, sb, dmod)
        for t in meta['test_trials']:
            raw256 = lc.resample_to_256(trials[t])
            nwin_clean = lc.load_feature(('clean',), s, sb, t).shape[0]
            # Full cross product over whatever the caller asked for.  Each
            # learned checkpoint is trained against exactly one noise type and
            # each classical operator is noise-agnostic, so in both cases every
            # (denoiser, noise) combination is a legal pair -- and this is the
            # same rule eval_downstream_pilot.py already applies on the readout
            # side (its own DEN_PAIRS constant is unused there).
            #
            # This replaced a hardcoded [EEGDnet|CT_DCENet] x [EOG, EMG] list.
            # That list silently capped the materialisation at 6 of the 12
            # (noise, snr) cells, so a caller asking for all four noises would
            # get a 6-cell family and the pooled A1 verdict -- which is defined
            # on the whole noise x SNR family, with ceiling and bar recomputed
            # on the same cells -- would answer a different question.
            for den, noise in [(d, n) for d in a.denoisers
                               for n in a.noise_types]:
                # One naming rule, shared with eval_downstream_pilot.py and
                # finetune_featpres.py:  cond_tag = p{p} for the base fine-tune
                # and p{p}_{tag} for a tagged variant, task =
                # emotion_{dataset}_{cond_tag}.
                #
                # The shared arm keeps the same rule but swaps the part for the
                # literal "shared", so its cache lands beside the per-part one
                # and can never collide with it: a part tag is always p<digits>.
                #
                # The dataset prefix is not decoration: --dataset seediv names a
                # different checkpoint directory (finetune_shared.py:147 and
                # finetune_featpres.py:144 already build it this way), so
                # hardcoding 'seed' here would resolve a SEED-IV arm to a SEED
                # checkpoint and silently report the wrong denoiser's numbers.
                # For --dataset seed this is character-for-character the string
                # it replaced, so every existing feature tag and checkpoint path
                # is unchanged -- verified by re-reading a cached tag below.
                cond_tag = (f'shared_{a.tag}' if a.shared else
                            f'p{sp}' + (f'_{a.tag}' if a.tag else ''))
                task = f'emotion_{a.dataset}_{cond_tag}'
                for snr in a.snr:
                    cond = ('denoised_ft', cond_tag, den, noise, float(snr))
                    feature_ready = lc.feature_exists(cond, s, sb, t)
                    window_ready = (not a.emit_windows or
                                    lc.window_exists(cond, s, sb, t))
                    if feature_ready and window_ready:
                        continue
                    seed = _trial_seed(s, sb, t, ('noisy', noise, float(snr)))
                    field = injector.inject_dB(raw256[None], noise,
                                               snr_db=[0.0], seed=seed)['noise'][0]
                    noisy = raw256 + field * 10.0 ** (-0.05 * float(snr))
                    if den in cls_ops:
                        # A classical operator is defined on the whole trial, not
                        # on 512-pt windows: it has no receptive field, so there
                        # is no window boundary to respect and no reason to pay
                        # the overlap-add.  Applying it to the full trial also
                        # keeps it bit-identical to the operator
                        # classical_denoise_a2.py scored for A2, which is the
                        # whole point of having these arms.
                        denoised = np.asarray(cls_ops[den](noisy),
                                              dtype=np.float64)
                    else:
                        denoised = denoise_overlap_add(
                            noisy[None], den, noise, task, True, a.device,
                            trial_batch_size=DENOISE_BS,
                            window_batch=(WINDOW_BATCH if not a.no_batch
                                          else 0))[0]
                        clear_cache()
                    denoised200 = lc.resample_to_200(denoised)
                    assert denoised200.shape[-1] == trials[t].shape[1], \
                        (denoised200.shape, trials[t].shape)
                    if not feature_ready:
                        feat = lc.extract_de_lds(denoised200, pre)
                        assert feat.shape[0] == nwin_clean, \
                            (feat.shape, nwin_clean)
                        lc.save_feature(feat, cond, s, sb, t)
                    if a.emit_windows and not window_ready:
                        windows = lc.raw_windows(denoised200)
                        assert windows.shape[0] == nwin_clean, \
                            (windows.shape, nwin_clean)
                        lc.save_window(windows, cond, s, sb, t,
                                       dtype='float32')
                    total += 1
        print(f'[ftfeat] part {sp} (s{s} sb{sb}) ft features done', flush=True)
    lc.write_manifest()
    if a.emit_windows:
        lc.write_window_manifest()
    print(f'[ftfeat] DONE added={total} cache={lc.FEATURE_ROOT} '
          f'window_cache={lc.WINDOW_ROOT if a.emit_windows else "-"}',
          flush=True)


if __name__ == '__main__':
    main()
