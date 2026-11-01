#!/usr/bin/env python3
"""TSception (raw-waveform) bench entry point for the emotion denoising grid.

Why this file exists
--------------------
DGCNN / GCBNet read DE-LDS features, i.e. every 1 s window is already
compressed to 62x5 log band powers.  A denoiser changes the *whole waveform*,
and that change is mostly invisible to a 5-number summary.  TSception takes the
raw 62xT waveform, so it is the decoder that can see what denoising actually
did.  Bringing it into the grid is what makes the waveform-level claim testable.

Provenance
----------
The `TSception` class and `generate_TS_channel_order` below are a verbatim copy
of github_reference/LibEER/LibEER/models/TSception.py (class at L21, function at
L84).  Vendoring rather than importing is the convention this repo already uses
for paper models -- see emotion_libeer/paper_models/DGCNN.py -- and it is
required here anyway: `models/__init__.py` imports torch_geometric (via
RGNN_official), which is not installed, so the package cannot be imported at
all.  load_wave_models() loads this file with run_baseline.load_module_file,
which sidesteps the package __init__.

Only the imports the model class actually uses are kept (the LibEER original
also pulls tqdm / yaml / utils.store / utils.metric, which are needed by its
_Training helpers and its __main__, neither of which is vendored).  The class
body is byte-for-byte the source.

Reference
---------
Y. Ding et al., "TSception: Capturing Temporal Dynamics and Spatial Asymmetry
From EEG for Emotion Recognition", IEEE Trans. Affective Computing 14(3), 2023.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from data_utils.constants.seed import SEED_CHANNEL_NAME


# ===========================================================================
# Verbatim from github_reference/LibEER/LibEER/models/TSception.py:21-81
# ===========================================================================

class TSception(nn.Module):
    def conv_block(self, in_chan, out_chan, kernel, step, pool):
        return nn.Sequential(
            nn.Conv2d(in_channels=in_chan, out_channels=out_chan,
                      kernel_size=kernel, stride=step),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(1, pool), stride=(1, pool)))

    def __init__(self, num_electrodes, num_datapoints, num_classes, inception_window=None, num_T=15, num_S=15, hidden=32, dropout_rate=0.5):
        # input_size: 1 x EEG channel x datapoint
        super(TSception, self).__init__()
        if num_electrodes == 62:
            # seed
            num_electrodes = 54
        elif num_electrodes == 32:
            num_electrodes = 28
        if inception_window is not None:
            self.inception_window = inception_window
        else:
            self.inception_window = [0.5, 0.25, 0.125]
        self.pool = 8
        # by setting the convolutional kernel being (1,lenght) and the strids being 1 we can use conv2d to
        # achieve the 1d convolution operation
        self.Tception1 = self.conv_block(1, num_T, (1, int(self.inception_window[0] * num_datapoints)), 1, self.pool)
        self.Tception2 = self.conv_block(1, num_T, (1, int(self.inception_window[1] * num_datapoints)), 1, self.pool)
        self.Tception3 = self.conv_block(1, num_T, (1, int(self.inception_window[2] * num_datapoints)), 1, self.pool)

        self.Sception1 = self.conv_block(num_T, num_S, (int(num_electrodes), 1), 1, int(self.pool*0.25))
        self.Sception2 = self.conv_block(num_T, num_S, (int(num_electrodes * 0.5), 1), (int(num_electrodes * 0.5), 1),
                                         int(self.pool*0.25))
        self.fusion_layer = self.conv_block(num_S, num_S, (3, 1), 1, 4)
        self.BN_t = nn.BatchNorm2d(num_T)
        self.BN_s = nn.BatchNorm2d(num_S)
        self.BN_fusion = nn.BatchNorm2d(num_S)

        self.fc = nn.Sequential(
            nn.Linear(num_S, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        y = self.Tception1(x)
        out = y
        y = self.Tception2(x)
        out = torch.cat((out, y), dim=-1)
        y = self.Tception3(x)
        out = torch.cat((out, y), dim=-1)
        out = self.BN_t(out)
        z = self.Sception1(out)
        out_ = z
        z = self.Sception2(out)
        out_ = torch.cat((out_, z), dim=2)
        out = self.BN_s(out_)
        out = self.fusion_layer(out)
        out = self.BN_fusion(out)
        out = torch.squeeze(torch.mean(out, dim=-1), dim=-1)
        out = self.fc(out)
        return out


# ===========================================================================
# Verbatim from github_reference/LibEER/LibEER/models/TSception.py:84-116
# ===========================================================================

def generate_TS_channel_order(original_order: list):
    """
        This function will generate the channel order for TSception
        Parameters
        ----------
        original_order: list of the channel names

        Returns
        -------
        TS: list of channel names which is for TSception
        """
    chan_name, chan_num, chan_final = [], [], []
    for channel in original_order:
        chan_name_len = len(channel)
        k = 0
        for s in [*channel[:]]:
            if s.isdigit():
                k += 1
        if k != 0:
            chan_name.append(channel[:chan_name_len - k])
            chan_num.append(int(channel[chan_name_len - k:]))
            chan_final.append(channel)
    chan_pair = []
    for ch, id in enumerate(chan_num):
        if id % 2 == 0:
            chan_pair.append(chan_name[ch] + str(id - 1))
        else:
            chan_pair.append(chan_name[ch] + str(id + 1))
    chan_no_duplicate = []
    [chan_no_duplicate.extend([f, chan_pair[i]]) for i, f in enumerate(chan_final) if f not in chan_no_duplicate]
    chans = chan_no_duplicate[0::2] + chan_no_duplicate[1::2]
    indexes = [original_order.index(c) for c in chans]
    return np.array(indexes)


# ===========================================================================
# Bench entry point
# ===========================================================================

# The SEED 62 -> 54 permutation, derived -- never written down as a constant in
# the code path.  generate_TS_channel_order takes the 8 midline channels out
# (FPZ FZ FCZ CZ CPZ PZ POZ OZ) and orders the remaining 54 left-hemisphere
# first, then right, so that Sception2's (27,1) stride-(27,1) kernel splits the
# two hemispheres.  As a literal, it is:
#   [0, 3, 5, 6, 7, 8, 14, 15, 16, 17, 23, 24, 25, 26, 32, 33, 34, 35, 41, 42,
#    43, 44, 50, 51, 52, 57, 58, 2, 4, 13, 12, 11, 10, 22, 21, 20, 19, 31, 30,
#    29, 28, 40, 39, 38, 37, 49, 48, 47, 46, 56, 55, 54, 61, 60]
# The test in tests/test_wave_models.py asserts both this literal and the
# recomputation from the pristine LibEER file, so a change on the LibEER side
# shows up as a test failure rather than as a silent drift in every number.
#
# NOTE: generate_TS_channel_order calls `original_order.index(c)`, so it needs a
# list -- a numpy array would raise.  SEED_CHANNEL_NAME is already a list.
SEED_CHANNEL_INDEX = generate_TS_channel_order(list(SEED_CHANNEL_NAME))
assert SEED_CHANNEL_INDEX.shape == (54,), SEED_CHANNEL_INDEX.shape


class TSceptionPermuted(nn.Module):
    """Bench entry point: LibEER's SEED 62->54 permutation, then the model.

    The permutation lives here rather than in the runner on purpose.  The runner
    builds tensors in several disjoint places (run_artifact_split._train_round,
    _eval_cond, _make_eval_loader), and a runner-side permutation would have to
    be applied in each of them; a single one that gets forgotten is a silent
    channel-order bug.  Keeping it in forward() also preserves the
    `model_cls(channels, feature_dim, num_classes)` contract that _clf_setup
    relies on, so the runner stays classifier-agnostic.

    Input:  (B, 62, T) float32, channels in the SEED .mat order (i.e. the order
            of SEED_CHANNEL_NAME and of the DE feature's channel axis).
    Output: (B, num_classes).
    """

    # Read by run_artifact_split._clf_setup to pick the data source and to
    # record the protocol in the manifest.
    INPUT_KIND = 'raw'
    WINDOW_SAMPLES = 200      # 1 s at 200 Hz, the recompute domain
    PACK = 1                  # no window packing; TSception handles 200 samples
    CHANNEL_ORDER = 'tsception_seed_54'

    def __init__(self, num_electrodes=62, num_datapoints=200, num_classes=3,
                 inception_window=None):
        super().__init__()
        if num_electrodes != 62:
            raise ValueError(
                'the SEED 62->54 permutation is defined for 62 channels only '
                f'(got {num_electrodes}); see generate_TS_channel_order')
        # num_datapoints is the per-window length, i.e. WINDOW_SAMPLES (PACK=1
        # here, so it also equals the model input's time axis; DeepConvNet's
        # PACK=2 is where those two diverge, and its constructor guards it).
        if int(num_datapoints) != self.WINDOW_SAMPLES:
            raise ValueError(
                f'TSceptionBench reads {self.WINDOW_SAMPLES}-sample windows; '
                f'got num_datapoints={num_datapoints}')
        # inception_window=None -> the LibEER default [0.5, 0.25, 0.125], which
        # is what TSception_train.py:118 hands to seed / seediv.  The
        # [0.25, 0.125, 0.0625] HCI variant at L116 is NOT used here: at
        # num_datapoints=200 it would give kernels 50/25/12.
        self.net = TSception(num_electrodes, num_datapoints, num_classes,
                             inception_window=inception_window)
        # persistent=False: the buffer follows .to(device) but stays out of
        # state_dict(), so training.py's checkpoint reload is unaffected.
        self.register_buffer(
            'channel_index',
            torch.as_tensor(SEED_CHANNEL_INDEX, dtype=torch.long),
            persistent=False)

    def forward(self, x):
        # x: (B, 62, T).  The assert is what makes a double permutation loud:
        # feeding an already-permuted 54-channel tensor would otherwise index
        # 54 rows with indices up to 61 and fail deep inside self.fc with a
        # shape error that reads like a batch/label bug, not a channel bug.
        if x.dim() != 3 or x.shape[1] != 62:
            raise ValueError(
                'TSceptionPermuted expects the unpermuted 62-channel SEED '
                f'order (B, 62, T); got {tuple(x.shape)}')
        return self.net(x.index_select(1, self.channel_index))
