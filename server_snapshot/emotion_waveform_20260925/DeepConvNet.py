#!/usr/bin/env python3
"""DeepConvNet (raw-waveform) bench entry point for the emotion denoising grid.

Why this file exists
--------------------
DGCNN / GCBNet read DE-LDS features, i.e. every 1 s window is already
compressed to 62x5 log band powers.  A denoiser changes the *whole waveform*,
and that change is mostly invisible to a 5-number summary.  DeepConvNet takes
the raw 62xT waveform, so it is a decoder that can see what denoising did to
the signal rather than to a summary of it.

Provenance
----------
The block below this header is a VERBATIM copy of
classifiers/external/deepconvnet.py lines 24-160: Conv2dWithConstraint,
LinearWithConstraint, and the DeepConvNet architecture.  That file is
self-contained and documents its own source as the TSception baselines
implementation (Schirrmeister et al., 2017, "Deep learning with convolutional
neural networks for EEG decoding and visualization", Human Brain Mapping).

NOT vendored -- deliberately, because these belong to a different pipeline and
would be wrong here:

  * DeepConvNetClassifier (the BaseClassifier wrapper): its fit() train loop,
    its patience/min_delta early stopping, its best_state deepcopy, its own
    optim.Adam / batch_size / predict.  The grid runner owns training end to
    end (training.train with best-val checkpointing on metric_choose); a second
    training loop inside the model would be dead code that silently disagrees
    with the protocol.
  * nn.CrossEntropyLoss(weight=class_weight_tensor(...)): class weighting is
    not part of the LibEER benchmark protocol.
  * `from classifiers.models import BaseClassifier, class_weight_tensor`: pulls
    an unrelated package into the benchmark import graph.  Dropping it is also
    what lets this file load via run_baseline.load_module_file.

One trap in the vendored block, left in place because "verbatim" is the point:
the DeepConvNet docstring says "Four middle blocks" but __init__ zips
[25,50,100,200] with [50,100,200], i.e. THREE.  The code is authoritative; the
comment is off by one.  This matters for the wrapper below, because the block
count is what sets the minimum usable input length.

Reference
---------
R. T. Schirrmeister et al., Human Brain Mapping 38(11), 2017.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ==============================================================================
# Vendored verbatim from classifiers/external/deepconvnet.py:24-160
# ==============================================================================

class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d with max-norm weight constraint applied on every forward pass.

    After each forward, weights are renormalised so that the L2 norm of each
    filter (across dim=0) does not exceed ``max_norm``.
    """

    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)


class LinearWithConstraint(nn.Linear):
    """Linear with max-norm weight constraint applied on every forward pass.

    After each forward, weights are renormalised so that the L2 norm of each
    output unit (across dim=0) does not exceed ``max_norm``.
    """

    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(LinearWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(LinearWithConstraint, self).forward(x)


# ==============================================================================
# DeepConvNet Architecture  (Schirrmeister et al., 2017)
# ==============================================================================

class DeepConvNet(nn.Module):
    """Deep Convolutional Network for EEG decoding.

    Architecture
    ------------
    * First block: temporal conv (1,5) -> spatial conv (C,1) -> BN -> ELU
                   -> MaxPool (1,3)
    * Four middle blocks: each [Dropout -> Conv(1,5) -> BN -> ELU -> MaxPool(1,3)]
      with filter progression 25 -> 50 -> 100 -> 200.
    * Last block: Conv(1, T') projecting to n_classes.

    Input shape  : (B, 1, nChan, nTime)
    Output shape : (B, nClass)  -- raw logits
    """

    # ------------------------------------------------------------------
    # Block builders
    # ------------------------------------------------------------------
    def convBlock(self, inF, outF, dropoutP, kernalSize, *args, **kwargs):
        return nn.Sequential(
            nn.Dropout(p=dropoutP),
            Conv2dWithConstraint(inF, outF, kernalSize, bias=False,
                                 max_norm=2, *args, **kwargs),
            nn.BatchNorm2d(outF),
            nn.ELU(),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
        )

    def firstBlock(self, outF, dropoutP, kernalSize, nChan, *args, **kwargs):
        return nn.Sequential(
            Conv2dWithConstraint(1, outF, kernalSize, padding=0,
                                 max_norm=2, *args, **kwargs),
            Conv2dWithConstraint(25, 25, (nChan, 1), padding=0,
                                 bias=False, max_norm=2),
            nn.BatchNorm2d(outF),
            nn.ELU(),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
        )

    def lastBlock(self, inF, outF, kernalSize, *args, **kwargs):
        return nn.Sequential(
            Conv2dWithConstraint(inF, outF, kernalSize,
                                 max_norm=0.5, *args, **kwargs))

    # ------------------------------------------------------------------
    # Output-size calculator
    # ------------------------------------------------------------------
    def calculateOutSize(self, model, nChan, nTime):
        """Feed a dummy tensor through *model* and return spatial dims."""
        data = torch.rand(1, 1, nChan, nTime)
        model.eval()
        with torch.no_grad():
            out = model(data).shape
        return out[2:]  # (H, W) after convs

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------
    def __init__(self, nChan, nTime, nClass=2, dropoutP=0.25,
                 *args, **kwargs):
        super(DeepConvNet, self).__init__()

        # Kernel (1, 5): the original paper uses (1, 10), but (1, 5) gives
        # slightly better accuracy for shorter segments (<4 s) with a smaller
        # model footprint.
        kernalSize = (1, 5)
        nFilt_FirstLayer = 25
        nFiltLaterLayer = [25, 50, 100, 200]

        firstLayer = self.firstBlock(nFilt_FirstLayer, dropoutP,
                                     kernalSize, nChan)
        middleLayers = nn.Sequential(*[
            self.convBlock(inF, outF, dropoutP, kernalSize)
            for inF, outF in zip(nFiltLaterLayer, nFiltLaterLayer[1:])
        ])

        self.allButLastLayers = nn.Sequential(firstLayer, middleLayers)

        self.fSize = self.calculateOutSize(self.allButLastLayers,
                                           nChan, nTime)
        self.lastLayer = self.lastBlock(nFiltLaterLayer[-1], nClass,
                                        (1, self.fSize[1]))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, x):
        # x: (B, 1, C, T)
        x = self.allButLastLayers(x)
        x = self.lastLayer(x)
        x = torch.squeeze(x, 3)   # remove H dim (size 1)
        x = torch.squeeze(x, 2)   # remove W dim after last conv
        return x                  # (B, nClass)


# ==============================================================================
# Bench entry point
# ==============================================================================

class DeepConvNetBench(nn.Module):
    """Bench entry point: packs adjacent 1 s windows, then DeepConvNet.

    Why packing is mandatory
    ------------------------
    The vendored architecture collapses the time axis to zero at T=200.  Its
    firstBlock is one (1,5) conv (T -> T-4) then a (1,3)/3 maxpool
    (L -> floor((L-3)/3)+1), and each of the three middle blocks repeats that
    pair.  For T=200 the chain is

        200 -> 196 -> 65 -> 61 -> 20 -> 16 -> 5 -> 1 -> 0

    and the last conv, whose kernel height is the collapsed width, then raises
    `RuntimeError: Given input size: (200x1x1). Calculated output size:
    (200x1x0)`.  Scanning T = 200..299 gives [241, 242, ...] -- i.e. the real
    floor is T >= 241, about 1.21 s at 200 Hz.  This is the architecture being
    faithful to its own receptive field, not a bug: Schirrmeister's own protocol
    uses 4 s segments.

    PACK=2 (400 samples, 2 s) rather than 4:
      * clears the 241 floor with margin;
      * 2 s is exactly the denoiser's native window (512 points at 256 Hz), so
        the classifier's receptive field lines up with the operation under
        study;
      * training data is only 2x scarcer than the DE arm's, versus 4x at
        PACK=4.  That scarcity is the one confound that could make a null
        result mean "less data" instead of "waveform input does not help";
      * the vendored file documents its own kernel choice (1,5) instead of the
        paper's (1,10) as being tuned "for shorter segments (<4 s)".

    PACK is a module-level constant recorded in every manifest, so PACK=4 (the
    original 4 s protocol) stays available as a one-constant ablation.

    Determinism trap -- do not "optimise" this away
    ----------------------------------------------
    DeepConvNet.calculateOutSize runs a dummy `torch.rand(1, 1, nChan, nTime)`
    through the model, which ADVANCES THE GLOBAL TORCH RNG.  The runner calls
    uu.setup_seed(geom['seed']) immediately before model construction, so the
    stream is deterministic as long as construction always consumes the same
    amount of randomness -- which it does.  Replacing the dummy forward with an
    analytic output-size formula would change that consumption and silently
    change every DeepConvNet number in the benchmark.
    """

    INPUT_KIND = 'raw'
    WINDOW_SAMPLES = 200      # 1 s at 200 Hz, the recompute domain
    PACK = 2                  # adjacent 1 s windows concatenated on the time axis
    MIN_TIME = 241            # measured architectural floor; T=200 crashes
    CHANNEL_ORDER = 'identity'

    def __init__(self, num_electrodes=62, num_datapoints=200, num_classes=3,
                 dropoutP=0.25):
        super().__init__()
        t_in = int(num_datapoints) * self.PACK
        # num_datapoints is the PER-WINDOW length, i.e. the runner's
        # `model_cls(channels, WINDOW_SAMPLES, n_classes)` -- NOT the length of
        # the tensor the model is called with, which is PACK times longer.  The
        # two are easy to conflate, and conflating them does not raise here: it
        # computes fSize at the wrong length, builds a lastLayer whose kernel is
        # fitted to that length, and dies much later inside forward with
        # "Kernel size can't be greater than actual input size".  Reject it up
        # front instead.
        if t_in // self.PACK != self.WINDOW_SAMPLES:
            raise ValueError(
                f'DeepConvNetBench packs {self.PACK} windows of '
                f'{self.WINDOW_SAMPLES} samples, so the model input\'s time axis '
                f'is {self.WINDOW_SAMPLES * self.PACK} and the constructor takes '
                f'one window ({self.WINDOW_SAMPLES}); got {num_datapoints}.')
        if t_in < self.MIN_TIME:
            raise ValueError(
                f'DeepConvNet needs >= {self.MIN_TIME} time samples, got {t_in} '
                f'({num_datapoints} x pack={self.PACK}).  Its (1,5) conv + '
                f'(1,3)/3 pool chain collapses the time axis to 0 below that.')
        self.net = DeepConvNet(int(num_electrodes), t_in, int(num_classes),
                               dropoutP)
        # calculateOutSize leaves the model in eval(); restore the train default
        # for the blocks that training actually trains.
        self.net.allButLastLayers.train()

    def forward(self, x):
        # x: (B, 62, 200 * PACK) float32 uV.  The vendored forward expects
        # (B, 1, C, T); the unsqueeze is the same trick TSception.forward uses.
        if x.dim() != 3 or x.shape[1] != 62:
            raise ValueError(
                f'DeepConvNetBench expects (B, 62, T); got {tuple(x.shape)}')
        return self.net(x.unsqueeze(1))
