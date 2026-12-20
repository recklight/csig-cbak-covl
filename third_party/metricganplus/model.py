# Copyright 2026 Fu-Kai Chuang
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License in LICENSE in this folder, or at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from SpeechBrain (https://github.com/speechbrain/speechbrain), Apache License
# 2.0, and its model speechbrain/metricgan-plus-voicebank (revision a196ce26b3; model
# card license: apache-2.0). Changes (Apache License 2.0, Section 4(b)):
# - the generator of the model's hyperparams.yaml (SpeechBrain's EnhancementGenerator)
#   is rewritten in plain PyTorch with its parameter names, so enhance_model.ckpt loads;
# - the steps of SpeechBrain's SpectralMaskEnhancement interface are rewritten with
#   torch.stft and torch.istft (512-point Hamming window, hop 256), log1p magnitude
#   features, and the noisy phase;
# - two inference modes: a mask floor of 0.05 without output normalization, as
#   SpeechBrain's training recipe evaluates the model, and no floor with the output peak
#   normalized to 1, as the public interface returns it.
"""MetricGAN+ (Fu et al., Interspeech 2021) for inference with SpeechBrain's checkpoint.

512-point Hamming STFT, hop 256, log1p magnitude, a 2-layer BLSTM, 400 -> 300 -> 257
linear layers, a learnable sigmoid (x 1.2) mask, and the noisy phase.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class _MGGenerator(nn.Module):
    """SpeechBrain's ``EnhancementGenerator`` with its parameter names."""

    def __init__(self):
        super().__init__()
        self.blstm = nn.Module()
        self.blstm.rnn = nn.LSTM(257, 200, num_layers=2, bidirectional=True, batch_first=True)
        self.linear1 = nn.Linear(400, 300)
        self.linear2 = nn.Linear(300, 257)
        self.Learnable_sigmoid = nn.Module()
        self.Learnable_sigmoid.slope = nn.Parameter(torch.ones(257))
        self.activation = nn.LeakyReLU(0.3)

    def forward(self, x):
        out, _ = self.blstm.rnn(x)
        out = self.linear2(self.activation(self.linear1(out)))
        return 1.2 * torch.sigmoid(self.Learnable_sigmoid.slope * out)


class MetricGANPlus:
    """Noisy waveform -> enhanced waveform.

    ``min_mask=0.05, peak_normalise=False``: SpeechBrain's training recipe;
    ``min_mask=0.0, peak_normalise=True``: SpeechBrain's public interface.
    """
    N_FFT, HOP = 512, 256

    def __init__(self, path: Path, min_mask=0.05, peak_normalise=False):
        self.model = _MGGenerator()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval()
        self.window = torch.hamming_window(self.N_FFT)
        self.min_mask, self.peak = min_mask, peak_normalise

    def _stft(self, x):                                   # (1, T, F, 2) as SpeechBrain's STFT
        s = torch.stft(x, self.N_FFT, self.HOP, self.N_FFT, self.window, center=True,
                       pad_mode="constant", normalized=False, onesided=True, return_complex=True)
        return torch.view_as_real(s).transpose(2, 1)

    @torch.no_grad()
    def __call__(self, noisy: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(noisy, np.float32))[None]
        st = self._stft(x)
        feats = torch.log1p((st.pow(2).sum(-1) + 1e-14).pow(0.5))
        mask = self.model(feats)
        if self.min_mask:
            mask = mask.clamp(min=self.min_mask)
        mag = torch.expm1(mask * feats)
        phase = torch.atan2(st[..., 1], st[..., 0])
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase)).transpose(1, 2)
        y = torch.istft(spec, self.N_FFT, self.HOP, self.N_FFT, self.window, center=True,
                        onesided=True, length=x.shape[1])
        if self.peak:
            y = y / (y.abs().max(dim=1, keepdim=True)[0] + 1e-14)
        return y[0].numpy()
