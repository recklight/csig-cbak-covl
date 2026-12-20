# MIT License
#
# Copyright (c) 2023 Yexin Lu
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Modifications Copyright (c) 2026 Fu-Kai Chuang, under the same MIT License
# (changes listed below and in NOTICE).
"""MP-SENet generator for inference with the authors' VoiceBank+DEMAND checkpoint.

Lu, Ai & Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of
Magnitude and Phase Spectra", Interspeech 2023, and "Explicit Estimation of Magnitude
and Phase Spectra in Parallel for High-Quality Speech Enhancement", Neural Networks
189 (2025).

Adapted from https://github.com/yxlu-0102/MP-SENet (``models/model.py``,
``models/transformer.py``, ``utils.py``). Module names and layouts are kept, so the
authors' checkpoint ``best_ckpt/g_best_vb`` loads as it is. Changes:

* only the generator, the STFT helpers, and inference are kept (no discriminator,
  losses, training, or the conformer variant);
* ``nn.MultiheadAttention`` and the GRU take ``batch_first`` and ``rnn_batch_first``
  arguments. The upstream code builds both without ``batch_first`` but feeds them
  ``(batch * F, T, C)``, so its "time" transformer runs across frequency and its
  "frequency" transformer across time; the published checkpoints need that (False,
  the default here);
* attention runs with ``need_weights=False`` (same output, no T x T weight matrix
  kept, which CPU inference on long utterances needs);
* :func:`load_generator` reads the checkpoint with ``weights_only=True``, so no
  pickled code runs;
* :class:`Enhancer` scales the input to unit RMS and the output back, as the authors'
  ``inference.py`` does, and gives ``istft`` the input length.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: the published configuration (``config.json``)
HPARAMS = {"dense_channel": 64, "num_tsblocks": 4, "n_fft": 400, "hop_size": 100,
           "win_size": 400, "compress_factor": 0.3, "beta": 2.0}


def mag_pha_stft(y: torch.Tensor, n_fft: int = 400, hop_size: int = 100, win_size: int = 400,
                 compress_factor: float = 0.3, center: bool = True):
    """``(compressed magnitude, phase, compressed complex)`` of waveforms ``(B, N)``,
    each ``(B, F, T)`` (the complex one ``(B, F, T, 2)``), with the upstream epsilons."""
    window = torch.hann_window(win_size, device=y.device)
    spec = torch.view_as_real(torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size,
                                         window=window, center=center, pad_mode="reflect",
                                         normalized=False, return_complex=True))
    mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    mag = torch.pow(mag, compress_factor)
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com


def mag_pha_istft(mag: torch.Tensor, pha: torch.Tensor, n_fft: int = 400, hop_size: int = 100,
                  win_size: int = 400, compress_factor: float = 0.3, center: bool = True,
                  length: Optional[int] = None) -> torch.Tensor:
    """Waveforms from a compressed magnitude and a phase (inverse of :func:`mag_pha_stft`)."""
    mag = torch.pow(mag, 1.0 / compress_factor)
    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    window = torch.hann_window(win_size, device=com.device)
    return torch.istft(com, n_fft, hop_length=hop_size, win_length=win_size, window=window,
                       center=center, length=length)


class LearnableSigmoid2d(nn.Module):
    def __init__(self, in_features: int, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features, 1))

    def forward(self, x):
        return self.beta * torch.sigmoid(self.slope * x)


class SPConvTranspose2d(nn.Module):
    """Sub-pixel upsampling along frequency by *r*."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size, r: int = 1):
        super().__init__()
        self.pad1 = nn.ConstantPad2d((1, 1, 0, 0), value=0.0)
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels, out_channels * r, kernel_size=kernel_size, stride=(1, 1))
        self.r = r

    def forward(self, x):
        out = self.conv(self.pad1(x))
        b, c, h, w = out.shape
        out = out.view((b, self.r, c // self.r, h, w)).permute(0, 2, 3, 4, 1)
        return out.contiguous().view((b, c // self.r, h, -1))


class DenseBlock(nn.Module):
    """Densely connected, time-dilated (1, 2, 4, 8) 2-D convolutions."""

    def __init__(self, channels: int, kernel_size=(2, 3), depth: int = 4):
        super().__init__()
        self.depth = depth
        self.dense_block = nn.ModuleList([])
        for i in range(depth):
            dil = 2 ** i
            self.dense_block.append(nn.Sequential(
                nn.ConstantPad2d((1, 1, dil, 0), value=0.0),
                nn.Conv2d(channels * (i + 1), channels, kernel_size, dilation=(dil, 1)),
                nn.InstanceNorm2d(channels, affine=True),
                nn.PReLU(channels)))

    def forward(self, x):
        skip = x
        for layer in self.dense_block:
            x = layer(skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class DenseEncoder(nn.Module):
    def __init__(self, channels: int, in_channel: int):
        super().__init__()
        self.dense_conv_1 = nn.Sequential(
            nn.Conv2d(in_channel, channels, (1, 1)),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels))
        self.dense_block = DenseBlock(channels, depth=4)
        self.dense_conv_2 = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 3), (1, 2), padding=(0, 1)),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels))

    def forward(self, x):                                   # [B, 2, T, F]
        return self.dense_conv_2(self.dense_block(self.dense_conv_1(x)))   # [B, C, T, F//2+1]


class MaskDecoder(nn.Module):
    def __init__(self, channels: int, n_fft: int, beta: float, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(channels, depth=4)
        self.mask_conv = nn.Sequential(
            SPConvTranspose2d(channels, channels, (1, 3), 2),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
            nn.Conv2d(channels, out_channel, (1, 2)))
        self.lsigmoid = LearnableSigmoid2d(n_fft // 2 + 1, beta=beta)

    def forward(self, x):
        x = self.mask_conv(self.dense_block(x))
        return self.lsigmoid(x.permute(0, 3, 2, 1).squeeze(-1))   # [B, F, T]


class PhaseDecoder(nn.Module):
    def __init__(self, channels: int, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(channels, depth=4)
        self.phase_conv = nn.Sequential(
            SPConvTranspose2d(channels, channels, (1, 3), 2),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels))
        self.phase_conv_r = nn.Conv2d(channels, out_channel, (1, 2))
        self.phase_conv_i = nn.Conv2d(channels, out_channel, (1, 2))

    def forward(self, x):
        x = self.phase_conv(self.dense_block(x))
        x = torch.atan2(self.phase_conv_i(x), self.phase_conv_r(x))
        return x.permute(0, 3, 2, 1).squeeze(-1)            # [B, F, T]


class FFN(nn.Module):
    def __init__(self, d_model: int, bidirectional: bool = True, dropout: float = 0.0,
                 batch_first: bool = False):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model * 2, 1, bidirectional=bidirectional,
                          batch_first=batch_first)
        self.linear = nn.Linear(d_model * 2 * (2 if bidirectional else 1), d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        return self.linear(self.dropout(F.leaky_relu(x)))


class TransformerBlock(nn.Module):
    """Pre-norm attention + bidirectional-GRU feed-forward, as upstream."""

    def __init__(self, d_model: int, n_heads: int, bidirectional: bool = True,
                 dropout: float = 0.0, batch_first: bool = False, rnn_batch_first: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                               batch_first=batch_first)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, bidirectional=bidirectional, batch_first=rnn_batch_first)
        self.dropout2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x):
        xt = self.norm1(x)
        xt, _ = self.attention(xt, xt, xt, need_weights=False)
        x = x + self.dropout1(xt)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return self.norm3(x)


class TSTransformerBlock(nn.Module):
    def __init__(self, channels: int, batch_first: bool = False, rnn_batch_first: bool = False):
        super().__init__()
        self.time_transformer = TransformerBlock(channels, 4, batch_first=batch_first,
                                                 rnn_batch_first=rnn_batch_first)
        self.freq_transformer = TransformerBlock(channels, 4, batch_first=batch_first,
                                                 rnn_batch_first=rnn_batch_first)

    def forward(self, x):
        b, c, t, f = x.size()
        x = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
        x = self.time_transformer(x) + x
        x = x.view(b, f, t, c).permute(0, 2, 1, 3).contiguous().view(b * t, f, c)
        x = self.freq_transformer(x) + x
        return x.view(b, t, f, c).permute(0, 3, 1, 2)


class MPNet(nn.Module):
    """The MP-SENet generator: noisy (compressed magnitude, phase) -> denoised
    ``(magnitude, phase, complex)``, each ``(B, F, T)``."""

    def __init__(self, dense_channel: int = 64, num_tsblocks: int = 4, n_fft: int = 400,
                 beta: float = 2.0, batch_first: bool = False, rnn_batch_first: bool = False,
                 **_ignored):
        super().__init__()
        self.num_tscblocks = num_tsblocks
        self.dense_encoder = DenseEncoder(dense_channel, in_channel=2)
        self.TSTransformer = nn.ModuleList(
            [TSTransformerBlock(dense_channel, batch_first, rnn_batch_first) for _ in range(num_tsblocks)])
        self.mask_decoder = MaskDecoder(dense_channel, n_fft, beta, out_channel=1)
        self.phase_decoder = PhaseDecoder(dense_channel, out_channel=1)

    def forward(self, noisy_amp, noisy_pha):
        x = torch.stack((noisy_amp, noisy_pha), dim=-1).permute(0, 3, 2, 1)   # [B, 2, T, F]
        x = self.dense_encoder(x)
        for block in self.TSTransformer:
            x = block(x)
        amp = noisy_amp * self.mask_decoder(x)
        pha = self.phase_decoder(x)
        com = torch.stack((amp * torch.cos(pha), amp * torch.sin(pha)), dim=-1)
        return amp, pha, com


def load_generator(path, device=None) -> MPNet:
    """The generator of an upstream checkpoint (``{'generator': state_dict}``), in eval mode."""
    state = torch.load(path, map_location="cpu", weights_only=True)["generator"]
    model = MPNet(**HPARAMS)
    model.load_state_dict(state)
    return model.to(device or "cpu").eval()


class Enhancer:
    """Noisy waveform -> enhanced waveform with the authors' checkpoint."""

    def __init__(self, path, device: Optional[torch.device] = None):
        self.device = device or torch.device("cpu")
        self.model = load_generator(path, self.device)

    @torch.no_grad()
    def __call__(self, noisy: np.ndarray) -> np.ndarray:
        h = HPARAMS
        y = torch.as_tensor(np.asarray(noisy, dtype=np.float32), device=self.device)
        norm = torch.sqrt(len(y) / torch.sum(y ** 2))
        mag, pha, _ = mag_pha_stft((y * norm)[None], h["n_fft"], h["hop_size"], h["win_size"],
                                   h["compress_factor"])
        amp_g, pha_g, _ = self.model(mag, pha)
        out = mag_pha_istft(amp_g, pha_g, h["n_fft"], h["hop_size"], h["win_size"],
                            h["compress_factor"], length=len(y))
        return (out[0] / norm).cpu().numpy().astype(np.float64)
