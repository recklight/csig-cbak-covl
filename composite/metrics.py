# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Composite quality measures (Hu & Loizou, 2008): CSIG, CBAK, COVL, and SegSNR.

Written from the published definitions and vectorized over frames:

* LLR: log-likelihood ratio of LPC models (order 16 at 16 kHz, 10 below 10 kHz);
* WSS: Klatt's (1982) weighted spectral slope over 25 critical bands (Kmax 20,
  Klocmax 1), normalized by the sum of the weights;
* SegSNR: segmental SNR, each frame clipped to [-10, 35] dB;
* all on 30-ms Hann frames with a 7.5-ms hop; LLR and WSS average the best 95 % of
  the frames; the PESQ term is wideband MOS-LQO (ITU-T P.862.2); each composite is
  clipped to [1, 5] per file:

  CSIG = 3.093 - 1.029 LLR + 0.603 PESQ - 0.009 WSS
  CBAK = 1.634 + 0.478 PESQ - 0.007 WSS + 0.063 SegSNR
  COVL = 1.594 + 0.805 PESQ - 0.512 LLR - 0.007 WSS

Frame counts, the Hann window ``0.5 (1 - cos(2 pi n / (N + 1)))``, and the peak
search follow Loizou's ``composite.m`` as the common VB-DMD evaluation script carries
it (CMGAN's ``compute_metrics.py``).

Input scale. The functions take audio as floating point in [-1, 1), as soundfile,
librosa, and torchaudio return it. ``composite.m`` reads files with ``wavread``,
which also returns [-1, 1), and its WSS does not rescale. CMGAN's port reads 16-bit
integers and divides every WSS frame by 32768 instead, so it divides twice when it is
given float arrays. ``scale="intended"`` (the default) gives the values of
``composite.m`` and of the port on 16-bit input; ``scale="legacy-float"`` reproduces
the port called on float arrays, for comparison only.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

#: fraction of frames (the best ones) that LLR and WSS average over
ALPHA = 0.95
#: the extra division of the port's WSS on float input
INT16 = 32768.0
SCALES = ("intended", "legacy-float")
_EPS = np.spacing(1)

#: Klatt's critical bands: center frequencies and bandwidths (Hz)
CENTERS = np.array([50.0, 120.0, 190.0, 260.0, 330.0, 400.0, 470.0, 540.0, 617.372, 703.378,
                    798.717, 904.128, 1020.38, 1148.30, 1288.72, 1442.54, 1610.70, 1794.16,
                    1993.93, 2211.08, 2446.71, 2701.97, 2978.04, 3276.17, 3597.63])
_BAND = np.array([70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 77.3724, 86.0056, 95.3398,
                  105.411, 116.256, 127.914, 140.423, 153.823, 168.154, 183.457, 199.776,
                  217.153, 235.631, 255.255, 276.072, 298.126, 321.465, 346.136])


def _setup(sr: int):
    win = int(round(30 * sr / 1000))
    return win, win // 4, 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, win + 1) / (win + 1)))


def _frames(x: np.ndarray, win: int, hop: int, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, win)[::hop][:n]


def _n_frames(length: int, win: int, hop: int) -> int:
    return int(length / hop - win / hop)


def _check_scale(scale: str) -> None:
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, not {scale!r}")


def segmental_snr(ref: np.ndarray, deg: np.ndarray, sr: int) -> np.ndarray:
    """Per-frame segmental SNR (dB), clipped to [-10, 35]."""
    win, hop, w = _setup(sr)
    n = _n_frames(len(ref), win, hop)
    c, p = _frames(ref, win, hop, n) * w, _frames(deg, win, hop, n) * w
    sig, noise = (c ** 2).sum(1), ((c - p) ** 2).sum(1)
    return np.clip(10 * np.log10(sig / (noise + _EPS) + _EPS), -10.0, 35.0)


def _lpc(frames: np.ndarray, order: int):
    """Autocorrelation lags ``(n, order + 1)`` and LPC polynomials ``[1, -a]``."""
    n, length = frames.shape
    r = np.stack([(frames[:, :length - k] * frames[:, k:]).sum(1) for k in range(order + 1)], 1)
    a = np.zeros((n, order))
    e = r[:, 0].copy()
    for i in range(order):
        acc = (a[:, :i] * r[:, i:0:-1]).sum(1) if i else 0.0
        k = (r[:, i + 1] - acc) / e
        prev = a[:, :i].copy()
        a[:, i] = k
        if i:
            a[:, :i] = prev - k[:, None] * prev[:, ::-1]
        e = (1 - k * k) * e
    return r, np.concatenate([np.ones((n, 1)), -a], 1)


def llr(ref: np.ndarray, deg: np.ndarray, sr: int) -> np.ndarray:
    """Per-frame log-likelihood ratio of the degraded LPC model under the clean one."""
    win, hop, w = _setup(sr)
    order = 10 if sr < 10000 else 16
    n = int((len(ref) - win) / hop)
    r_c, a_c = _lpc(_frames(ref, win, hop, n) * w, order)
    _, a_p = _lpc(_frames(deg, win, hop, n) * w, order)
    lag = np.abs(np.arange(order + 1)[:, None] - np.arange(order + 1)[None, :])
    toe = r_c[:, lag]                                       # (n, order+1, order+1)
    num = np.einsum("ni,nij,nj->n", a_p, toe, a_p)
    den = np.einsum("ni,nij,nj->n", a_c, toe, a_c)
    return np.log(num / den)


def critical_filters(sr: int, half: int) -> np.ndarray:
    """The 25 Gaussian critical-band filters on the first *half* FFT bins."""
    top = sr / 2
    j = np.arange(half)
    f0, bw = CENTERS / top * half, _BAND / top * half
    filt = np.exp(-11 * ((j[None, :] - np.floor(f0)[:, None]) / bw[:, None]) ** 2
                  + (np.log(_BAND[0]) - np.log(_BAND))[:, None])
    return np.where(filt > math.exp(-30.0 / (2.0 * 2.303)), filt, 0.0)


def band_energy(x: np.ndarray, sr: int) -> np.ndarray:
    """Critical-band energies ``(frames, 25)`` as WSS forms them, before the 1e-10 floor."""
    win, hop, w = _setup(sr)
    n = _n_frames(len(x), win, hop)
    n_fft = int(2 ** np.ceil(np.log2(2 * win)))
    spec = np.abs(np.fft.fft(_frames(x, win, hop, n) * w, n_fft, axis=1)) ** 2
    return spec[:, :n_fft // 2] @ critical_filters(sr, n_fft // 2).T


def _peaks(energy: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Energy of the spectral peak each band's slope points to (composite.m's search).

    A rising slope searches right until the slope stops rising, a falling one left
    until it rises; the reference then reads the band one short of the stopping point
    on the right (``n - 1``) and one past it on the left (``n + 1``), which is kept so
    that the values match the reference.
    """
    nb = slope.shape[1]
    up = slope > 0
    stop_r = np.full(slope.shape, nb)                       # first j >= i with slope <= 0
    stop_l = np.full(slope.shape, -1)                       # last j <= i with slope > 0
    nxt = np.full(slope.shape[0], nb)
    for i in range(nb - 1, -1, -1):
        nxt = np.where(~up[:, i], i, nxt)
        stop_r[:, i] = nxt
    prv = np.full(slope.shape[0], -1)
    for i in range(nb):
        prv = np.where(up[:, i], i, prv)
        stop_l[:, i] = prv
    idx = np.where(up, np.minimum(stop_r, nb) - 1, stop_l + 1)
    return np.take_along_axis(energy, idx, 1)


def wss(ref: np.ndarray, deg: np.ndarray, sr: int, scale: str = "intended") -> np.ndarray:
    """Per-frame weighted spectral slope distance.

    *scale* ``"legacy-float"`` divides the samples by 32768 first, which is what the
    CMGAN port does to float arrays.
    """
    _check_scale(scale)
    if scale == "legacy-float":
        ref, deg = ref / INT16, deg / INT16
    out = [10 * np.log10(np.maximum(band_energy(x, sr), 1e-10)) for x in (ref, deg)]
    e_c, e_p = out
    s_c, s_p = np.diff(e_c, axis=1), np.diff(e_p, axis=1)
    pk_c, pk_p = _peaks(e_c, s_c), _peaks(e_p, s_p)
    nb = s_c.shape[1]
    w_c = 20.0 / (20.0 + e_c.max(1, keepdims=True) - e_c[:, :nb]) * \
        (1.0 / (1.0 + pk_c - e_c[:, :nb]))
    w_p = 20.0 / (20.0 + e_p.max(1, keepdims=True) - e_p[:, :nb]) * \
        (1.0 / (1.0 + pk_p - e_p[:, :nb]))
    weight = (w_c + w_p) / 2
    return (weight * (s_c - s_p) ** 2).sum(1) / weight.sum(1)


def best_mean(values: np.ndarray) -> float:
    """Mean of the best (smallest) 95 % of the frame values."""
    v = np.sort(values)
    return float(np.mean(v[:round(len(v) * ALPHA)]))


def pesq_wb(ref: np.ndarray, deg: np.ndarray, sr: int) -> float:
    """Wideband PESQ (P.862.2 MOS-LQO) from the ``pesq`` package (ITU-T reference code)."""
    from pesq import pesq
    return float(pesq(sr, ref, deg, "wb"))


def composites(pesq: float, llr_: float, wss_: float, ssnr: float, clip: bool = True):
    """CSIG, CBAK, COVL from the four terms (Eqs. of Hu & Loizou, 2008)."""
    c = (3.093 - 1.029 * llr_ + 0.603 * pesq - 0.009 * wss_,
         1.634 + 0.478 * pesq - 0.007 * wss_ + 0.063 * ssnr,
         1.594 + 0.805 * pesq - 0.512 * llr_ - 0.007 * wss_)
    return tuple(np.clip(v, 1.0, 5.0) for v in c) if clip else c


def composite(ref: np.ndarray, deg: np.ndarray, sr: int, pesq: Optional[float] = None,
              scale: str = "intended") -> Dict[str, float]:
    """``{csig, cbak, covl, ssnr, llr, wss, pesq}`` of one pair of float signals in [-1, 1).

    *pesq* (wideband MOS-LQO) is computed when not given. Unequal lengths are cut to
    the shorter one, with a tiny offset as in the reference script. Composites are
    clipped to [1, 5]; NaN stays NaN.
    """
    _check_scale(scale)
    ref = np.asarray(ref, dtype=np.float64)
    deg = np.asarray(deg, dtype=np.float64)
    if len(ref) != len(deg):
        m = min(len(ref), len(deg))
        ref, deg = ref[:m] + _EPS, deg[:m] + _EPS
    if pesq is None:
        pesq = pesq_wb(ref, deg, sr)
    w = best_mean(wss(ref, deg, sr, scale))
    l = best_mean(llr(ref, deg, sr))
    s = float(np.mean(segmental_snr(ref, deg, sr)))
    csig, cbak, covl = (float(v) for v in composites(pesq, l, w, s))
    return {"csig": csig, "cbak": cbak, "covl": covl, "ssnr": s, "llr": l, "wss": w, "pesq": float(pesq)}
