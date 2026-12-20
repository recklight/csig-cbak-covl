# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Shared helpers of the scripts: file pairing, nominal SNR, and the per-file terms."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from composite import metrics as C  # noqa: E402

SR = 16000
INT16 = C.INT16
#: mixing SNRs of the VoiceBank+DEMAND test set (dB)
TEST_SNRS = (2.5, 7.5, 12.5, 17.5)


def read(path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    if sr != SR or x.ndim != 1:
        raise SystemExit(f"{path}: need 16-kHz mono audio, found {sr} Hz, shape {x.shape}")
    return x.astype(np.float64)


def nominal_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """The test-set mixing SNR closest to the whole-file power SNR of a noisy file."""
    noise = noisy - clean
    snr = 10 * math.log10(np.mean(clean ** 2) / np.mean(noise ** 2))
    return min(TEST_SNRS, key=lambda s: abs(s - snr))


def speaker(name: str) -> str:
    return name.split("_")[0]                               # VoiceBank names: p232_001.wav


def pairs(clean_dir, processed_dir, noisy_dir=None, every: int = 1,
          limit: Optional[int] = None) -> Iterator[Tuple[str, float, np.ndarray, np.ndarray]]:
    """``(name, nominal SNR or NaN, clean, processed)`` for the processed files, sorted by name."""
    names = sorted(p.name for p in Path(processed_dir).glob("*.wav"))[::every][:limit]
    if not names:
        raise SystemExit(f"no .wav files in {processed_dir}")
    for name in names:
        clean = read(Path(clean_dir) / name)
        snr = nominal_snr(clean, read(Path(noisy_dir) / name)) if noisy_dir else float("nan")
        yield name, snr, clean, read(Path(processed_dir) / name)


def cut(ref, deg):
    if len(ref) != len(deg):                                # as composite()
        m = min(len(ref), len(deg))
        ref, deg = ref[:m] + C._EPS, deg[:m] + C._EPS
    return ref, deg


def _rms_db(x) -> float:
    return float(10 * np.log10(np.mean(x ** 2) + 1e-20))


def measure(ref: np.ndarray, deg: np.ndarray) -> dict:
    """WSS at both scales, LLR, SegSNR, the share of band energies at the floor, levels.

    ``_ok`` is the intended scale; ``_bug`` the port called on float arrays. The floor is
    1e-10 on the intended scale and 1e-10 x 32768^2 in float-scale energy with float input.
    """
    ref, deg = cut(np.asarray(ref, np.float64), np.asarray(deg, np.float64))
    floor = 1e-10 * INT16 ** 2
    e_ref, e_deg = C.band_energy(ref, SR), C.band_energy(deg, SR)
    return {
        "wss_ok": C.best_mean(C.wss(ref, deg, SR)),
        "wss_bug": C.best_mean(C.wss(ref, deg, SR, scale="legacy-float")),
        "llr": C.best_mean(C.llr(ref, deg, SR)),
        "ssnr": float(np.mean(C.segmental_snr(ref, deg, SR))),
        "floor_ref_ok": float(np.mean(e_ref < 1e-10)), "floor_deg_ok": float(np.mean(e_deg < 1e-10)),
        "floor_ref_bug": float(np.mean(e_ref < floor)), "floor_deg_bug": float(np.mean(e_deg < floor)),
        "level_ref": _rms_db(ref), "level_deg": _rms_db(deg),
    }
