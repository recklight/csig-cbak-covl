# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Resample a folder of VB-DMD WAV files from 48 to 16 kHz, as the paper's scores were made.

Each file is read with ``librosa.load(path, sr=16000)`` (librosa's default resampler) and
written as 32-bit float WAV with the same name.

Usage::

    python scripts/resample_vbd.py clean_testset_wav clean_testset_wav_16k
    python scripts/resample_vbd.py noisy_testset_wav noisy_testset_wav_16k
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--sr", type=int, default=16000)
    args = ap.parse_args(argv)
    files = sorted(Path(args.src).glob("*.wav"))
    if not files:
        sys.exit(f"no .wav files in {args.src}")
    out = Path(args.dst)
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files, 1):
        y, sr = librosa.load(str(f), sr=args.sr, mono=True)
        sf.write(str(out / f.name), np.asarray(y, np.float32), sr, subtype="FLOAT")
        print(f"\r{i}/{len(files)}", end="", file=sys.stderr)
    print(file=sys.stderr)


if __name__ == "__main__":
    main()
