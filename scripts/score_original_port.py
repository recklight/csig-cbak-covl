# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Score a folder of processed files with the unmodified CMGAN port, called both ways.

Needs only an unmodified copy of CMGAN's ``src/tools/compute_metrics.py`` (commit
39946005d9 of https://github.com/ruizhecao96/CMGAN; imported from ``--port``, not
included here) and its own dependencies (numpy, scipy, pesq, pystoi), with pandas and
soundfile. Nothing else in this repository is imported. For each file it reads the
16-kHz clean and processed WAV files as floating point and calls the original
``compute_metrics``

* ``float``: on the float arrays in [-1, 1), as the CMGAN and MP-SENet evaluation
  scripts call it (``path=0``);
* ``int``: on the same arrays multiplied by 32768, the scale its WSS was written for.
  On 16-bit files this equals ``path=1`` exactly (see ``--pcm16``).

The port's ``wss`` is also called directly (mean of the best 95 % of frames, as in
``compute_metrics``), so the WSS columns of Table I come from the original code too.
Rows are added to ``--out`` under the name ``--system`` (rows of that system already
there are replaced), which gives the layout of ``results/original_port.csv``.

``--pcm16`` scores 16-bit PCM files three ways instead: ``path=1`` (the port reads the
files with scipy), ``path=0`` on soundfile's floats, and ``path=0`` on those floats x
32768 (``results/original_port_pcm16.csv``). ``--write-pcm16 DIR`` stores the clean and
processed signals as 16-bit files under ``DIR/clean`` and ``DIR/<system>`` for that use.

Usage::

    python scripts/score_original_port.py --port path/to/cmgan/src/tools \\
        --system mp-senet clean_dir enhanced_dir [--out results/original_port.csv]
    python scripts/score_original_port.py --port ... --pcm16 --system mp-senet \\
        pcm16/clean pcm16/mp-senet [--out results/original_port_pcm16.csv]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
INT16 = 32768.0
KEYS = ("pesq", "csig", "cbak", "covl", "ssnr", "stoi")
_U = {}


def port(folder):
    if folder not in _U:
        spec = importlib.util.spec_from_file_location("compute_metrics", Path(folder) / "compute_metrics.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _U[folder] = module
    return _U[folder]


def _wss(U, x, y):
    if len(x) != len(y):                                # as compute_metrics
        m = min(len(x), len(y))
        x, y = x[:m] + np.spacing(1), y[:m] + np.spacing(1)
    d = np.sort(U.wss(x, y, SR))
    return float(np.mean(d[:round(np.size(d) * 0.95)]))


def _read(path):
    x, sr = sf.read(str(path), dtype="float32")
    if sr != SR or x.ndim != 1:
        raise SystemExit(f"{path}: need 16-kHz mono audio, found {sr} Hz, shape {x.shape}")
    return x.astype(np.float64)


def _write(path: Path, x):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), x, SR, subtype="PCM_16")


def score(name, folder, clean_dir, processed_dir, system, pcm16_dir):
    """Both calls of compute_metrics on the float arrays and on the arrays x 32768."""
    U = port(folder)
    clean, deg = _read(Path(clean_dir) / name), _read(Path(processed_dir) / name)
    if pcm16_dir:
        _write(Path(pcm16_dir) / "clean" / name, clean)
        _write(Path(pcm16_dir) / system / name, deg)
    row = {"file": name, "system": system}
    for tag, s in (("float", 1.0), ("int", INT16)):
        row.update({f"{k}_{tag}": float(v)
                    for k, v in zip(KEYS, U.compute_metrics(clean * s, deg * s, SR, 0))})
        row[f"wss_{tag}"] = _wss(U, clean * s, deg * s)
    return row


def score_pcm16(name, folder, clean_dir, processed_dir, system):
    """path=1 on the 16-bit files, path=0 on soundfile's floats, and on those floats x 32768."""
    U = port(folder)
    clean, deg = str(Path(clean_dir) / name), str(Path(processed_dir) / name)
    for f in (clean, deg):
        info = sf.info(f)
        if info.subtype != "PCM_16" or info.samplerate != SR:
            raise SystemExit(f"{f}: need 16-kHz PCM_16 WAV, found {info.samplerate} Hz {info.subtype}")
    x, _ = sf.read(clean)
    y, _ = sf.read(deg)
    row = {"file": name, "system": system}
    for tag, args in (("path1", (clean, deg, SR, 1)), ("path0", (x, y, SR, 0)),
                      ("path0x", (x * INT16, y * INT16, SR, 0))):
        row.update({f"{k}_{tag}": float(v) for k, v in zip(KEYS, U.compute_metrics(*args))})
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", required=True, help="folder that contains CMGAN's compute_metrics.py")
    ap.add_argument("--system", required=True, help="name of the condition in the output")
    ap.add_argument("clean_dir")
    ap.add_argument("processed_dir", help="files named like those in clean_dir")
    ap.add_argument("--out", type=Path, help="CSV to update (default results/original_port.csv, "
                                             "or results/original_port_pcm16.csv with --pcm16)")
    ap.add_argument("--pcm16", action="store_true", help="score 16-bit files in the three call modes")
    ap.add_argument("--write-pcm16", metavar="DIR", help="also store 16-bit copies of the inputs here")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, help="score only the first N files")
    args = ap.parse_args(argv)
    out = args.out or Path("results") / ("original_port_pcm16.csv" if args.pcm16 else "original_port.csv")

    names = sorted(p.name for p in Path(args.processed_dir).glob("*.wav"))[:args.limit]
    if not names:
        sys.exit(f"no .wav files in {args.processed_dir}")
    if args.pcm16:
        fn = partial(score_pcm16, folder=args.port, clean_dir=args.clean_dir,
                     processed_dir=args.processed_dir, system=args.system)
    else:
        fn = partial(score, folder=args.port, clean_dir=args.clean_dir, processed_dir=args.processed_dir,
                     system=args.system, pcm16_dir=args.write_pcm16)
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(fn, names, chunksize=4))
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        new_all = pd.concat([old[old["system"] != args.system], new], ignore_index=True)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        new_all = new
    new_all.to_csv(out, index=False, lineterminator="\n")

    if args.pcm16:
        same = np.all([new[f"{k}_path1"].values == new[f"{k}_path0x"].values for k in KEYS], axis=0)
        print(f"{args.system}: {len(new)} files; path=1 == path=0 x 32768 on all six outputs: {same.mean():.1%}")
        for k in ("csig", "cbak", "covl"):
            print(f"  {k.upper()}: path=1 {new[f'{k}_path1'].mean():.3f}, path=0 {new[f'{k}_path0'].mean():.3f}")
    else:
        print(f"{args.system}: {len(new)} files")
        for k in ("wss", "csig", "cbak", "covl"):
            print(f"  {k.upper()}: x 32768 {new[f'{k}_int'].mean():.3f}, float {new[f'{k}_float'].mean():.3f}")


if __name__ == "__main__":
    main()
