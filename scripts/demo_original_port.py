# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Show the WSS scale error with the unmodified CMGAN ``compute_metrics.py`` only.

Every pair of 16-bit WAV files is scored twice with the original function:

* ``path=1``: the function reads the files itself with ``scipy.io.wavfile.read``
  (16-bit integers), the case its WSS was written for;
* ``path=0``: the same files are read with ``soundfile`` as floating point in
  [-1, 1), as the CMGAN and MP-SENet evaluation scripts do.

Both calls see the same samples, so any difference comes from how the function is
called. PESQ, LLR, SegSNR, and STOI do not depend on the scale; WSS does.

Requirements: numpy, scipy, soundfile, pesq, and an unmodified copy of
``src/tools/compute_metrics.py`` from https://github.com/ruizhecao96/CMGAN (this
script imports it from ``--port``; it is not included here). No other code is used.

Usage::

    python scripts/demo_original_port.py --port path/to/cmgan/src/tools clean_dir enhanced_dir

``clean_dir`` and ``enhanced_dir`` hold 16-kHz, 16-bit PCM WAV files with the same
names (for example the VoiceBank+DEMAND test set and the noisy files, or the
outputs of MP-SENet's ``inference.py``, which writes 16-bit files).
"""
import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

KEYS = ("pesq", "csig", "cbak", "covl", "ssnr", "stoi")


def load_port(folder):
    spec = importlib.util.spec_from_file_location("compute_metrics", Path(folder) / "compute_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", required=True, help="folder that contains CMGAN's compute_metrics.py")
    ap.add_argument("clean_dir")
    ap.add_argument("enhanced_dir")
    ap.add_argument("--limit", type=int, help="score only the first N files")
    ap.add_argument("--csv", help="write per-file scores to this file")
    args = ap.parse_args(argv)
    compute_metrics = load_port(args.port)

    names = sorted(p.name for p in Path(args.enhanced_dir).glob("*.wav"))[:args.limit]
    rows = []
    for i, name in enumerate(names, 1):
        clean, enhanced = Path(args.clean_dir) / name, Path(args.enhanced_dir) / name
        for f in (clean, enhanced):
            info = sf.info(str(f))
            if info.subtype != "PCM_16" or info.samplerate != 16000:
                sys.exit(f"{f}: need 16-kHz PCM_16 WAV, found {info.samplerate} Hz {info.subtype}")
        files = compute_metrics(str(clean), str(enhanced), 16000, 1)
        x, _ = sf.read(str(clean))          # float64 in [-1, 1)
        y, _ = sf.read(str(enhanced))
        arrays = compute_metrics(x, y, 16000, 0)
        row = {"file": name}
        row.update({f"{k}_path1": float(v) for k, v in zip(KEYS, files)})
        row.update({f"{k}_path0": float(v) for k, v in zip(KEYS, arrays)})
        rows.append(row)
        print(f"\r{i}/{len(names)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    print(f"{len(rows)} files; means")
    print(f"{'':8s}{'path=1 (int16)':>16s}{'path=0 (float)':>16s}{'float - int16':>16s}")
    for k in KEYS:
        a = np.mean([r[f'{k}_path1'] for r in rows])
        b = np.mean([r[f'{k}_path0'] for r in rows])
        print(f"{k.upper():8s}{a:16.4f}{b:16.4f}{b - a:+16.4f}")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
