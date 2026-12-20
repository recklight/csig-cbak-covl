# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""WSS at both scales after a gain on both signals, or on the processed signal only (Fig. 2).

Takes every ``--every``-th file (sorted by name; 103 of the 824 test files at the
default 8) and applies gains of -40 to +6 dB, either to the reference and the processed
signal (``mode = both``) or to the processed signal only (``mode = deg``). Rows are
added to ``--out`` (default ``results/gain.csv``) under ``--system``.

Usage::

    python scripts/gain_sweep.py --system noisy clean_dir noisy_dir --noisy-dir noisy_dir
    python scripts/gain_sweep.py --system mp-senet clean_dir enhanced_dir --noisy-dir noisy_dir
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import measure, pairs

GAINS_DB = (-40, -30, -20, -12, -6, 0, 6)
KEEP = ("wss_ok", "wss_bug", "ssnr", "floor_ref_bug", "floor_deg_bug", "level_ref", "level_deg")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True)
    ap.add_argument("clean_dir")
    ap.add_argument("processed_dir")
    ap.add_argument("--noisy-dir", help="noisy test files, for the nominal SNR of each file")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/gain.csv"))
    args = ap.parse_args(argv)

    rows = []
    for name, snr, clean, deg in pairs(args.clean_dir, args.processed_dir, args.noisy_dir, args.every):
        clean, deg = clean.astype(np.float32), deg.astype(np.float32)     # gains applied in float32
        for mode in ("both", "deg"):
            for g in GAINS_DB:
                a = 10 ** (g / 20)
                m = measure(clean * a if mode == "both" else clean, deg * a)
                rows.append({"file": name, "snr": snr, "system": args.system, "mode": mode,
                             "gain_db": g, **{k: m[k] for k in KEEP}})
    new = pd.DataFrame(rows)
    if args.out.exists():
        old = pd.read_csv(args.out)
        new_all = pd.concat([old[old["system"] != args.system], new], ignore_index=True)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        new_all = new
    new_all.to_csv(args.out, index=False, lineterminator="\n")
    print(new.groupby(["mode", "gain_db"])[["wss_ok", "wss_bug"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
