# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""SegSNR with and without the peak matching some SEGAN-lineage evaluation scripts add.

Before SegSNR, those scripts (TSTNN ``eval_composite.py:123-126``, MetricGAN-OKD
``metric_helper.py:62-65``, ClearerVoice SpeechScore ``helper.py:22-25``) remove the DC
of both signals and scale the processed one to the clean signal's peak; Loizou's and
CMGAN's SegSNR do neither. They match in place, and MetricGAN-OKD computes PESQ after
SegSNR on the modified arrays, so wideband PESQ is also computed on the matched pair
for every ``--pesq-every``-th file (PESQ aligns levels, so it should not change).

Rows are added to ``--out`` (default ``results/ssnr_peak.csv``) under ``--system``.

Usage::

    python scripts/ssnr_peak.py --system mp-senet clean_dir enhanced_dir --noisy-dir noisy_dir
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import SR, C, cut, pairs


def peak_matched(ref: np.ndarray, deg: np.ndarray):
    ref = ref - ref.mean()
    deg = deg - deg.mean()
    return ref, deg * (np.max(np.abs(ref)) / np.max(np.abs(deg)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True)
    ap.add_argument("clean_dir")
    ap.add_argument("processed_dir")
    ap.add_argument("--noisy-dir", help="noisy test files, for the nominal SNR of each file")
    ap.add_argument("--pesq-every", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/ssnr_peak.csv"))
    args = ap.parse_args(argv)

    rows = []
    for i, (name, snr, clean, deg) in enumerate(pairs(args.clean_dir, args.processed_dir, args.noisy_dir)):
        ref, d = cut(clean, deg)
        r_pk, d_pk = peak_matched(ref, d)
        row = {"file": name, "snr": snr, "system": args.system,
               "ssnr": float(np.mean(C.segmental_snr(ref, d, SR))),
               "ssnr_dc": float(np.mean(C.segmental_snr(ref - ref.mean(), d - d.mean(), SR))),
               "ssnr_peak": float(np.mean(C.segmental_snr(r_pk, d_pk, SR))),
               "peak_gain_db": float(20 * np.log10(np.max(np.abs(r_pk)) / np.max(np.abs(d - d.mean()))))}
        if i % args.pesq_every == 0:
            row["pesq_wb_plain"] = C.pesq_wb(ref, d, SR)
            row["pesq_wb_peak"] = C.pesq_wb(r_pk, d_pk, SR)
        rows.append(row)
    new = pd.DataFrame(rows)
    if args.out.exists():
        old = pd.read_csv(args.out)
        new_all = pd.concat([old[old["system"] != args.system], new], ignore_index=True)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        new_all = new
    new_all.to_csv(args.out, index=False, lineterminator="\n")
    d_pesq = new["pesq_wb_peak"] - new["pesq_wb_plain"]
    print(f"{args.system}: SSNR {new.ssnr.mean():.3f}, DC removed {new.ssnr_dc.mean():.3f}, "
          f"peak-matched {new.ssnr_peak.mean():.3f} (gain {new.peak_gain_db.mean():+.2f} dB); "
          f"PESQ change on the matched pair: max |.| {d_pesq.abs().max():.4f}")


if __name__ == "__main__":
    main()
