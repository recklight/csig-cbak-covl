# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Per-file terms and composites at both scales with this repository's implementation.

For each processed file it computes wideband PESQ (``pesq`` package), WSS at the
intended scale (``wss_ok``) and as the port gives it on float arrays (``wss_bug``),
LLR, SegSNR, the share of critical-band energies at the 1e-10 floor, the signal levels,
and CSIG / CBAK / COVL from either WSS. With ``--noisy-dir`` (the noisy test files) each
file also gets the nominal test SNR (2.5, 7.5, 12.5, or 17.5 dB) closest to its
whole-file power SNR; Table I's breakdown by SNR and ``scripts/tables.py`` use it.

Rows are added to ``--out`` (default ``results/per_file.csv``) under ``--system``;
rows of that system already there are replaced.

Usage::

    python scripts/score_dirs.py --system mp-senet clean_dir enhanced_dir --noisy-dir noisy_dir
    python scripts/score_dirs.py --system noisy clean_dir noisy_dir --noisy-dir noisy_dir
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from _common import SR, C, cut, measure, nominal_snr, read, speaker


def score(name, clean_dir, processed_dir, noisy_dir, system):
    clean, deg = read(Path(clean_dir) / name), read(Path(processed_dir) / name)
    snr = nominal_snr(clean, read(Path(noisy_dir) / name)) if noisy_dir else float("nan")
    ref, d = cut(clean, deg)
    m = measure(ref, d)
    row = {"file": name, "speaker": speaker(name), "snr": snr, "system": system,
           "pesq_wb": C.pesq_wb(ref, d, SR), **m}
    for tag in ("ok", "bug"):
        row[f"csig_{tag}"], row[f"cbak_{tag}"], row[f"covl_{tag}"] = (
            float(v) for v in C.composites(row["pesq_wb"], m["llr"], m[f"wss_{tag}"], m["ssnr"]))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True, help="name of the condition in the output")
    ap.add_argument("clean_dir")
    ap.add_argument("processed_dir", help="files named like those in clean_dir")
    ap.add_argument("--noisy-dir", help="noisy test files, for the nominal SNR of each file")
    ap.add_argument("--out", type=Path, default=Path("results/per_file.csv"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, help="score only the first N files")
    args = ap.parse_args(argv)

    names = sorted(p.name for p in Path(args.processed_dir).glob("*.wav"))[:args.limit]
    if not names:
        raise SystemExit(f"no .wav files in {args.processed_dir}")
    fn = partial(score, clean_dir=args.clean_dir, processed_dir=args.processed_dir,
                 noisy_dir=args.noisy_dir, system=args.system)
    with ProcessPoolExecutor(args.jobs) as ex:
        new = pd.DataFrame(list(ex.map(fn, names, chunksize=4)))
    if args.out.exists():
        old = pd.read_csv(args.out)
        new_all = pd.concat([old[old["system"] != args.system], new], ignore_index=True)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        new_all = new
    new_all.to_csv(args.out, index=False, lineterminator="\n")
    print(f"{args.system}: {len(new)} files; means "
          + " ".join(f"{c} {new[c].mean():.4f}" for c in
                     ("pesq_wb", "wss_ok", "wss_bug", "csig_ok", "csig_bug", "cbak_ok", "cbak_bug",
                      "covl_ok", "covl_bug")))


if __name__ == "__main__":
    main()
