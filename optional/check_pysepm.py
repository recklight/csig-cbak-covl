# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Score a folder of processed files with pysepm and compare with the unmodified port.

This file contains no pysepm code. pysepm (https://github.com/schmiph2/pysepm) is
licensed under GPL-3.0; install or download it yourself. The results in this repository
used commit 7ef88aff2c (``pysepm/qualityMeasures.py``, git blob 726714c1). ``--pysepm``
names the folder that holds the ``pysepm`` package; its files are loaded unchanged, with
two compatibility steps taken here: a bare ``pysepm`` package object, so that
``reverberationMeasures`` (which needs SRMRpy) is never imported, and the ``np.NaN``
alias, removed in NumPy 2 but still used by pysepm's ``pesq``.

pysepm's WSS does not rescale the samples, so on float arrays it should equal the port
at the intended scale (the float arrays x 32768). Rows are added to ``--out`` (default
``results/pysepm_check.csv``) under ``--system``; with ``--port-csv`` (default
``results/original_port.csv``) the largest differences from the port are printed.

Usage::

    python optional/check_pysepm.py --pysepm path/to/pysepm --system mp-senet clean_dir enhanced_dir
"""
from __future__ import annotations

import argparse
import importlib
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
_Q = {}


def load_pysepm(folder):
    if folder not in _Q:
        if not hasattr(np, "NaN"):
            np.NaN = np.nan                                # removed in NumPy 2; pysepm still uses it
        pkg = types.ModuleType("pysepm")
        pkg.__path__ = [str(Path(folder) / "pysepm")]
        sys.modules["pysepm"] = pkg
        _Q[folder] = importlib.import_module("pysepm.qualityMeasures")
    return _Q[folder]


def _read(path):
    x, sr = sf.read(str(path), dtype="float32")
    if sr != SR or x.ndim != 1:
        raise SystemExit(f"{path}: need 16-kHz mono audio, found {sr} Hz, shape {x.shape}")
    return x.astype(np.float64)


def score(name, folder, clean_dir, processed_dir, system):
    Q = load_pysepm(folder)
    ref, d = _read(Path(clean_dir) / name), _read(Path(processed_dir) / name)
    m = min(len(ref), len(d))
    ref, d = ref[:m], d[:m]
    csig, cbak, covl = Q.composite(ref, d, SR)
    return {"file": name, "system": system, "ps_csig": csig, "ps_cbak": cbak, "ps_covl": covl,
            "ps_wss": Q.wss(ref, d, SR), "ps_llr": Q.llr(ref, d, SR, used_for_composite=True),
            "ps_ssnr": Q.SNRseg(ref, d, SR), "ps_pesq": Q.pesq(ref, d, SR)[1]}


def compare(ps, port_csv: Path):
    port = pd.read_csv(port_csv)
    m = ps.merge(port, on=["file", "system"])
    if not len(m):
        print(f"no rows of {port_csv} match")
        return
    rows = {}
    for s, g in m.groupby("system", sort=False):
        r = {"files": len(g)}
        for k in ("csig", "cbak", "covl", "wss", "pesq"):
            r[f"max|ps-int| {k}"] = float(np.max(np.abs(g[f"ps_{k}"] - g[f"{k}_int"])))
        for k in ("csig", "cbak", "covl"):
            r[f"float-ps {k}"] = float(np.mean(g[f"{k}_float"] - g[f"ps_{k}"]))
        rows[s] = r
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}" if abs(v) >= 1e-3 or v == 0 else f"{v:.1e}")
    print(pd.DataFrame(rows).T.to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pysepm", required=True, help="folder that contains the pysepm package")
    ap.add_argument("--system", required=True)
    ap.add_argument("clean_dir")
    ap.add_argument("processed_dir")
    ap.add_argument("--out", type=Path, default=Path("results/pysepm_check.csv"))
    ap.add_argument("--port-csv", type=Path, default=Path("results/original_port.csv"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    names = sorted(p.name for p in Path(args.processed_dir).glob("*.wav"))[:args.limit]
    fn = partial(score, folder=args.pysepm, clean_dir=args.clean_dir, processed_dir=args.processed_dir,
                 system=args.system)
    with ProcessPoolExecutor(args.jobs) as ex:
        new = pd.DataFrame(list(ex.map(fn, names, chunksize=8)))
    if args.out.exists():
        old = pd.read_csv(args.out)
        new_all = pd.concat([old[old["system"] != args.system], new], ignore_index=True)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        new_all = new
    new_all.to_csv(args.out, index=False, lineterminator="\n")
    if args.port_csv.exists():
        compare(new, args.port_csv)


if __name__ == "__main__":
    main()
