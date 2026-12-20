# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Scale-invariance test for the terms of the composite measures.

Multiplies the reference and the processed signal by the same constant c and
reports how much each term changes relative to c = 1. A term defined on relative
levels (PESQ, which aligns levels internally; LLR; SegSNR; STOI) does not change.
A term whose value changes depends on the sample scale and needs a stated input
scale, which its callers must then use. Applied to the CMGAN port, PESQ, LLR, and
STOI do not change, SegSNR changes only at c = 2^-15 through an absolute epsilon,
and WSS changes over the whole range. The test finds such terms; it does not tell
a correct implementation from a wrong call, since the WSS of Loizou's composite.m
changes as well.

With ``--processed-only``, only the processed signal is multiplied by c (gains of
-24 to +6 dB), at the intended scale (both signals times 32768) and, for WSS, also
with float input. SegSNR, and with it CBAK, changes here by definition.

Uses only numpy, soundfile, pesq, and an unmodified copy of CMGAN's
``src/tools/compute_metrics.py`` (imported from ``--port``; not included here).

Usage::

    python scripts/invariance_test.py --port path/to/cmgan/src/tools clean_dir processed_dir [--limit 20]
    python scripts/invariance_test.py --port ... clean_dir processed_dir --processed-only
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf
from pesq import pesq

SCALES = (2.0 ** -15, 2.0 ** -8, 1.0, 2.0 ** 8, 2.0 ** 15)
GAINS = (2.0 ** -4, 2.0 ** -1, 1.0, 2.0)                  # processed signal only: -24 to +6 dB
INT16 = 32768.0


def load_port(folder):
    spec = importlib.util.spec_from_file_location("compute_metrics", Path(folder) / "compute_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def best_mean(values, alpha=0.95):
    v = np.sort(values)
    return float(np.mean(v[:round(np.size(v) * alpha)]))


def terms(U, x, y, sr=16000):
    """The terms as compute_metrics forms them."""
    return {
        "PESQ": float(pesq(sr, x, y, "wb")),
        "LLR": best_mean(U.llr(x, y, sr)),
        "SegSNR": float(np.mean(U.snr(x, y, sr)[1])),
        "STOI": float(U.stoi(x, y, sr)),
        "WSS": best_mean(U.wss(x, y, sr)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", required=True, help="folder that contains CMGAN's compute_metrics.py")
    ap.add_argument("clean_dir")
    ap.add_argument("processed_dir")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--processed-only", action="store_true",
                    help="multiply only the processed signal, at the intended scale")
    args = ap.parse_args(argv)
    U = load_port(args.port)

    names = sorted(p.name for p in Path(args.processed_dir).glob("*.wav"))
    names = names[::max(1, len(names) // args.limit)][:args.limit]
    table = {}                                           # (term, c) -> list of values
    for name in names:
        x, sr = sf.read(str(Path(args.clean_dir) / name))
        y, _ = sf.read(str(Path(args.processed_dir) / name))
        m = min(len(x), len(y))
        x, y = x[:m], y[:m]
        if args.processed_only:
            for c in GAINS:
                for k, v in terms(U, INT16 * x, INT16 * c * y, sr).items():
                    table.setdefault((k, c), []).append(v)
                table.setdefault(("WSS float", c), []).append(best_mean(U.wss(x, c * y, sr)))
        else:
            for c in SCALES:
                for k, v in terms(U, c * x, c * y, sr).items():
                    table.setdefault((k, c), []).append(v)

    scales = GAINS if args.processed_only else SCALES
    keys = ("PESQ", "LLR", "SegSNR", "STOI", "WSS") + (("WSS float",) if args.processed_only else ())
    what = "processed signal only, intended scale" if args.processed_only else "both signals"
    print(f"{len(names)} files, {what}; mean of each term, and max |change| over files relative to c = 1")
    print(f"{'term':10s}" + "".join(f"{'c=2^%d' % round(np.log2(c)):>14s}" for c in scales) + f"{'max |change|':>14s}")
    for k in keys:
        ref = np.array(table[(k, 1.0)])
        change = max(float(np.max(np.abs(np.array(table[(k, c)]) - ref))) for c in scales)
        print(f"{k:10s}" + "".join(f"{np.mean(table[(k, c)]):14.4f}" for c in scales) + f"{change:14.2e}")


if __name__ == "__main__":
    main()
