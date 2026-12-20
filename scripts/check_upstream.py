# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Check this repository's implementation and patch against CMGAN's compute_metrics.py.

On a few files (every ``--every``-th, at most ``--n``):

1. the port's WSS on float arrays equals ``wss(..., scale="legacy-float")`` here, and
   on the arrays x 32768 equals ``wss(...)`` at the intended scale;
2. the port's CSIG / CBAK / COVL / SegSNR on the arrays x 32768 equal ``composite()``
   here (with the port's own PESQ);
3. after ``patches/compute_metrics_scale.patch`` is applied to a temporary copy of the
   port (with ``git apply``), float arrays (``path=0``) and 16-bit files (``path=1``)
   both give the intended scale.

The port (``src/tools/compute_metrics.py`` of https://github.com/ruizhecao96/CMGAN at
commit 39946005d9) is not included here; ``--port`` names the folder that holds it.

Usage::

    python scripts/check_upstream.py --port path/to/cmgan/src/tools clean_dir processed_dir
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from _common import INT16, SR, C, cut, pairs

PATCH = Path(__file__).resolve().parents[1] / "patches" / "compute_metrics_scale.patch"
COMP = ("csig", "cbak", "covl")


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def port_wss(U, x, y):
    d = np.sort(U.wss(x, y, SR))
    return float(np.mean(d[:round(len(d) * C.ALPHA)]))


def patched(port_dir: Path, tmp: Path):
    """A copy of the port with the patch applied, or None when git is not available."""
    if shutil.which("git") is None:
        print("git not found: patch check skipped")
        return None
    target = tmp / "src" / "tools"
    target.mkdir(parents=True)
    shutil.copy(port_dir / "compute_metrics.py", target / "compute_metrics.py")
    subprocess.run(["git", "apply", str(PATCH)], cwd=tmp, check=True)
    return load(target / "compute_metrics.py", "compute_metrics_patched")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=Path, required=True, help="folder that contains CMGAN's compute_metrics.py")
    ap.add_argument("clean_dir")
    ap.add_argument("processed_dir")
    ap.add_argument("--every", type=int, default=68)
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args(argv)
    U = load(args.port / "compute_metrics.py", "compute_metrics")

    worst = {}

    def note(key, a, b):
        worst[key] = max(worst.get(key, 0.0), abs(float(a) - float(b)))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        P = patched(args.port, tmp)
        for name, _, clean, deg in pairs(args.clean_dir, args.processed_dir, every=args.every, limit=args.n):
            ref, d = cut(clean, deg)
            note("WSS, port on float arrays vs legacy-float",
                 port_wss(U, ref, d), C.best_mean(C.wss(ref, d, SR, scale="legacy-float")))
            note("WSS, port on arrays x 32768 vs intended",
                 port_wss(U, INT16 * ref, INT16 * d), C.best_mean(C.wss(ref, d, SR)))
            up = U.compute_metrics(INT16 * ref, INT16 * d, SR, 0)
            ours = C.composite(ref, d, SR, pesq=up[0])
            for i, k in enumerate(COMP + ("ssnr",)):
                note(f"{k.upper()}, port on arrays x 32768 vs intended", up[i + 1], ours[k])
            if P is None:
                continue
            ri, di = (np.clip(np.round(x * INT16), -32768, 32767).astype(np.int16) for x in (ref, d))
            sf.write(tmp / "c.wav", ri, SR, subtype="PCM_16")
            sf.write(tmp / "e.wav", di, SR, subtype="PCM_16")
            got = {"float arrays": (P.compute_metrics(ref, d, SR, 0), ref, d),
                   "16-bit files": (P.compute_metrics(str(tmp / "c.wav"), str(tmp / "e.wav"), SR, 1),
                                    ri / INT16, di / INT16)}
            for mode, (res, x, y) in got.items():
                want = C.composite(x, y, SR, pesq=res[0])
                for i, k in enumerate(COMP):
                    note(f"{k.upper()}, patched port on {mode} vs intended", res[i + 1], want[k])
    width = max(map(len, worst))
    for k, v in worst.items():
        print(f"{k:{width}s}  max |diff| {v:.1e}")


if __name__ == "__main__":
    main()
