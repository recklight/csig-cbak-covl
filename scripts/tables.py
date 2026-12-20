# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Tables I and II and the related numbers of the paper, from the unmodified port's scores.

Reads ``results/original_port.csv`` (``scripts/score_original_port.py``), the nominal
SNR of each file from ``results/per_file.csv`` (``scripts/score_dirs.py``), and, when
present, ``results/original_port_pcm16.csv``; writes ``output/tables.md`` and prints it.
Every composite in Tables I and II comes from the original ``compute_metrics``.

Sections: Table I; Table II(a) and (b); the gain of MP-SENet over the noisy input; the
inflation by nominal SNR; the rankings; and the supplementary numbers (S1, S8): the
per-file spread with 95 % bootstrap intervals over files (the test set has two
speakers, so speakers cannot be resampled), the files per SNR, the 16-bit quantization,
the composites without clipping (from the terms in ``per_file.csv``, as ``composite.m``
returns them), the distance of the published values to both scales, and the CSIG
pairs whose order changes with float input.

Usage::

    python scripts/tables.py [--results results] [--out output/tables.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

#: the ten conditions of Table I, in the paper's names
NAMES = {"noisy": "Noisy", "metricgan+": "MetricGAN+", "cmgan": "CMGAN", "mp-senet": "MP-SENet",
         "resmlp_fixed": "ResMLP, fixed", "resmlp+spk_fixed": "ResMLP+spk, fixed",
         "resmlp_remix": "ResMLP, remix", "resmlp+spk_remix": "ResMLP+spk, remix",
         "cnn_remix": "CNN, remix", "cnn+spk_remix": "CNN+spk, remix"}
#: SpeechBrain's public interface for MetricGAN+ (peak-normalized output); not one of the ten
PEAKNORM = "metricgan+_peaknorm"
C3 = ("csig", "cbak", "covl")
#: published CSIG/CBAK/COVL: MetricGAN+ (Table 3), CMGAN (Table 1), MP-SENet journal (Table I), noisy
PUBLISHED = {"metricgan+": (4.14, 3.16, 3.64), "cmgan": (4.63, 3.94, 4.12),
             "mp-senet": (4.81, 3.99, 4.34), "noisy": (3.35, 2.44, 2.63)}
#: Eqs. (1)-(3): intercept and weights of the terms in per_file.csv
COEF = {"csig": (3.093, {"llr": -1.029, "pesq_wb": 0.603, "wss_ok": -0.009}),
        "cbak": (1.634, {"pesq_wb": 0.478, "ssnr": 0.063, "wss_ok": -0.007}),
        "covl": (1.594, {"pesq_wb": 0.805, "llr": -0.512, "wss_ok": -0.007})}
B = 2000                                                  # bootstrap resamples (files)


def present(d) -> dict:
    """The conditions of NAMES that *d* holds, in the paper's order."""
    return {s: n for s, n in NAMES.items() if s in set(d.system)}


def _ci(x, rng):
    """Mean and 95% percentile bootstrap interval over files."""
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return x.mean(), *np.percentile(means, [2.5, 97.5])


def _pair(d, a, b, col):
    xa, xb = d[d.system == a].set_index("file")[col], d[d.system == b].set_index("file")[col]
    return (xa - xb).dropna()


def supplement(d, out, results: Path):
    rng = np.random.default_rng(0)
    for k in C3:
        d[f"d{k}"] = d[f"{k}_float"] - d[f"{k}_int"]
    out += ["", "## S8: per-file inflation (mean, SD, 95% bootstrap CI over files)", "",
            "| system | " + " | ".join(f"d{k.upper()} mean [CI] | SD" for k in C3) + " |", "|---" * 7 + "|"]
    for s, n in present(d).items():
        f = d[d.system == s]
        cells = []
        for k in C3:
            mu, lo, hi = _ci(f[f"d{k}"], rng)
            cells.append(f"{mu:.3f} [{lo:.3f}, {hi:.3f}] | {f[f'd{k}'].std():.3f}")
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    out += ["", "Differences in dCSIG between conditions (paired over files):", ""]
    for a, b in (("cmgan", "mp-senet"), ("metricgan+", "mp-senet"), ("metricgan+", "cmgan")):
        mu, lo, hi = _ci(_pair(d, a, b, "dcsig"), rng)
        out.append(f"- {NAMES[a]} - {NAMES[b]}: {mu:.3f} [{lo:.3f}, {hi:.3f}]")
    out += ["", "Mean dCSIG by speaker:", ""]
    sp = d.file.str.split("_").str[0]
    t = d.groupby([d.system, sp]).dcsig.mean().unstack()
    for s in ("noisy", "metricgan+", "cmgan", "mp-senet"):
        out.append(f"- {NAMES[s]}: " + ", ".join(f"{c} {t.loc[s, c]:.3f}" for c in t.columns))
    out += ["", "Files per nominal SNR (each condition): "
            + ", ".join(f"{k} dB: {v}" for k, v in d[d.system == "noisy"].snr.value_counts().sort_index().items())]

    q = results / "original_port_pcm16.csv"
    if q.exists():
        j = pd.read_csv(q).merge(d, on=["file", "system"])
        out += ["", "## S1: 16-bit quantization (path=1 on 16-bit files minus the float arrays x 32768)", "",
                "| system | " + " | ".join(f"{k.upper()} mean | mean abs" for k in C3) + " |", "|---" * 7 + "|"]
        for s in j.system.unique():
            g = j[j.system == s]
            out.append(f"| {NAMES.get(s, s)} | " + " | ".join(
                f"{np.mean(g[f'{k}_path1'] - g[f'{k}_int']):+.4f} | {np.mean(np.abs(g[f'{k}_path1'] - g[f'{k}_int'])):.4f}"
                for k in C3) + " |")

    pf = pd.read_csv(results / "per_file.csv")
    for k, (c0, w) in COEF.items():
        pf[f"{k}_raw"] = c0 + sum(v * pf[c] for c, v in w.items())
    raw = pf.groupby("system")[[f"{k}_raw" for k in C3]].mean()
    out += ["", "## S8: intended scale without clipping (as composite.m returns them)", "",
            "| system | CSIG | CBAK | COVL | files CSIG>5 | files COVL>5 |", "|---|---|---|---|---|---|"]
    for s in ("noisy", "metricgan+", "cmgan", "mp-senet"):
        g = pf[pf.system == s]
        out.append(f"| {NAMES[s]} | " + " | ".join(f"{raw.loc[s, f'{k}_raw']:.3f}" for k in C3)
                   + f" | {int((g.csig_raw > 5).sum())} | {int((g.covl_raw > 5).sum())} |")
    for s in ("cmgan", "mp-senet"):
        out.append(f"- {NAMES[s]} - MetricGAN+, both intended, unclipped: " + ", ".join(
            f"{k.upper()} {raw.loc[s, f'{k}_raw'] - raw.loc['metricgan+', f'{k}_raw']:.3f}" for k in C3))

    m = d.groupby("system").mean(numeric_only=True)
    out += ["", "## S8: published minus re-scored", "",
            "| system | scale | CSIG | CBAK | COVL |", "|---|---|---|---|---|"]
    for s, pub in PUBLISHED.items():
        for tag, lab in (("int", "intended"), ("float", "float")):
            out.append(f"| {NAMES[s]} | {lab} | " + " | ".join(
                f"{v - m.loc[s, f'{k}_{tag}']:+.3f}" for v, k in zip(pub, C3)) + " |")
        out.append(f"| {NAMES[s]} | intended, unclipped | " + " | ".join(
            f"{v - raw.loc[s, f'{k}_raw']:+.3f}" for v, k in zip(pub, C3)) + " |")

    out += ["", "## S8: CSIG pairs whose order changes with float input (paired over files)", ""]
    sy = [s for s in present(d) if s != "noisy"]
    ra = m.loc[sy, "csig_int"].rank(ascending=False)
    rf = m.loc[sy, "csig_float"].rank(ascending=False)
    hf = PEAKNORM in set(d.system)
    for a in sy:
        for b in sy:
            if ra[a] > ra[b] and rf[a] < rf[b]:
                cells = []
                for tag in ("int", "float"):
                    mu, lo, hi = _ci(_pair(d, a, b, f"csig_{tag}"), rng)
                    cells.append(f"{tag} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                if hf and a == "metricgan+":
                    for tag in ("int", "float"):
                        mu, lo, hi = _ci(_pair(d, PEAKNORM, b, f"csig_{tag}"), rng)
                        cells.append(f"peak-normalized {tag} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                out.append(f"- {NAMES[a]} - {NAMES[b]}: " + "; ".join(cells))
    if hf:
        h = m.loc[PEAKNORM]
        out.append(f"- MetricGAN+ peak-normalized (SpeechBrain interface): CSIG int {h.csig_int:.3f}, "
                   f"float {h.csig_float:.3f}; CBAK int {h.cbak_int:.3f}; PESQ {h.pesq_int:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("output/tables.md"))
    args = ap.parse_args(argv)
    d = pd.read_csv(args.results / "original_port.csv")
    snr = pd.read_csv(args.results / "per_file.csv")[["file", "system", "snr"]]
    d = d.merge(snr, on=["file", "system"], how="left")
    full = d
    d = d[d.system.isin(NAMES)].copy()
    names = present(d)
    m = d.groupby("system").mean(numeric_only=True).loc[list(names)]
    out = ["# Numbers of the paper from the unmodified CMGAN port", "",
           f"Generated by `scripts/tables.py` from `{args.results.as_posix()}/original_port.csv`. "
           "`int`: the port on the arrays x 32768 (intended scale); `float`: the port on float arrays.", ""]

    out += ["## Table I: means over 824 files", "",
            "| system | PESQ | WSS int | WSS float | dCSIG | dCBAK | dCOVL | CSIG=5 int (%) | CSIG=5 float (%) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for s, n in names.items():
        r, f = m.loc[s], d[d.system == s]
        out.append(f"| {n} | {r.pesq_int:.3f} | {r.wss_int:.1f} | {r.wss_float:.1f} | "
                   + " | ".join(f"{r[k + '_float'] - r[k + '_int']:.3f}" for k in C3)
                   + f" | {100 * np.mean(f.csig_int >= 5):.1f} | {100 * np.mean(f.csig_float >= 5):.1f} |")

    out += ["", "## Table II(a): intended / float means", "", "| system | " + " | ".join(
        f"{k.upper()} {t}" for k in C3 for t in ("int", "float")) + " |", "|---" * 7 + "|"]
    for s in ("metricgan+", "cmgan", "mp-senet", "noisy"):
        out.append(f"| {NAMES[s]} | " + " | ".join(f"{m.loc[s, f'{k}_{t}']:.3f}" for k in C3
                                                   for t in ("int", "float")) + " |")

    out += ["", "## Table II(b): differences to MetricGAN+", "",
            "| system | case | CSIG | CBAK | COVL |", "|---|---|---|---|---|"]
    b = m.loc["metricgan+"]
    for s in ("cmgan", "mp-senet"):
        r = m.loc[s]
        for case, tm, tb in (("Mixed", "float", "int"), ("Both intended", "int", "int"),
                             ("Both float", "float", "float")):
            out.append(f"| {NAMES[s]} | {case} | " + " | ".join(
                f"{r[f'{k}_{tm}'] - b[f'{k}_{tb}']:.3f}" for k in C3) + " |")

    n, p = m.loc["noisy"], m.loc["mp-senet"]
    out += ["", "## Gain of MP-SENet over the noisy input (CSIG)", "",
            f"- intended: {p.csig_int - n.csig_int:.3f}; float throughout: {p.csig_float - n.csig_float:.3f}; "
            f"mixed (model float, noisy intended): {p.csig_float - n.csig_int:.3f}"]

    out += ["", "## dCSIG by nominal SNR", "", "| system | 2.5 | 7.5 | 12.5 | 17.5 |", "|---|---|---|---|---|"]
    d["dcsig"] = d.csig_float - d.csig_int
    t = d.groupby(["system", "snr"]).dcsig.mean().unstack()
    for s in ("noisy", "metricgan+", "cmgan", "mp-senet"):
        out.append(f"| {NAMES[s]} | " + " | ".join(f"{v:.3f}" for v in t.loc[s]) + " |")

    out += ["", "## Rankings (excluding Noisy)", ""]
    sy = [s for s in names if s != "noisy"]
    for k in C3:
        a, f = m.loc[sy, f"{k}_int"], m.loc[sy, f"{k}_float"]
        ra, rf = a.rank(ascending=False).astype(int), f.rank(ascending=False).astype(int)
        moved = [f"{NAMES[s]} {ra[s]}->{rf[s]}" for s in sy if ra[s] != rf[s]]
        out.append(f"- {k.upper()}: Kendall tau = {kendalltau(a, f)[0]:.3f}; "
                   f"rank changes: {', '.join(moved) or 'none'}")
    supplement(full.copy(), out, args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
