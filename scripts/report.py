# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
"""Figures 1 and 2 and the supplementary tables, from the per-file scores in ``results/``.

Reads ``results/per_file.csv`` (``scripts/score_dirs.py``), ``results/gain.csv``
(``scripts/gain_sweep.py``), ``results/ssnr_peak.csv`` (``scripts/ssnr_peak.py``), and
``results/bands_p232_001.csv`` (or, with ``--clean-dir``, the clean test file
``p232_001.wav`` itself); writes ``output/report.md`` and ``output/fig_{bands,gain}.{pdf,png}``.
``ok`` is the intended scale; ``bug`` is the port called on float arrays.

Usage::

    python scripts/report.py [--results results] [--out output] [--clean-dir clean_dir]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from composite import metrics as C  # noqa: E402

OK, BUG = "#2a78d6", "#eb6834"          # categorical slots 1 and 2 of a validated palette
INK, MUTED = "#0b0b0b", "#52514e"
ORDER = ["noisy", "resmlp_fixed", "resmlp+spk_fixed", "resmlp_remix", "resmlp+spk_remix",
         "cnn_remix", "cnn+spk_remix", "metricgan+", "metricgan+_peaknorm", "cmgan", "mp-senet"]
LABEL = {"noisy": "Noisy", "resmlp_fixed": "ResMLP, fixed", "resmlp+spk_fixed": "ResMLP+spk, fixed",
         "resmlp_remix": "ResMLP, remix", "resmlp+spk_remix": "ResMLP+spk, remix",
         "cnn_remix": "CNN, remix", "cnn+spk_remix": "CNN+spk, remix", "metricgan+": "MetricGAN+",
         "metricgan+_peaknorm": "MetricGAN+ (peak-norm.)", "cmgan": "CMGAN", "mp-senet": "MP-SENet"}
WEIGHTS = {"csig": {"llr": -1.029, "pesq_wb": 0.603, "wss": -0.009},
           "cbak": {"pesq_wb": 0.478, "wss": -0.007, "ssnr": 0.063},
           "covl": {"pesq_wb": 0.805, "llr": -0.512, "wss": -0.007}}
COMP = ("csig", "cbak", "covl")
#: the same model as another row, only with a different output gain
DUPLICATES = ("metricgan+_peaknorm",)
#: published VB-DMD rows: wideband PESQ, CSIG, CBAK, COVL
PUBLISHED = {"metricgan+": ("MetricGAN+ paper, Table 3", (3.15, 4.14, 3.16, 3.64)),
             "cmgan": ("CMGAN paper, Table 1", (3.41, 4.63, 3.94, 4.12)),
             "mp-senet": ("MP-SENet, arXiv 2308.08926v2, Table I", (3.60, 4.81, 3.99, 4.34)),
             "noisy": ("MetricGAN+ / CMGAN papers", (1.97, 3.35, 2.44, 2.63))}
#: (newer, older): the newer paper scored with float input, the older one at the intended scale
PAIRS = (("cmgan", "metricgan+"), ("mp-senet", "metricgan+"))
#: IEEE single-column width (inches)
COLUMN = 3.5
BANDS_FILE = "p232_001.wav"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e4e3df",
                         "grid.linewidth": 0.5, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.5,
                         "pdf.fonttype": 42, "savefig.dpi": 300})
    return plt


def _md(df: pd.DataFrame, digits=3) -> str:
    cols = [df.index.name or ""] + list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)


def _systems(df):
    return [s for s in ORDER if s in set(df["system"])] + sorted(set(df["system"]) - set(ORDER))


def _label(t):
    """Rows of a per-system table in ORDER, under the paper's names."""
    t = t.loc[[s for s in ORDER if s in t.index] + sorted(set(t.index) - set(ORDER))]
    t.index = [LABEL.get(s, s) for s in t.index]
    t.index.name = "system"
    return t


def system_table(df):
    g = df.groupby("system")
    t = pd.DataFrame({"PESQ": g["pesq_wb"].mean(), "WSS ok": g["wss_ok"].mean(),
                      "WSS bug": g["wss_bug"].mean()})
    for c in COMP:
        t[f"{c.upper()} ok"] = g[f"{c}_ok"].mean()
        t[f"{c.upper()} bug"] = g[f"{c}_bug"].mean()
        t[f"Δ{c.upper()}"] = t[f"{c.upper()} bug"] - t[f"{c.upper()} ok"]
    return _label(t)


def ceiling_table(df):
    """WSS shift and the share of files whose composite sits at the clip value 5.

    Without clipping the float-input inflation is exactly 0.009 ΔWSS (CSIG) and
    0.007 ΔWSS (CBAK, COVL); files already at 5 hide part of it.
    """
    g = df.assign(dwss=df["wss_ok"] - df["wss_bug"]).groupby("system")
    t = pd.DataFrame({"ΔWSS": g["dwss"].mean(), "0.009 ΔWSS": 0.009 * g["dwss"].mean(),
                      "0.007 ΔWSS": 0.007 * g["dwss"].mean()})
    for c in COMP:
        for s in ("ok", "bug"):
            t[f"{c.upper()}=5 {s} (%)"] = 100 * g[f"{c}_{s}"].apply(lambda v: float(np.mean(v >= 5.0)))
    return _label(t)


def improvement_table(df):
    """Gain over Noisy when both rows use one scale, and when a table mixes them."""
    g = df.groupby("system")[[f"{c}_{s}" for c in COMP for s in ("ok", "bug")]].mean()
    rows = {}
    for s in _systems(df):
        if s == "noisy":
            continue
        r = {}
        for c in COMP:
            r[f"{c.upper()} ok−ok"] = g.at[s, f"{c}_ok"] - g.at["noisy", f"{c}_ok"]
            r[f"{c.upper()} bug−bug"] = g.at[s, f"{c}_bug"] - g.at["noisy", f"{c}_bug"]
            r[f"{c.upper()} bug−ok"] = g.at[s, f"{c}_bug"] - g.at["noisy", f"{c}_ok"]
        rows[LABEL.get(s, s)] = r
    t = pd.DataFrame(rows).T
    t.index.name = "system"
    return t


def published_table(df):
    """Published numbers next to the same outputs re-scored at both scales."""
    g = df.groupby("system").mean(numeric_only=True)
    rows = {}
    for s, (src, (pesq, *comp)) in PUBLISHED.items():
        if s not in g.index:
            continue
        r = {"source": src, "PESQ pub": pesq, "PESQ ours": g.at[s, "pesq_wb"]}
        for c, v in zip(COMP, comp):
            r[f"{c.upper()} pub"] = v
            r[f"{c.upper()} ok"] = g.at[s, f"{c}_ok"]
            r[f"{c.upper()} bug"] = g.at[s, f"{c}_bug"]
        rows[LABEL.get(s, s)] = r
    t = pd.DataFrame(rows).T
    t.index.name = "system"
    return t


def pair_table(df):
    """Gap between two systems: both at one scale, mixed as in the papers' tables, published."""
    g = df.groupby("system").mean(numeric_only=True)
    rows = {}
    for new, old in PAIRS:
        if new not in g.index or old not in g.index:
            continue
        r = {}
        for i, c in enumerate(COMP):
            r[f"{c.upper()} ok−ok"] = g.at[new, f"{c}_ok"] - g.at[old, f"{c}_ok"]
            r[f"{c.upper()} bug−bug"] = g.at[new, f"{c}_bug"] - g.at[old, f"{c}_bug"]
            r[f"{c.upper()} bug−ok"] = g.at[new, f"{c}_bug"] - g.at[old, f"{c}_ok"]
            r[f"{c.upper()} published"] = PUBLISHED[new][1][i + 1] - PUBLISHED[old][1][i + 1]
        rows[f"{LABEL[new]} − {LABEL[old]}"] = r
    t = pd.DataFrame(rows).T
    t.index.name = "pair"
    return t


def variance_table(df):
    """Each term's share of the variance of a composite's linear part, as in
    de Oliveira et al. (arXiv 2609.35054, Table 3): var(w_i x_i) / sum_j var(w_j x_j)."""
    df = df[~df["system"].isin(DUPLICATES)]
    rows = {}
    for scale in ("ok", "bug"):
        d = df.assign(wss=df[f"wss_{scale}"])
        for c, w in WEIGHTS.items():
            v = {k: np.var(a * d[k]) for k, a in w.items()}
            tot = sum(v.values())
            rows[(c.upper(), scale)] = {k: 100 * x / tot for k, x in v.items()}
    t = pd.DataFrame(rows).T.reindex(columns=["pesq_wb", "llr", "ssnr", "wss"])
    t.index = [f"{a} ({b})" for a, b in t.index]
    t.index.name = "composite (scale)"
    return t.fillna(0.0)


def variance_wss(df, n_boot=1000):
    """The share of WSS three ways, with 95% bootstrap intervals over files: variances
    only (as above), including covariances (cov(w x_wss, Y) / var(Y), so that the shares of
    all terms sum to 1), and within conditions (each term centred on its condition's mean)."""
    df = df[~df["system"].isin(DUPLICATES)].reset_index(drop=True)
    rng = np.random.default_rng(0)
    rows = {}
    for scale in ("ok", "bug"):
        d = df.assign(wss=df[f"wss_{scale}"])
        for c, w in WEIGHTS.items():
            x = np.stack([a * d[k].to_numpy() for k, a in w.items()], axis=1)
            j = list(w).index("wss")
            xw = x - pd.DataFrame(x).groupby(d["system"]).transform("mean").to_numpy()

            def shares(m):
                y = m.sum(1)
                v = m.var(0)
                cov = ((m - m.mean(0)) * (y - y.mean())[:, None]).mean(0) / y.var()
                return 100 * v[j] / v.sum(), 100 * cov[j]

            def within(m):
                v = m.var(0)
                return 100 * v[j] / v.sum()

            boot = [(shares(x[i]), within(xw[i])) for i in
                    (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
            r = {}
            for name, est, vals in (("var", shares(x)[0], [b[0][0] for b in boot]),
                                    ("var+cov", shares(x)[1], [b[0][1] for b in boot]),
                                    ("within", within(xw), [b[1] for b in boot])):
                lo, hi = np.percentile(vals, [2.5, 97.5])
                r[name] = f"{est:.1f} [{lo:.1f}, {hi:.1f}]"
            rows[f"{c.upper()} ({scale})"] = r
    t = pd.DataFrame(rows).T
    t.index.name = "WSS share, % [95% CI]"
    return t


def ranking(df):
    from scipy.stats import kendalltau
    g = df[~df["system"].isin(("noisy", *DUPLICATES))].groupby("system").mean(numeric_only=True)
    lines = []
    for c in COMP:
        tau = kendalltau(g[f"{c}_ok"], g[f"{c}_bug"]).statistic
        r_ok = g[f"{c}_ok"].rank(ascending=False)
        r_bug = g[f"{c}_bug"].rank(ascending=False)
        moved = [f"{LABEL.get(s, s)} {int(r_ok[s])}→{int(r_bug[s])}" for s in g.index if r_ok[s] != r_bug[s]]
        lines.append(f"- {c.upper()}: Kendall τ = {tau:.3f}; rank changes: {', '.join(moved) or 'none'}")
    return "\n".join(lines)


def ssnr_peak_table(df, pk):
    """CBAK with the SEGAN-lineage peak-matched SegSNR (intended-scale WSS throughout)."""
    from scipy.stats import kendalltau
    m = df.merge(pk[["file", "system", "ssnr_peak", "peak_gain_db"]], on=["file", "system"])
    m["cbak_peak"] = np.clip(1.634 + 0.478 * m["pesq_wb"] - 0.007 * m["wss_ok"]
                             + 0.063 * m["ssnr_peak"], 1.0, 5.0)
    m["d_cbak"] = m["cbak_peak"] - m["cbak_ok"]
    g = m.groupby("system")
    t = pd.DataFrame({"peak gain (dB)": g["peak_gain_db"].mean(), "SSNR": g["ssnr"].mean(),
                      "SSNR peak": g["ssnr_peak"].mean(), "CBAK ok": g["cbak_ok"].mean(),
                      "CBAK peak": g["cbak_peak"].mean(), "ΔCBAK": g["d_cbak"].mean(),
                      "ΔCBAK p5": g["d_cbak"].quantile(0.05), "ΔCBAK p95": g["d_cbak"].quantile(0.95)})
    t = _label(t)
    r = g.mean(numeric_only=True).drop(["noisy", *DUPLICATES], errors="ignore")
    tau = kendalltau(r["cbak_ok"], r["cbak_peak"]).statistic
    r_ok, r_pk = r["cbak_ok"].rank(ascending=False), r["cbak_peak"].rank(ascending=False)
    moved = [f"{LABEL.get(s, s)} {int(r_ok[s])}→{int(r_pk[s])}" for s in r.index if r_ok[s] != r_pk[s]]
    note = (f"- CBAK ranking, intended vs. peak-matched SSNR: Kendall τ = {tau:.3f}; "
            f"rank changes: {', '.join(moved) or 'none'}")
    if "pesq_wb_peak" in pk:
        d = (pk["pesq_wb_peak"] - pk["pesq_wb_plain"]).dropna()
        note += (f"\n- PESQ on the peak-matched pair (in-place side effect, every 8th file, n = {len(d)}): "
                 f"mean Δ {d.mean():+.4f}, max |Δ| {d.abs().max():.4f}")
    return t, note


def snr_table(df):
    t = df.assign(d=df["csig_bug"] - df["csig_ok"]).pivot_table(
        index="system", columns="snr", values="d", aggfunc="mean")
    t = t.loc[_systems(df)]
    t.index = [LABEL.get(s, s) for s in t.index]
    t.index.name = "ΔCSIG by SNR (dB)"
    t.columns = [f"{c:g}" for c in t.columns]
    return t


def _panel(ax, tag):
    ax.text(-0.02, 1.02, tag, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, fontweight="bold", color=INK)


def fig_gain(gain, plt):
    """Fig. 2: mean WSS against a gain on (a) both signals, (b) the enhanced signal only."""
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.65), sharex=True)
    for ax, mode, tag in zip(axes, ("both", "deg"), ("(a)", "(b)")):
        for s, ls in (("noisy", "-"), ("mp-senet", "--")):
            d = gain[(gain["system"] == s) & (gain["mode"] == mode)].groupby("gain_db").mean(numeric_only=True)
            if not len(d):
                continue
            ax.plot(d.index, d["wss_ok"], ls=ls, color=OK, marker="o", ms=3,
                    label=f"{LABEL[s]}, intended scale")
            ax.plot(d.index, d["wss_bug"], ls=ls, color=BUG, marker="s", ms=3,
                    label=f"{LABEL[s]}, float input")
        ax.set(ylabel="mean WSS", ylim=(0, 46))
        ax.text(0.02, 0.98, "gain on reference and test" if mode == "both" else "gain on test only",
                transform=ax.transAxes, ha="left", va="top", fontsize=7, color=MUTED)
        _panel(ax, tag)
    axes[1].set_xlabel("gain (dB)")
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", fontsize=6.5)
    return fig


def band_levels(clean: np.ndarray) -> np.ndarray:
    """Critical-band energies (dB) of each frame at the intended scale, floored at 1e-10."""
    return 10 * np.log10(np.maximum(C.band_energy(np.asarray(clean, np.float64), 16000), 1e-10))


def fig_bands(e, plt, key=BANDS_FILE):
    """Fig. 1: critical-band energies of (a) a loud and (b) a quiet frame of one file.

    Float input divides the samples by 32768 once more, i.e. shifts every band energy
    by -20 log10(32768) = -90.3 dB before the 1e-10 (-100 dB) floor; drawn on the
    intended scale, the floor sits at -9.7 dB.
    """
    floor_ok = -100 + 20 * np.log10(C.INT16)                # -9.7 dB on the intended scale
    total = e.max(1)
    frames = {"loud frame": int(np.argmax(total)),
              "quiet frame": int(np.argsort(total)[len(total) // 5])}
    cent = C.CENTERS / 1000
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.6), sharex=True, sharey=True)
    for ax, (name, i), tag in zip(axes, frames.items(), ("(a)", "(b)")):
        ax.plot(cent, e[i], color=OK, marker="o", ms=2.5, label="intended scale")
        ax.plot(cent, np.maximum(e[i], floor_ok), color=BUG, marker="s", ms=2.5, ls="--",
                label="float input (floored)")
        ax.axhline(floor_ok, color=MUTED, lw=0.8, ls=":")
        ax.text(cent[-1], floor_ok - 2.5, "floor", color=MUTED, ha="right", va="top", fontsize=7)
        ax.text(0.98, 0.95, f"{key[:-4]}, {name}", transform=ax.transAxes, ha="right", va="top",
                fontsize=7, color=MUTED)
        ax.set_ylabel("band energy (dB)")
        _panel(ax, tag)
    axes[1].set_xlabel("band center (kHz)")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.98))
    fig.tight_layout(h_pad=0.4)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("output"))
    ap.add_argument("--clean-dir", type=Path, help=f"compute Fig. 1 from {BANDS_FILE} in this folder")
    args = ap.parse_args(argv)
    res, out = args.results, args.out
    out.mkdir(parents=True, exist_ok=True)
    plt = _style()
    df = pd.read_csv(res / "per_file.csv")
    parts = ["# Composite measures at both scales (VoiceBank+DEMAND test, 824 files)", "",
             f"Generated by `scripts/report.py` from `{res.as_posix()}/per_file.csv` "
             "(this repository's implementation; `ok`: intended scale, `bug`: the port on float arrays).",
             "", "## Systems: means at the intended scale (ok) and with float input (bug)", "",
             _md(system_table(df)), "",
             "## WSS shift and clipping at 5", "", _md(ceiling_table(df)), "",
             "## Published numbers vs. the same outputs re-scored", "",
             "PESQ ours: wideband PESQ of our inference; `ok` / `bug`: composites at the "
             "intended scale / with float input.", "", _md(published_table(df)), "",
             "## Gaps between published systems", "",
             "`bug−ok`: the newer system scored with float input, the older at the intended scale, "
             "as the newer papers' tables combine them.", "", _md(pair_table(df)), "",
             "## Gain over Noisy: one scale throughout, or a mixed table", "",
             "`bug−ok` is what a table shows when the Noisy row comes from the earlier "
             "literature (3.35 / 2.44 / 2.63) and the model row from the float-input script.", "",
             _md(improvement_table(df)), "",
             "## Variance share of each term in the linear part (%), pooled over all systems "
             "(peak-normalized MetricGAN+ left out)", "",
             _md(variance_table(df), 1), "",
             "WSS share three ways (`var`: as above; `var+cov`: including covariances; "
             "`within`: terms centred per condition), 95% bootstrap intervals over files:", "",
             _md(variance_wss(df)), "",
             "## Rankings (excluding Noisy)", "", ranking(df), "",
             "## Inflation of CSIG by nominal SNR", "", _md(snr_table(df)), "",
             "## Floor hits: share of critical-band energies at the 1e-10 floor", "",
             _md(df.groupby("system")[["floor_ref_ok", "floor_ref_bug", "floor_deg_ok", "floor_deg_bug"]]
                 .mean().loc[_systems(df)].rename(index=LABEL)), ""]
    if (res / "ssnr_peak.csv").exists():
        t, note = ssnr_peak_table(df, pd.read_csv(res / "ssnr_peak.csv"))
        parts += ["## SSNR peak matching (SEGAN-lineage scripts: TSTNN, MetricGAN-OKD, SpeechScore)", "",
                  "Before SegSNR, those scripts remove the DC and scale the processed signal to the "
                  "clean signal's peak (`scripts/ssnr_peak.py`). `peak gain`: that scaling in dB. "
                  "CBAK uses intended-scale WSS in both columns.", "", _md(t), "", note, ""]

    if args.clean_dir:
        x, sr = __import__("soundfile").read(str(args.clean_dir / BANDS_FILE), dtype="float32")
        e = band_levels(x)
    else:
        e = pd.read_csv(res / "bands_p232_001.csv", index_col="frame").to_numpy()
    figs = {"bands": fig_bands(e, plt)}
    if (res / "gain.csv").exists():
        gain = pd.read_csv(res / "gain.csv")
        g = gain.groupby(["system", "mode", "gain_db"])[["wss_ok", "wss_bug"]].mean().round(2)
        parts += ["## Level sweep (every 8th file): mean WSS", "", _md(g.reset_index().set_index("system"), 2), ""]
        figs["gain"] = fig_gain(gain, plt)
    for name, fig in figs.items():
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_{name}.{ext}")          # exactly COLUMN wide
    (out / "report.md").write_text("\n".join(parts), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
