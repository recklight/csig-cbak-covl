# Evaluation scale of ten VB-DMD papers, 2023 to 2025 (Table III)

The ten papers are a purposive sample of well-known VoiceBank+DEMAND models that report
the composites and have an official repository, so their proportions are not prevalence
estimates.

Inclusion required:

- publication at a peer-reviewed venue in 2023 to 2025;
- CSIG, CBAK, and COVL reported on VB-DMD;
- an official public repository.

Four candidates were excluded:

- CleanUMamba: evaluated on DNS only;
- `sungwon23/BSRNN`: an unofficial implementation;
- LiSenNet and GTCRN: no composite evaluation code and no statement of the implementation.

Scale codes:

- **F\***: re-scoring the released checkpoint with the unmodified CMGAN port reproduces
  the published values with float input.
- **F**: the released evaluation code passes float arrays to the port or a variant (code
  inspection only, not re-scored). A variant keeps the port's WSS but applies the division
  elsewhere: D2Former's `compute_metrics_norm.py` divides the whole signal by 32768 at its
  entry.
- **I**: the intended scale.
- **?**: the README names the CMGAN port, but the call is not released.

PESQ is wideband in all rows. Values are those of each paper's main model.

| Model | Venue | Source table | PESQ | CSIG | CBAK | COVL | Scale | Group |
|---|---|---|---|---|---|---|---|---|
| D2Former | ICASSP 2023 | Table 1 (α = 0.75) | 3.43 | 4.66 | 3.94 | 4.15 | F | D |
| MetricGAN-OKD | ICML 2023 | Table 2 (v2 PE) | 3.24 | 4.23 | 3.07 | 3.73 | I | – |
| MP-SENet | Interspeech 2023 | Table 1 | 3.50 | 4.73 | 3.95 | 4.22 | F | B |
| MP-SENet (ext.) | Neural Networks 2025 | Table I of arXiv:2308.08926v2 | 3.60 | 4.81 | 3.99 | 4.34 | F\* | B |
| CMGAN (ext.) | IEEE/ACM TASLP 2024 | Table 1 (same as the conference version) | 3.41 | 4.63 | 3.94 | 4.12 | F\* | A |
| SEMamba | IEEE SLT 2024 | Table 3, without PCS | 3.55 | 4.77 | 3.95 | 4.29 | ? | – |
| MUSE | Interspeech 2024 | Table 1 | 3.37 | 4.63 | 3.80 | 4.10 | F | C |
| Mamba-SEUNet | ICASSP 2025 | Table II, model (L) without PCS | 3.59 | 4.80 | 4.02 | 4.32 | F | C |
| PrimeK-Net | ICASSP 2025 | Table II | 3.61 | 4.81 | 3.98 | 4.35 | F | C |
| xLSTM-SENet | Interspeech 2025 | Table 1 (xLSTM-SENet) | 3.48 | 4.74 | 3.93 | 4.22 | ? | – |

## Evidence (repositories read on 2026-10-27)

| Paper | Repository @ commit | Files and lines | Scale |
|---|---|---|---|
| D2Former | `alibabasglab/D2Former` @ 173e3e18a0 | `evaluation.py:73-75` (`sf.read`); `tools/compute_metrics_norm.py:49-50` (whole signal divided by 32768) | F |
| MetricGAN-OKD | `wooseok-shin/MetricGAN-OKD` @ d9a703eee7 | `SE/metric_functions/get_metric_scores.py:63-64` (`librosa.load`); `metric_helper.py:163-164` (no division) | I |
| MP-SENet, MP-SENet (ext.) | `yxlu-0102/MP-SENet` @ 89932cfe90 | `cal_metrics/cal_metrics_vb.py:16-19` (`librosa.load`, `path=0`); `cal_metrics/compute_metrics.py:135-136` | F, F\* |
| CMGAN (ext.) | `ruizhecao96/CMGAN` @ 39946005d9 | `src/evaluation.py:80-82` (`sf.read`, `path=0`); `src/tools/compute_metrics.py:191-192` | F\* |
| SEMamba | `RoyChao19477/SEMamba` @ 750ff5d8f0 | `README.md:194` (names the CMGAN port; call not released) | ? |
| MUSE | `huaidanquede/MUSE-Speech-Enhancement` @ 38dfcb1ef5 | `cal_metrics/cal_metrics.py:22-25`; `compute_metrics.py:135-136` | F |
| Mamba-SEUNet | `MyParadise21/Mamba-SEUNet` @ f722f94dbe | `cal_metrics/cal_metrics.py:22-25`; `compute_metrics.py:135-136` | F |
| PrimeK-Net | `huaidanquede/PrimeK-Net` @ 79280079b8 | `cal_metrics/cal_metrics.py:22-25`; `compute_metrics.py:135-136` | F |
| xLSTM-SENet | `NikolaiKyhne/xLSTM-SENet` @ e195b64319 | `README.md:94` (names the CMGAN port; call not released) | ? |

Notes:

- Mamba-SEUNet also has a `cal_metrics/metric.py` that does not divide, but its
  evaluation script does not use it.
- MetricGAN-OKD's SegSNR follows the SEGAN-lineage scripts (`metric_helper.py:62-65`): it
  removes the DC and scales the processed signal to the clean signal's peak, in place,
  before SegSNR. Loizou's and CMGAN's SegSNR do neither, so its CBAK can differ from
  Loizou's (see `scripts/ssnr_peak.py`). This does not affect the WSS classification.

## Author groups and code lineage

The seven F and F\* papers come from four author groups:

- A: the CMGAN authors (Abdulatif, Cao, Yang);
- B: the MP-SENet authors (Lu, Ai, Ling);
- C: the authors of MUSE, Mamba-SEUNet, and PrimeK-Net, whose author lists overlap (Lin
  and Wang appear on all three);
- D: the D2Former authors (Zhao, Ma).

Their evaluation code forms one lineage:

- Group B's `compute_metrics.py` (git blob 873edd9b0a) is CMGAN's version of July 2022
  with one added comment line naming its source.
- Group C uses it byte for byte (the same blob in all three repositories).
- Group D's `compute_metrics_norm.py` is a variant.

The seven papers are therefore not seven independent occurrences: they reflect four
groups adopting one script.

## The reused rows

All ten tables list the noisy input and MetricGAN+ with the values first published by
MetricGAN+ (Fu et al., Interspeech 2021, Table 3). Both rows match the intended scale.

| Row | Published PESQ / CSIG / CBAK / COVL | Re-scored, intended scale | Re-scored, float input |
|---|---|---|---|
| Noisy | 1.97 / 3.35 / 2.44 / 2.63 | 3.334 / 2.441 / 2.624 | 3.477 / 2.553 / 2.736 |
| MetricGAN+ | 3.15 / 4.14 / 3.16 / 3.64 | 4.155 / 3.159 / 3.646 | 4.334 / 3.308 / 3.795 |

The re-scored columns give CSIG / CBAK / COVL (`scripts/tables.py`, Table II(a)).
