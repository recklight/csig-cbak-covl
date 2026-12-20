# Per-file scores

All tables and figures of the paper can be rebuilt from these files without audio:

```bash
python scripts/tables.py     # Tables I and II, rankings, numbers of Supp. S1 and S8
python scripts/report.py     # Figs. 1 and 2, supplementary tables (S4, S5, by SNR, floor hits)
```

The scores were computed on the 824 files of the VoiceBank+DEMAND test set (VB-DMD),
resampled from 48 to 16 kHz with librosa. **This repository contains no audio.**

## Data

VB-DMD is distributed by the University of Edinburgh under the Creative Commons
Attribution 4.0 International license (CC BY 4.0) on Edinburgh DataShare,
<https://datashare.ed.ac.uk/handle/10283/2791> (the 28-speaker version). Please cite:

- C. Valentini-Botinhao, X. Wang, S. Takaki, and J. Yamagishi, "Investigating RNN-based
  speech enhancement methods for noise-robust text-to-speech," in *Proc. 9th ISCA Speech
  Synthesis Workshop (SSW)*, 2016, pp. 146–152.
- C. Veaux, J. Yamagishi, and S. King, "The Voice Bank corpus: Design, collection and
  data analysis of a large regional accent speech database," in *Proc. Int. Conf.
  Oriental COCOSDA held jointly with Conf. Asian Spoken Lang. Res. Eval.
  (O-COCOSDA/CASLRE)*, Nov. 2013, pp. 1–4.
- J. Thiemann, N. Ito, and E. Vincent, "The Diverse Environments Multi-channel Acoustic
  Noise Database (DEMAND): A database of multichannel environmental noise recordings,"
  *Proc. Meetings Acoust.*, vol. 19, Art. no. 035081, 2013.

## Conditions

The `system` column uses these names; the paper's names are in parentheses.

| `system` | Condition |
|---|---|
| `noisy` | The noisy input (Noisy) |
| `metricgan+` | MetricGAN+, SpeechBrain checkpoint, recipe inference: mask floor 0.05, no output normalization (MetricGAN+) |
| `metricgan+_peaknorm` | The same model through SpeechBrain's public interface: no mask floor, output peak-normalized to 1. Not one of the ten conditions; used in Supp. S1 and S8 |
| `cmgan` | CMGAN, released checkpoint (CMGAN) |
| `mp-senet` | MP-SENet, released checkpoint `g_best_vb` (MP-SENet) |
| `resmlp_fixed`, `resmlp+spk_fixed` | Residual-MLP mask estimator without / with a speaker embedding input, trained on the fixed VB-DMD pairs (ResMLP, fixed; ResMLP+spk, fixed) |
| `resmlp_remix`, `resmlp+spk_remix` | The same, trained on remixed pairs (ResMLP, remix; ResMLP+spk, remix) |
| `cnn_remix`, `cnn+spk_remix` | A convolutional front end, without / with the speaker embedding, remixed pairs (CNN, remix; CNN+spk, remix) |

The six models of our own are frame-wise mask estimators from a separate research
project. Their code and checkpoints are not part of this repository; the paper uses only
their outputs, whose scores are here.

## Files

| File | Script | Content |
|---|---|---|
| `original_port.csv` | `score_original_port.py` | The **unmodified** CMGAN port on every file of the eleven conditions, called on the float arrays (`*_float`) and on the arrays x 32768 (`*_int`, the intended scale): `pesq`, `csig`, `cbak`, `covl`, `ssnr`, `stoi` from `compute_metrics`, and `wss` from the port's `wss` (mean of the best 95 % of frames). Source of Tables I and II |
| `original_port_pcm16.csv` | `score_original_port.py --pcm16` | The port on 16-bit copies of four conditions: `path=1` (`*_path1`), `path=0` on soundfile's floats (`*_path0`), and on those floats x 32768 (`*_path0x`). `path1` equals `path0x` exactly |
| `per_file.csv` | `score_dirs.py` | This repository's implementation. `snr`: nominal test SNR (2.5, 7.5, 12.5, or 17.5 dB) nearest to the file's whole-file power SNR. `pesq_wb`: wideband PESQ. `wss_ok` / `wss_bug`: WSS at the intended scale / as the port gives it on float arrays. `llr`, `ssnr`: LLR and SegSNR (scale-free). `floor_{ref,deg}_{ok,bug}`: share of critical-band energies below the 1e-10 floor, for the reference and the processed signal, at either scale. `level_{ref,deg}`: RMS level in dB re full scale. `{csig,cbak,covl}_{ok,bug}`: composites from either WSS, clipped to [1, 5] |
| `gain.csv` | `gain_sweep.py` | Every 8th file (103) of `noisy` and `mp-senet`, with gains of -40 to +6 dB on both signals (`mode = both`) or on the processed signal only (`mode = deg`). Fig. 2 |
| `ssnr_peak.csv` | `ssnr_peak.py` | SegSNR as is, with the DC removed, and with the peak matching of the SEGAN-lineage scripts; wideband PESQ on the matched pair for every 8th file |
| `pysepm_check.csv` | `optional/check_pysepm.py` | pysepm's composites and terms on float arrays (ten conditions) |
| `demo_original_noisy.csv`, `demo_original_noisy.txt` | `demo_original_port.py` | The minimal demonstration on the 16-bit noisy files: `path=1` against `path=0` |
| `invariance_test.txt` | `invariance_test.py` | Output of the scale-invariance test on 20 noisy and 20 MP-SENet files (16-bit) |
| `bands_p232_001.csv` | `report.py --clean-dir` | Critical-band energies (dB, floored at 1e-10) of every frame of `p232_001.wav` at the intended scale; columns are band centers in Hz. Fig. 1 |

`_ok` (or `_int`) is the intended scale: the port on 16-bit-scaled input, which equals
`composite.m` on the same files. `_bug` (or `_float`) is the port called on float arrays,
as the CMGAN and MP-SENet evaluation scripts do.

Re-running the model inference on another machine can change the outputs of CMGAN and
MP-SENet in the last bit of float32 (order of floating-point operations on the CPU),
which changes the scores by less than 1e-4.
