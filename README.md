# csig-cbak-covl

Correct-scale CSIG / CBAK / COVL for speech enhancement, with the sample-scale error in
the common Python port and a one-line fix.

## Summary

The composite measures CSIG, CBAK, and COVL (Hu & Loizou, 2008) are reported in most speech
enhancement papers evaluated on VoiceBank+DEMAND (VB-DMD). Many compute them with the
Python port of Loizou's `composite.m` distributed with CMGAN (`src/tools/compute_metrics.py`).

- Inside the weighted spectral slope (WSS), the port divides every frame by 32768. That
  suits 16-bit integer samples.
- The evaluation scripts of CMGAN and MP-SENet pass float arrays in [-1, 1) instead, so
  the samples are divided a second time.
- WSS floors critical-band energies at an absolute level (1e-10), and it is the only term
  that depends on the sample scale. The energies fall to the floor, WSS shrinks, and all
  three composites rise.

Scoring the VB-DMD test set with the unmodified port in both call modes, over ten
conditions:

- float input raises mean CSIG by 0.07 to 0.18, and CBAK and COVL by 0.09 to 0.15;
- that is as large as the CSIG differences among recent models;
- the inflation also depends on signal level and SNR.

The published scores of CMGAN and MP-SENet match float input. The noisy and MetricGAN+
rows that comparison tables reuse are at the intended scale, so those tables mix two
scales. Of 47 GitHub repositories whose WSS divides by 32768, 39 call it with float arrays.

Paper: F.-K. Chuang, "A Sample-Scale Error Inflates CSIG, CBAK, and COVL in Speech
Enhancement Benchmarks" ([PDF](paper/csig-cbak-covl.pdf); supplementary material:
[PDF](paper/csig-cbak-covl-supplement.pdf); DOI:
[10.5281/zenodo.25458764](https://doi.org/10.5281/zenodo.25458764)).

## Am I affected?

You are affected if both of these hold:

- you use `compute_metrics.py` from CMGAN or a copy of it. Its WSS contains
  `clean_speech[start : start + winlength] / 32768`; copies are often renamed
  (`calculate_mos.py`, `python_eval.py`, `more_metrics.py`, ...);
- you call it with float audio: `path=0` with arrays from soundfile, librosa,
  torchaudio, or a model's output tensor.

Calling it with `path=1` on 16-bit WAV files gives the intended scale, but 32-bit float
WAV files are divided twice there as well. On float input, Loizou's `composite.m` (run
unchanged in GNU Octave for the paper) and pysepm (compared with
`optional/check_pysepm.py`) give the intended scale. SpeechBrain's `composite_eval.py`
does not divide by 32768 (not otherwise audited).

To see the effect on your own 16-bit files with nothing but the unmodified port:

```bash
python scripts/demo_original_port.py --port path/to/CMGAN/src/tools clean_dir enhanced_dir
```

## The fix

Multiply both inputs by 32768:

```python
pesq, csig, cbak, covl, ssnr, stoi = compute_metrics(clean * 32768, enhanced * 32768, sr, 0)
```

The other terms do not depend on the scale, so only WSS changes. To fix the script
itself, apply [`patches/compute_metrics_scale.patch`](patches/compute_metrics_scale.patch)
to CMGAN's `src/tools/compute_metrics.py`; see [FIX.md](FIX.md).

## Using this implementation

`composite/metrics.py` is a vectorized implementation written from the published
definitions. On the VB-DMD test files, it agrees with the port on 16-bit-scaled input to
within 1e-9 on every file in `results/` (`per_file.csv` against `original_port.csv`;
`scripts/check_upstream.py` repeats the check on a few files).

```python
import soundfile as sf
from composite import composite

clean, sr = sf.read("clean.wav")            # float in [-1, 1)
enhanced, _ = sf.read("enhanced.wav")
scores = composite(clean, enhanced, sr)      # csig, cbak, covl, ssnr, llr, wss, pesq
```

Wideband PESQ comes from the `pesq` package. `scale="legacy-float"` reproduces what the
port gives on float arrays; use it only for comparison.

## Repository layout

| Path | Content |
|---|---|
| `composite/` | The implementation (`metrics.py`) |
| `tests/` | Unit tests: frame-loop transcriptions, the formulas, and the scales; three more run against the port when `CMGAN_PORT` is set |
| `scripts/demo_original_port.py` | Minimal demonstration with the unmodified port: 16-bit files scored with `path=1` and `path=0` |
| `scripts/invariance_test.py` | Scale-invariance test: scales both signals, or the processed one, and shows which terms change |
| `scripts/score_original_port.py` | The unmodified port, called on float arrays and on the arrays x 32768 (Tables I and II) |
| `scripts/score_dirs.py` | Per-file terms and composites at both scales with this implementation |
| `scripts/gain_sweep.py`, `scripts/ssnr_peak.py` | Level sweep (Fig. 2); SegSNR with the peak matching of SEGAN-lineage scripts |
| `scripts/check_upstream.py` | This implementation and the patch, checked against the port |
| `scripts/tables.py`, `scripts/report.py` | Tables I and II and the supplementary numbers; Figs. 1 and 2 |
| `scripts/public_models.py` | Inference with the public MetricGAN+, CMGAN, and MP-SENet checkpoints |
| `scripts/resample_vbd.py` | VB-DMD from 48 to 16 kHz with librosa |
| `optional/check_pysepm.py` | Independent check with pysepm (GPL-3.0, not included) |
| `third_party/mpsenet/` | MP-SENet generator for inference (MIT, adapted) |
| `third_party/metricganplus/` | MetricGAN+ generator and inference steps for SpeechBrain's checkpoint (Apache-2.0, adapted) |
| `patches/` | The script-side fix for CMGAN's `compute_metrics.py` |
| `results/` | Per-file scores of all conditions; see [results/README.md](results/README.md) |
| `survey/` | GitHub survey and the literature table; see [survey/README.md](survey/README.md) |
| `paper/` | The paper and its supplementary material (PDF, CC BY 4.0) |

## Reproduce the paper

Install the requirements (tested with Python 3.10) and run the tests:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### From the per-file scores

No audio is needed. Outputs go to `output/`:

```bash
python scripts/tables.py
python scripts/report.py
```

### From audio

The steps below rebuild the scores of the noisy input and the three public models. The
six models of our own come from a separate research project; their rows stay as they are
in `results/`, so the steps write into a copy of it.

1. Get the data and the third-party code. None of it is included here.
   - VB-DMD test set: `clean_testset_wav.zip` and `noisy_testset_wav.zip` from
     [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/2791) (CC BY 4.0).
   - CMGAN, for the port and the model: <https://github.com/ruizhecao96/CMGAN> at commit
     39946005d9. The checkpoint is `src/best_ckpt/ckpt`.
   - MP-SENet: <https://github.com/yxlu-0102/MP-SENet> at commit 89932cfe90. The checkpoint
     is `best_ckpt/g_best_vb`.
   - MetricGAN+: `enhance_model.ckpt` from
     <https://huggingface.co/speechbrain/metricgan-plus-voicebank>.

   ```bash
   git clone https://github.com/ruizhecao96/CMGAN && git -C CMGAN checkout 39946005d9
   git clone https://github.com/yxlu-0102/MP-SENet && git -C MP-SENet checkout 89932cfe90
   ```

2. Resample to 16 kHz and enhance (CPU):

   ```bash
   python scripts/resample_vbd.py clean_testset_wav vbd/clean
   python scripts/resample_vbd.py noisy_testset_wav vbd/noisy
   python scripts/public_models.py metricgan+ metricgan+_peaknorm cmgan mp-senet \
       --noisy-dir vbd/noisy --out vbd/enhanced --metricgan-ckpt enhance_model.ckpt \
       --cmgan-src CMGAN/src --mpsenet-ckpt MP-SENet/best_ckpt/g_best_vb
   ```

3. Score. Each script replaces only the rows of the system it is given:

   ```bash
   cp -r results my_results
   python scripts/score_original_port.py --port CMGAN/src/tools --system noisy \
       vbd/clean vbd/noisy --out my_results/original_port.csv
   python scripts/score_dirs.py --system noisy vbd/clean vbd/noisy \
       --noisy-dir vbd/noisy --out my_results/per_file.csv
   for s in metricgan+ metricgan+_peaknorm cmgan mp-senet; do
     python scripts/score_original_port.py --port CMGAN/src/tools --system $s \
         vbd/clean vbd/enhanced/$s --out my_results/original_port.csv
     python scripts/score_dirs.py --system $s vbd/clean vbd/enhanced/$s \
         --noisy-dir vbd/noisy --out my_results/per_file.csv
   done
   for s in noisy mp-senet; do
     d=vbd/enhanced/$s; [ $s = noisy ] && d=vbd/noisy
     python scripts/gain_sweep.py --system $s vbd/clean $d --noisy-dir vbd/noisy --out my_results/gain.csv
   done
   ```

4. Tables and figures:

   ```bash
   python scripts/tables.py --results my_results
   python scripts/report.py --results my_results --clean-dir vbd/clean
   ```

Rerunning the inference on another machine can change the CMGAN and MP-SENet outputs
in the last bit of float32 (order of floating-point operations on the CPU). That changes
the scores by less than 1e-4.

### Optional: pysepm check

[pysepm](https://github.com/schmiph2/pysepm) implements WSS without the division, so on
float arrays it should give the intended scale. It is licensed under GPL-3.0 and is not
included. `optional/check_pysepm.py` loads an installed copy unchanged; the results here
used commit 7ef88aff2c.

```bash
python optional/check_pysepm.py --pysepm path/to/pysepm --system mp-senet vbd/clean vbd/enhanced/mp-senet
```

On the ten conditions, pysepm and the port at the intended scale differ by less than
7e-10 (`results/pysepm_check.csv`).

## Results

Table I of the paper: means over the 824 VB-DMD test files, scored with the unmodified
port. "Intended" is the port on 16-bit-scaled input; "float" is the port on float arrays.
PESQ is wideband and the same at both scales.

| System | PESQ | WSS, intended | WSS, float | ΔCSIG | ΔCBAK | ΔCOVL |
|---|---|---|---|---|---|---|
| Noisy | 1.97 | 34.2 | 18.2 | 0.142 | 0.112 | 0.112 |
| MetricGAN+ | 3.15 | 29.1 | 7.9 | 0.179 | 0.149 | 0.149 |
| CMGAN | 3.41 | 18.6 | 3.3 | 0.106 | 0.107 | 0.107 |
| MP-SENet | 3.61 | 15.5 | 3.2 | 0.069 | 0.086 | 0.085 |
| ResMLP, fixed | 2.69 | 21.6 | 5.3 | 0.139 | 0.114 | 0.114 |
| CNN+spk, remix | 2.87 | 19.7 | 4.3 | 0.130 | 0.107 | 0.107 |

The last two rows are two of our six models; `python scripts/tables.py` prints all ten.
The published scores against both scales (CSIG / CBAK / COVL):

| | MetricGAN+ | CMGAN | MP-SENet | Noisy |
|---|---|---|---|---|
| Published | 4.14 / 3.16 / 3.64 | 4.63 / 3.94 / 4.12 | 4.81 / 3.99 / 4.34 | 3.35 / 2.44 / 2.63 |
| Intended | **4.155 / 3.159 / 3.646** | 4.521 / 3.822 / 4.009 | 4.727 / 3.905 / 4.244 | **3.334 / 2.441 / 2.624** |
| Float | 4.334 / 3.308 / 3.795 | **4.627 / 3.929 / 4.116** | **4.796 / 3.991 / 4.329** | 3.477 / 2.553 / 2.736 |

Bold marks the scale that matches the published values. Scored at the same scale, the
CSIG advantage of CMGAN over MetricGAN+ is 0.37, not the published 0.49; for MP-SENet it
is 0.57, not 0.67.

## Data

The scores in `results/` were computed on the VB-DMD test set (CC BY 4.0). This repository
contains no audio. The dataset citations are in [results/README.md](results/README.md).

## Citation

```bibtex
@misc{chuang2026csig,
  author       = {Fu-Kai Chuang},
  title        = {A Sample-Scale Error Inflates {CSIG}, {CBAK}, and {COVL} in Speech Enhancement Benchmarks},
  year         = {2026},
  howpublished = {\url{https://github.com/recklight/csig-cbak-covl}},
  note         = {v1.0.0},
  doi          = {10.5281/zenodo.25458764}
}
```

## License

The code of this repository is licensed under the MIT License ([LICENSE](LICENSE)),
except `third_party/metricganplus/`, which is adapted from SpeechBrain and keeps the
Apache License 2.0 ([third_party/metricganplus/LICENSE](third_party/metricganplus/LICENSE)).
The paper and the supplementary material in `paper/` are licensed under CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>).
Third-party code and models are described in [NOTICE](NOTICE):

- `third_party/mpsenet/model.py` is adapted from MP-SENet (MIT);
- `third_party/metricganplus/model.py` is adapted from SpeechBrain's MetricGAN+
  (Apache-2.0);
- `scripts/public_models.py` adapts parts of CMGAN (MIT).

Model weights, CMGAN's `compute_metrics.py`, pysepm, and the VB-DMD audio are not
included.

## Acknowledgment

The code and documentation of this repository were written with Claude Opus 5.5
(Anthropic), a large language model, through Claude Code. The same model ran the analyses
and made the GitHub and literature surveys by AI-assisted code inspection. The surveys
were not checked entry by entry by a person; each entry lists the commit and the lines
examined. The author reviewed all content and takes full responsibility for it.
