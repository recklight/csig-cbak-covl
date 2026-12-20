# Fixing the WSS scale in `compute_metrics.py` (CMGAN lineage)

The Python port of Loizou's `composite.m` distributed with CMGAN
(`src/tools/compute_metrics.py`) divides every WSS frame by 32768, i.e. it expects
16-bit sample values. Audio read as float in [-1, 1) (soundfile, librosa, torchaudio, or
a model's output) is divided a second time.

## Caller side (no edit to the script)

Hand float audio over on the 16-bit scale:

```python
metrics = compute_metrics(clean * 32768, enhanced * 32768, sr, 0)
```

Every other term is scale-free (PESQ aligns levels; LLR, SegSNR, and STOI are ratios), so
only WSS changes. On the VB-DMD test files, CSIG, CBAK, and COVL then agree with this
repository's intended-scale implementation to within 1e-9 (`scripts/check_upstream.py`).

## Script side

[`patches/compute_metrics_scale.patch`](patches/compute_metrics_scale.patch) applies to
`src/tools/compute_metrics.py` at CMGAN commit 39946005d9:

```bash
git apply path/to/csig-cbak-covl/patches/compute_metrics_scale.patch   # in the CMGAN clone
```

It converts integer PCM at read time, as MATLAB's `wavread` and `audioread` do, and drops
the division inside WSS:

```diff
     if path == 1:
         sampling_rate1, data1 = wavfile.read(cleanFile)
         sampling_rate2, data2 = wavfile.read(enhancedFile)
         if sampling_rate1 != sampling_rate2:
             raise ValueError("The two files do not match!\n")
+        data1, data2 = _pcm_to_float(data1), _pcm_to_float(data2)
     else:
         data1 = cleanFile
         data2 = enhancedFile
@@ def wss(clean_speech, processed_speech, sample_rate):
-        clean_frame = clean_speech[start : start + winlength] / 32768
-        processed_frame = processed_speech[start : start + winlength] / 32768
+        clean_frame = clean_speech[start : start + winlength]
+        processed_frame = processed_speech[start : start + winlength]
+
+def _pcm_to_float(x):
+    """Integer PCM to float in [-1, 1); float input is returned unchanged."""
+    if np.issubdtype(x.dtype, np.integer):
+        if x.dtype == np.uint8:
+            return (x.astype(np.float64) - 128) / 128
+        return x.astype(np.float64) / 2 ** (8 * x.dtype.itemsize - 1)
+    return x
```

With the patch, float arrays (`path=0`) and 16-bit files (`path=1`) both give the
intended-scale CSIG, CBAK, and COVL (differences below 1e-9; `scripts/check_upstream.py`
applies the patch to a temporary copy and checks this).

Without the patch, `path=1` is also wrong for 32-bit float WAV files:
`scipy.io.wavfile.read` returns float32 for them, and WSS divides again.

## Reporting

- Name the implementation and how it was called: file or array, dtype, and scale.
- When comparing with published numbers, check which scale they used. On VB-DMD, rows
  scored by the CMGAN-lineage script on float input lie 0.07 to 0.18 (CSIG) and 0.09 to
  0.15 (CBAK, COVL) above the intended scale, depending on the system and its output level.
- The noisy and MetricGAN+ rows that comparison tables usually copy
  (3.35 / 2.44 / 2.63 and 4.14 / 3.16 / 3.64) are at the intended scale.
