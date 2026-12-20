# GitHub survey and literature table

This folder holds the evidence for Section V-D and Table III of the paper and for
Supplementary Sections S6 and S7:

| File | Content |
|---|---|
| `github_survey_audit.csv` | The 47 repositories whose WSS divides frames by 32768, each pinned to a commit, with the lines of the division and of each call |
| `github_survey_excluded.csv` | The 53 repositories found by the same search whose WSS does not divide by 32768 |
| `literature.md` | Table III: ten VB-DMD papers from 2023 to 2025, their published scores, and the code their scale classification rests on |

The classifications were made by AI-assisted code inspection and were not verified
independently by hand. Every row gives the commit and line numbers, so each entry can
be checked.

## Search

- GitHub REST code search (`gh api search/code`), Python files, default branches, on
  2026-10-27 and again on 2026-10-28.
- Four queries were used; on 2026-10-28 each was run three times and the hits pooled,
  because the pages of code search are not stable. The counts were the same on both days:

  | Query | Files |
  |---|---|
  | `compute_metrics cleanFile enhancedFile` | 48 |
  | `winlength 32768 clean_speech` | 52 |
  | `clean_speech processed_speech 32768` | 52 |
  | `wss clean_speech processed_speech sample_rate` | 106 |

- Code search has limits, so 47 and 39 are lower bounds, and 39/47 describes these
  repositories only, not papers or users:
  - it indexes default branches only and excludes most forks;
  - it does not cover notebooks or other hosts (GitLab, Gitee, Hugging Face Spaces);
  - variants that divide outside WSS are not matched by the definition rule. D2Former's
    `compute_metrics_norm.py` is one: it divides the whole signal by 32768.

## Rules

- **Definition.** A hit file counts if it defines a function whose name contains `wss`
  and that function divides the frames by 32768.
  - All 106 hit files (in 100 repositories) define such a function; 51 files in 47
    repositories divide.
  - In the other 53 repositories (`github_survey_excluded.csv`), WSS does not divide.
    They hold:
    - SpeechBrain's `composite_eval.py` or a copy of it (38);
    - the pysepm port of VERSA (1);
    - other implementations (14).
  - The 53 were not examined further, and their callers were not audited.
- **Call mode**, read at the pinned commit:
  - *float*: the arrays come from soundfile, librosa, torchaudio, or torchcodec, or from a
    model's output tensor;
  - *16-bit*: they come from `scipy.io.wavfile.read` on 16-bit files, or are cast to int16;
  - *file*: `path=1` is used;
  - *none*: the default branch has no active call (imports only, or calls commented out).
- **Lineage**, by name only:
  - U: the upstream CMGAN and MP-SENet repositories;
  - C: a copy or modification of one of these projects, recognized by the project name in
    the repository name or in the path of the defining file;
  - O: another project that adopted the script.

## Result

- None of the 47 repositories is a GitHub fork.
  - They belong to 41 owners and hold 28 distinct versions (git blobs) of the defining file.
  - Lineage: U 2, C 15, O 30.
- Call modes:
  - float arrays: 39 repositories (U 2, C 14, O 23; 34 owners);
  - 16-bit arrays (the intended scale): 1 (`lab-emi/CleanUMamba`);
  - files: none;
  - no active call: 7.

## Columns

`github_survey_audit.csv`:

| Column | Content |
|---|---|
| `repo`, `owner`, `fork`, `parent`, `created` | GitHub metadata |
| `branch`, `commit`, `commit_date` | Default branch and the commit pinned on 2026-10-28 |
| `lineage` | `upstream` (U), `copy of upstream project` (C), `independent project` (O) |
| `wss_division` | File and lines where WSS divides by 32768 |
| `def_blob` | Git blob of the defining file (identical blobs mean identical files) |
| `calls` | Calling files and lines, with the lines where the audio readers appear in the calling file (found by text search; the flow from reader to call was not traced line by line) |
| `call_mode` | First pass (2026-10-27), kept for reference |
| `call_mode_audit` | Call mode after the audit at the pinned commit (2026-10-28); the result above uses this column |
| `float` | `True` if `call_mode_audit` is a float-array call |

The audit corrected four first-pass entries; the first pass had searched for calls by
the name `compute_metrics` only:

- three call with float arrays through other names:
  - `KhanhNguyen4999/cmgan_denoiser` (through `joblib.delayed`);
  - `Jokejiangv/CaSNet` (renamed `calculate_mos`);
  - `elexunix/ddpm-ss` (through `hearing_perception_metrics`);
- `lab-emi/CleanUMamba` calls its WSS with 16-bit arrays.

`dmlguq456/TF_Restormer` was found only on 2026-10-28: its function is named `_wss`, and
the first pass checked only functions named `wss`.

`github_survey_excluded.csv`:

| Column | Content |
|---|---|
| `repo`, `fork`, `commit` | Repository and default-branch commit (2026-10-28) |
| `files`, `blobs` | Hit files that define a function whose name contains `wss`, and their git blobs |
| `kind` | `SpeechBrain composite_eval.py or a copy`, `pysepm or a port`, or `other` |
