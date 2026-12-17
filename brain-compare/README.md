# VEGA vs the real brain

Does VEGA's reader carry the same information as a real person's cortex while they take in a story? This folder
measures it with **encoding models**: VEGA reads the transcript of a story word by word, and a linear map per brain
spot is fitted to predict that spot's fMRI signal from VEGA's activity. The score is the correlation between
predicted and measured activity on a story never used for fitting. VEGA is never trained on brain data; the brain is
only the yardstick (CHARTER.md: brain as reference, honest measures).

Write-up with the dataset catalogue, results charts and the step-by-step plan:
https://claude.ai/artifact/RGXy6VaW91mCaqWnKkC8aq

## Data

LeBel, Wagner, Jain, ... Huth (2023), *A natural language fMRI dataset for voxelwise encoding models*, OpenNeuro
[ds003020](https://openneuro.org/datasets/ds003020) (CC0). 84 spoken stories (podcast monologues), word timings
(TextGrids), preprocessed cortex responses. Listeners UTS01-03 heard all 84 (about 16 h each). The held-out story
`wheretheressmoke` was heard 10 times, which gives each spot's noise ceiling. Downloads come straight from the
OpenNeuro S3 bucket (`https://s3.amazonaws.com/openneuro.org/ds003020/derivatives/...`), which cloud sessions reach.

## Pipeline (all CPU, 4 cores)

| step | script | time |
|---|---|---|
| word features (VEGA readers, controls, English1000, speech rate) | `features.py [low eng1000 awake random night_words night_all]` | ~1 min per reader |
| brain responses into voxel blocks + noise ceiling | `brain_y.py UTS03` (`HALF=1` stores float16) | ~1 min, 11 GB (5 GB half) |
| ridge fit per voxel, test on held-out story | `fit.py UTS03 awake_h` (join sets with `+`) | 2-6 min per model |
| region names (FreeSurfer Desikan-Killiany via the dataset's pycortex transform) | `regions.py` | seconds |
| summary, 95 % intervals, paired differences, region table | `report.py UTS03` | ~3 min |

Paths assume a cloud session laid out as in these scripts (`/home/claude/...`: `vega/` holds the app bundle's
`reader_s0.pt`, `grown_vocab_s0.pt`, `reader_vocab_s0.txt` and `code/`; `vega/night/` the Stage 132 readers
`n132_words.pt`, `n132_all.pt` from release `models-archive`; `dl/lebel/` the dataset files).

Method details: VEGA's reader (`grow_vocab.read`, the fused GRU exactly as `hippo_events` reads) gives 256 units after
reading the last N words (N = 20 unless `CTX` is set). Word features are Lanczos-downsampled to the 2 s volumes with the
dataset's own timing convention (simulated TRs of 2.0 s, sound at 10 s, first 10 and last 5 volumes trimmed), z-scored
per story and delayed 1-4 volumes. Ridge strength is chosen per voxel on 15 held-out training stories, then refit on all
83. Timing and TextGrid parsing are re-implemented here (no code from the dataset repository is run).

## First results (17 Dec 2026)

Mean correlation over each listener's 10 % most reliable cortex spots, held-out story:

| features | UTS03 | UTS02 |
|---|---|---|
| English1000 (dataset authors' word features, outside yardstick) | 0.368 | 0.306 |
| VEGA reader, 1 word back | 0.348 | 0.272 |
| VEGA reader, 20 words back (as VEGA reads) | 0.336 | 0.263 |
| VEGA reader, 50 words back | 0.322 | 0.246 |
| VEGA reader after Stage 132 all-nights | 0.339 | 0.260 |
| VEGA word vector alone | 0.318 | 0.237 |
| same reader, random weights | 0.273 | 0.178 |
| speech and word rate only | 0.197 | 0.135 |

Full numbers (95 % intervals, paired differences, per-region scores): `results/UTS03_summary.json`, `results/UTS02_summary.json`.

* Training matters: the trained reader beats its random-weight copy in both listeners.
* More context makes the match worse (1 word back best, 50 worst), unlike the brain, which integrates over paragraphs.
* Stage 132 nights leave it unchanged; English1000 still leads and VEGA adds nothing significant on top of it.
* The map is the language network: superior temporal sulcus and gyrus, Broca's area, middle temporal and angular gyri,
  precuneus; near zero in primary visual cortex.
