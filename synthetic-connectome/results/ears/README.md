# Stage 135: VEGA's ears (first results, 21 Dec 2026)

Code: `synth/cochlea.py` (fixed cochlea), `scripts/ears.py` (learned A1, word sounds), `scripts/ears_brain.py`
(features for the brain check, fitted with `brain-compare/fit.py` from PR 4). Runs: `runs/ears_*` (GitHub Actions,
workflow `.github/workflows/ears.yml` on this branch).

## Hearing words from storytellers it never heard

84 spoken stories (LeBel et al. 2023), 12 held out whole (their storytellers are never heard in training), 6 for
choosing settings. Vocabulary: the 1,109 words heard at least 10 times in training (86 % of the words spoken in the
test stories). A word is cut out of running speech using the dataset's word timings, with 50 ms either side.

| ears | top-1, network 0 / 1 | top-5 |
|---|---|---|
| cochlea + learned A1 + belt (full) | **67.9 / 67.6 %** | 89 % |
| cochlea + belt (no A1) | 64.8 / 64.4 % | 88 % |
| cochlea + random A1 + belt | 60.9 / 61.2 % | 86 % |
| sounds paired with the wrong words (control) | 6.8 / 6.8 % (= always the commonest word) | 21 % |
| random A1, 40 epochs instead of 20 | 59.8 / 59.8 % (longer training did not help) | |

People recognise words cut out of fluent speech only about half the time (Pollack & Pickett 1964), though
they choose from their whole vocabulary, not 1,109 words, so the numbers are not directly comparable.

## Brain check (listener UTS03, held-out story, mean r over the 10 % most reliable voxels)

| features | all reliable | left Heschl's gyrus (A1) | left STS bank | left middle temporal |
|---|---|---|---|---|
| speech rate (words + speech sounds per volume) | .199 | .360 | .222 | .118 |
| cochlea (64) | .104 | .383 | .112 | .052 |
| learned A1 (128) | .106 | .382 | .103 | .051 |
| random A1 (128) | .164 | **.425** | .181 | .088 |
| belt word vector, full ears (256) | .211 | .344 | **.256** | **.139** |
| belt word vector, random-A1 ears | .214 | .357 | .236 | .134 |
| (VEGA's reader, from PR 4, for reference) | .348 | | | |

- The order along the brain's hierarchy is right: sound-level features fit primary auditory cortex best, the
  word-level belt fits the STS and middle temporal gyrus best.
- The learned A1 is not more brain-like than the cochlea, and random A1 cells fit better than either.
- Hearing words adds little to the brain match beyond speech rate (.220 with speech rate added); VEGA's reader,
  which knows what words mean, fits far better (.348).
