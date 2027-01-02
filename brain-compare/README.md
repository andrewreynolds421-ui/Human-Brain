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

## Stage 134: the reader trained on whole passages (17 Dec 2026)

`synthetic-connectome/scripts/long_reader.py` continues reader 0's GRU and output layer on 60-250 word passages of its
own books (word table frozen); runs `r134_long_reader` (half passages, half single sentences: best), `_more` (a quarter
single sentences), `_stream` (no sentence breaks), 5.3 h each on GitHub machines (`.github/workflows/long-reader.yml`,
this branch). Reader 0 read across sentence ends 0.72 nats/word WORSE; after training earlier sentences help (+0.067).
Test with `LONG_PT=<reader .pt> CTX=20 SFX=_x python features.py long`.

| new reader minus old | UTS03 | UTS02 |
|---|---|---|
| 1 word back | +0.016 (CI +0.007..+0.028) | +0.006 (n.s.) |
| 20 words back | +0.027 (+0.012..+0.040) | +0.003 (n.s.) |
| 50 words back | +0.038 (+0.021..+0.052) | +0.023 (+0.001..+0.044) |

New reader at 20 words back: 0.362 / 0.265 (English1000 0.368 / 0.306). The penalty for context is gone, but the match
is flat with context length, not yet rising as in the brain.

## Stage 134w: reader v2, books plus Simple English Wikipedia (18 Dec 2026)

`r134w_long_reader` continues `r134_long_reader` (`--init`) for 5.3 h on half book passages, half Simple English
Wikipedia articles (8M words; wiki_qa's test pages held out). Held-out Wikipedia next-word loss 5.36 -> 4.41 nats/word;
book passages with context unchanged (4.515 -> 4.537); single book sentences slightly worse (4.57 -> 4.65).

| reader v2 minus reader v1 | UTS03 | UTS02 |
|---|---|---|
| 1 word back | -0.009 (n.s.) | +0.001 (n.s.) |
| 20 words back | -0.000 (n.s.) | -0.006 (n.s.) |
| 50 words back | +0.003 (n.s.) | -0.004 (n.s.) |

Reading Wikipedia makes no difference to how well the reader matches the brain listening to stories.

### Memory networks re-adapted to each reader (Stage 134b/134w, 480k questions from the battery networks)

Average of real-book passage questions (1 to 7+ sentences), and mean battery error (lower is better):

| network | reader 0 (control) | reader v1 (books) | reader v2 (books + Wikipedia) |
|---|---|---|---|
| reading: passages / Wikipedia fill-in / SQuAD one | .395 / .596 / .313 | .427 / .564 / .321 | .417 / .564 / .329 |
| stories: passages / mean error | .383 / 2.53 | .429 / 3.67 | .403 / 3.68 |
| conversation: passages / mean error | .417 / 13.74 | .453 / 13.55 | .430 / 14.73 |

Reader v1 is the better of the two: it helps passage questions in all three networks. v2 only adds about a point of
SQuAD and is worse in conversation. Continuing a battery network at all (control) already costs some older scores.

### Closing the gap to the previous VEGA (20 Dec 2026)

A gentle continuation (LR0 5e-5, 240k questions, `r134g_*`) was worse on everything: the cost is under-adaptation to the
new reader, not forgetting. Training the new-reader networks longer (`r134L_*`, another 480k questions) halves the gap:

| mean battery error (lower is better) | previous VEGA | new reader, 480k | new reader, 960k |
|---|---|---|---|
| reading | 9.93 | 11.18 | 10.68 |
| stories | 2.78 | 3.67 | 3.03 |
| conversation | 12.98 | 13.55 | 13.56 |

At 960k: book-passage questions .429 / .423 / .447 (previous .406 / .386 / .433), SQuAD .317 (previous .294), Wikipedia
fill-in .592 (previous .677). Third round (`r134M_*`, 1.44M questions in all):

| | previous VEGA | new reader, 1.44M |
|---|---|---|
| reading: mean error / passages / SQuAD one / Wikipedia fill-in | 9.93 / .406 / .294 / .677 | 10.62 / .433 / .321 / .585 |
| stories: mean error (check set) / passages | 2.78 (2.47) / .386 | 2.89 (2.07) / .426 |
| conversation: mean error (check set) / passages | 12.98 (13.85) / .433 | 12.83 (13.59) / .453 |

Conversation now beats the previous VEGA, stories is level, reading is still behind on Wikipedia fill-in.

> Stage numbers: this branch's stages were renumbered on 29 Dec to avoid main's reward stages 137-139 (and the ears
> thread's 135-136): 8 thought slots = Stage 140, SQuAD practice runs (r136_*) = Stage 141, Wikipedia pages = Stage 142,
> question-word gain = Stage 143. Run names (r135_*, r136_*, r137_*, r138_*) keep their old prefixes: their networks
> are stored in the releases under those names.

## Stage 140: longer thinking, 8 thought slots instead of 5 (21 Dec 2026)

`WIDEN_HOPS=5 HOPS=8` carries the r134M networks into 8 slots, every weight in place (the decoder's output is unchanged;
the new slots start with ~2 % of the answer mix). Then 480k questions (`r135_*`).

| mean battery error / tests passed at 95 % | previous VEGA | new reader, 5 slots | 8 slots, untrained | 8 slots, trained |
|---|---|---|---|---|
| reading | 9.93 / 18 | 10.62 / 17 | 10.36 / 18 | 10.21 / 20 |
| stories | 2.78 / 19 | 2.89 / 17 | 2.60 / 18 | **2.52 / 19** |
| conversation | 12.98 / 8 | 12.83 / 9 | 12.85 / 8 | **12.49 / 10** |

Room to think helps at once (untrained column), and training adds more. Two more rounds (`r135b_*`, `r135c_*`):

| mean battery error / tests passed at 95 % | previous VEGA | round 1 | round 2 | round 3 |
|---|---|---|---|---|
| reading | 9.93 / 18 | 10.21 / 20 | **10.03 / 21** | 10.06 / 20 |
| stories | 2.78 / 19 | 2.52 / 19 | 2.32 / 19 | **2.25 / 20** |
| conversation | 12.98 / 8 | 12.49 / 10 | **12.09 / 9** | 12.24 / 10 |

Reading and conversation level off after round 2, stories still edges down. Best set: r135b_read, r135c_stories,
r135b_conv (reader v1, 8 thought slots). Still behind the previous VEGA: Wikipedia fill-in (.59 vs .68).

## Stage 142: Wikipedia fill-in back up on the 8-slot VEGA (26 Dec 2026)

Pages are already read like stories (the right sentence is found 97 % of the time); the miss was pointing at the word,
under-trained (train sample ~= test). From r136_squad80 (80 % reading batches), another 480k questions at 80 %:

| reading | previous VEGA | 8 slots (r135b) | usual 120k pages | 400k pages | 600k pages (round 2) |
|---|---|---|---|---|---|
| Wikipedia fill-in | .677 | .595 | .649 | .675 | **.680** |
| two pages | **.694** | .577 | .635 | .653 | .652 |
| mean error / passed 95 % | 9.93 / 18 | 10.03 / **21** | 10.11 / 18 | **9.92** / 18 | 10.05 / 18 |

More distinct pages is what helps. Best reading net: r137_wiki_more (level with the previous VEGA overall, fill-in
recovered; the two-page test, finding the right article, is still 4 points behind and stopped improving).

## Stage 143: the word-picker learns that the question's own words are not the answer (27 Dec 2026)

Two-page misses were not the article (right page 99.8 %, right sentence 97.7 %) but the word, worst for words said once.
`COPY_QIN=1`: one learned gain (starts at 0) on "this stored word is also in the question". From r137_wiki_more, 480k q:

| reading | previous VEGA | r137_wiki_more | control (no gain) | with the gain (r138_qin) |
|---|---|---|---|---|
| Wikipedia fill-in | .677 | .675 | .682 | **.772** |
| two pages | .694 | .653 | .655 | **.759** |
| SQuAD one / two | .294 / .278 | .310 / .285 | .303 / .286 | .314 / .295 |
| mean error / passed 95 % | 9.93 / 18 | 9.92 / 18 | 10.06 / 18 | **9.17 / 19** |

Words said once on the page: .61 -> .72. More rounds with the gain:

| reading | round 1 | round 2 | round 3 | round 4 |
|---|---|---|---|---|
| Wikipedia fill-in / two pages | .772 / .759 | .809 / .810 | **.842 / .851** | .840 / .849 |
| mean error / passed 95 % | 9.17 / 19 | 8.83 / 18 | **8.46 / 19** | 8.66 / 18 |

Levels off after round 3. Best reading net: r138c_qin (previous VEGA .677 / .694, error 9.93 / 18).

## Stage 144-145: the reward setting on the new VEGA, then training seeds (29 Dec 2026)

Stage 144: the best new nets (r138c_qin, r135c_stories, r135b_conv) trained 480k more questions with the best reward
setting from main (r137_gate_only: `DOPA=1 DOPA_ACT=0`), each with a no-dopamine twin. Reward adds nothing measurable:
reading 8.61 vs 8.51, stories 2.22 vs 2.24, conversation 12.74 vs 12.75 (error, dopamine vs twin).

Stage 145: `TRAIN_SEED` (lesson order and training draws only; `--seed` also picks the reader and stories) - three seeds
from each r144_dopa net, 480k questions:

| error / passed 95 % | previous VEGA | r144_dopa | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|---|
| reading | 9.93 / 18 | 8.61 / 18 | 8.25 / 17 | **8.23 / 17** | 8.31 / 17 |
| stories | 2.78 / 19 | 2.22 / 20 | 2.26 / 20 | **2.09 / 21** | 2.19 / 19 |
| conversation | 12.98 / 8 | 12.74 / 10 | **11.39 / 11** | 11.80 / 10 | 11.77 / 10 |

Seeds differ little; the extra training helps more than the seed. Wikipedia fill-in / two pages: .888 / .891 (all seeds).
Best: r145_s2_read, r145_s2_stories, r145_s1_conv.

## Baseline from 2 Jan 2027, and Stage 146

Andrew made the best Stage 145 seeds the baseline: **r145_s2_read** (error 8.23), **r145_s2_stories** (2.09, 21 passed),
**r145_s1_conv** (11.39, 11 passed), with reader v1 (r134_long_reader), 8 thought slots, the question-word gain on reading,
and gate-only dopamine. Stage 146 trains three new seeds of each (TRAIN_SEED 4-6, 480k questions, same settings).
(Main's senses work also used the numbers 143-145; run names keep the two apart.)

Stage 146 results (error / passed 95 %):

| | baseline | seed 4 | seed 5 | seed 6 |
|---|---|---|---|---|
| reading | 8.23 / 17 | **8.01 / 19** | 8.06 / 18 | 8.14 / 18 |
| stories | **2.09 / 21** | 2.14 / 19 | 2.19 / 19 | 2.06 / 21 (dev error worse: 1.78 vs 1.65) |
| conversation | **11.39 / 11** | 11.80 / 9 | 12.29 / 9 | 12.29 / 10 |

Reading seed 4: Wikipedia fill-in .894, two pages .908, SQuAD .337 / .304. Only reading improved, so the **new main VEGA**
(Andrew, 2 Jan 2027) is r146_s4_read + r145_s2_stories + r145_s1_conv: the app (vega_chat.NETS) and the battery
(eval/battery.json, baseline.json) now use them. App test build (vega-app-test.yml): all checks pass, runs/app_test_new_vega/.
