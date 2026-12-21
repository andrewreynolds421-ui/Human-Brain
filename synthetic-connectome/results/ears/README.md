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

# Stage 136: the ears speak the reader's language (21 Dec 2026)

`scripts/ears_reader.py`. The Stage 135 belt (network 0) gets a new last layer that ends in the reader's own
128-number word vector, trained 10 passes (softmax over cosine similarity to the reader vectors of the 4,108
readable words heard at least twice). The reader (the app's `reader_s0` with its 5,000 grown words) is not changed.
Tested on the 12 held-out stories (storytellers never heard). `hear2read_s0.json`.

| test | result |
|---|---|
| heard word -> nearest of all 26,865 words VEGA can read | **55 % right** (top-10: 72 %) |
| same, choosing among the 1,109 Stage 135 words | 56 % (the Stage 135 word classifier: 68 %) |
| words VEGA can read but never heard (757 words) | not recognised (top-10 0.3 %); right word's median rank 5,840 of 26,865 (chance 13,433) |

**Listening to a story.** The reader reads each held-out story from what the ears heard instead of from the text;
next-word loss in nats per word (lower = it follows the story better):

| the reader gets | loss |
|---|---|
| the text | 6.93 |
| **the heard vectors** | **7.44** |
| the heard vectors snapped to the nearest word | 7.71 |
| nothing (every word unknown) | 10.30 |

Hearing closes 85 % of the gap between hearing nothing and reading the text.

**Brain check (UTS03, top-10 % reliable voxels).** The reader's state after the last 20 words:

| reader driven by | all reliable | STS bank | middle temporal | inferior parietal | Broca (pars triangularis) | precuneus |
|---|---|---|---|---|---|---|
| speech rate only | .199 | .194 | .113 | .103 | .110 | .126 |
| ears' word vector alone (no reader) | .211 | .237 | .135 | .104 | .119 | .111 |
| **heard speech** | **.278** | .242 | .163 | .160 | .179 | .148 |
| text | .335 | .290 | .212 | .213 | .249 | .216 |

(Regions: both hemispheres, voxels with noise ceiling > 0.3.) Passing heard words through the reader lifts the
match in the higher language areas well above hearing alone; about half the gap to reading the text remains, and
it is largest where meaning is built (parietal, Broca, precuneus) - the cost of the 45 % of words misheard.

# Stage 137: answering questions about a story VEGA heard (21 Dec 2026)

`scripts/ears_listen.py`, `listen_s0.json`. 720 fill-in-the-blank questions from the 12 held-out stories, made exactly as
VEGA's Wikipedia reading test makes them (5-20 utterances, cut at pauses of 0.25 s; one utterance with a content word
replaced by "what"; VEGA must find where it was said and copy the word). The app's reading network, unchanged, answers.
The question is given as text; the story is given three ways.

| the story given as | right | found the right utterance |
|---|---|---|
| the transcript (reading) | **36.9 %** | 85 % |
| what VEGA's ears heard (each word = the reader word the ears chose) | **5.8 %** | 45 % |
| a different part of the story (control) | 1.5 % | 9 % |

- Only 33 % of the answer words were heard right (content words are rarer and harder than the 55 % average), and only
  50 % of all words in these passages. When the answer word was heard right, VEGA answered 16 % right (reading: 37 %):
  the misheard words around it also make the utterance harder to find.
- Reading these speech transcripts (37 %) is already harder for VEGA than Wikipedia pages (56-68 %): spoken stories
  are looser than written text.
- Verdict: VEGA can answer some questions about a story it heard, clearly above the control, but hearing is the
  bottleneck - it mishears half the words.

**Top-down help (Stage 137b, negative).** `ears_reader.decode`: each heard word picked by log p(ears) + lam x log p(reader's
next-word prediction, given the words picked so far in the utterance), from the ears' top 50. Words right among readable
words on the 6 choice stories: lam 0: 54.3 %, 0.3: 54.3 %, 0.6: 51.4 %, 1.0: 45.4 %. The reader's expectation does not
help: on spoken stories it predicts the next word poorly (6.9 nats a word, about 1 in 1,000), too weakly to correct the
ears. Not used.
