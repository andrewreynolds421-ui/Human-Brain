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

# Stage 138: the ears learn to spell what they hear (reading along) (22 Dec 2026)

`scripts/ears_spell.py`, workflow `ears-spell.yml`. Andrew: train the ears "along with seeing the word itself". The ears
hear whole utterances with their text in view and learn to write them letter by letter (CTC; started from the Stage 135
word belt). Each test word is then spelled and looked up among the 26,865 words VEGA can read (nearest spelling).
12 held-out stories as always. One GitHub machine, 290 minutes each.

| trained on | passes | letter error | heard words looked up right | words never heard, looked up right |
|---|---|---|---|---|
| 72 stories, 10 h | ~45 | 41 % | 28 % | **8 %** |
| + LibriSpeech train-clean-100, 110 h | ~1 | 39 % | 24 % | 10 % |
| same, continued | ~2 | 36 % | 29 % | 14 % |
| same, continued | ~3 | 36 % | 29 % | 14 % (plateau) |
| (Stage 136 whole-word route, for comparison) | | | 55 % | 0 % |

Story questions (Stage 137's 720) with the spelled words: 2.5 % right (stories speller), 2.9 % (LibriSpeech, 2 passes);
whole-word route 5.8 %; reading 36.9 %.

- Reading along gives VEGA its first way to hear words it never heard: 8-10 % of them come out right, against none
  by the whole-word route.
- For words it has heard, spelling is worse than the whole-word route (24-28 % vs 55 %), so the story questions get
  worse with spelling alone.
- 100 hours of audiobooks in one pass already beat 10 hours in 45 passes on letters and on new words: more hearing
  helps. A second pass improved every measure again (never-heard words 10 -> 14 %); a third changed nothing (plateau).
- Next: use both routes together, as readers do (whole words when known, spelling for new ones: the dual-route
  model of reading, Coltheart et al. 2001).

# Stage 139: both routes together (dual route) (23 Dec 2026)

`ears_spell.py dual`, run `dual1`. For each heard word: the whole-word route's log p(word | sound) (Stage 136, retrained
on the same A1 and belt as the speller) and the edit distance from the spelled letters (LibriSpeech speller, 2 passes)
to each of the 26,865 readable words. Two ways to mix, chosen on the 6 dev stories: a sum (log p - beta x distance) or
a gate (whole word when log p >= g, else spelling). The dev stories picked the gate, g = -4 (the edge of the grid tried).

| 12 test stories | all words | words heard in training | words never heard | story questions right (720) |
|---|---|---|---|---|
| whole words only | 52.3 % | 53.9 % | 0 % | 3.9 % |
| spelling only | 32.0 % | 32.6 % | 13.2 % | 2.9 % |
| **both (gate)** | **54.6 %** | **56.0 %** | **11.6 %** | **7.4 %** |
| reading the text | | | | 36.9 % |

- Both routes beat either alone on every measure: spelling also corrects some known words the whole-word route
  confuses, and new words go from none to 1 in 9. The answer word is heard right 40 % of the time (whole words 34 %).
- Story questions nearly double (3.9 -> 7.4 %) but stay far below reading (36.9 %): most words are still misheard.
- Next: a larger gate threshold grid; more varied speech (more LibriSpeech hours); self-supervised A1 (survey).

# Stages 140-141: more speech, and self-taught ears (26 Dec 2026)

Andrew: "lets do both". `ears_spell.py prep_shard` (LibriSpeech train-clean-360 in 6 pieces), `ears_ssl.py`,
workflow `ears-more.yml`. Same 12 held-out stories, 270-290 min per pass on one GitHub machine.

| speller | letter error | heard words looked up right | never-heard words looked up right |
|---|---|---|---|
| Stage 138, 100 h, 2 runs (`libri2`) | **36 %** | **29 %** | **14 %** |
| Stage 140, 460 h with text, 3 runs | 37 % | 23 % | 13 % |
| Stage 141, self-taught on 460 h without text (1 run), then 100 h with text, 2 runs | 40 % | 27 % | 12 % |

- Self-taught ears: guessing the sound category (of 100) of hidden 150 ms stretches, they got to 44 % right
  (the commonest category is 2.5 %), so they did learn the structure of speech. But starting the speller from them
  made it slightly worse, not better, at the same text and time.
- 4.6 times more read-aloud speech did not help either after 3 runs (about 0.6 passes over it).
- Both point to the same bottleneck: the frozen A1 (Stage 135, learned on the stories only) and a small belt, not the
  amount of speech. The best ears stay Stage 138 `libri2` + the Stage 139 dual route.

# Stage 143: the ears joined to VEGA - raw sound in, VEGA's words out (27 Dec 2026)

`scripts/hear.py` (one 11 MB file `ears_vega_s0.pt`: A1, speller, whole-word link), run raw1 (52069593367).
No transcript and no word timings: the ears split the sound at pauses, the speller's spaces mark the word edges,
and both routes (Stage 139) pick VEGA's words. In the app: "Hear a sound file" (Stories / Read a page).
Same 720 questions on the 12 held-out stories, VEGA's reading network:

| VEGA was given | right | answer word heard |
|---|---|---|
| the story's text (reading) | 36.9 % | |
| heard, word edges from the dataset's timings (Stage 139) | 7.4 % | 40 % |
| **heard from raw sound only (Stage 143)** | **2.5 %** | 36 % |
| a different part of the story (chance) | 1.5 % | |

- From raw sound the ears write 93 words for every 100 said; word error rate 75 % against the transcript.
- The answer word is still heard about as often (36 % vs 40 %), but VEGA finds it far less often (7 % vs 18 % when it
  was heard): the heard "sentences" are cut at pauses, not where sentences end, and with wrong words in between the
  reading network rarely finds the right place. Better ears (fewer wrong words) are the main need.
