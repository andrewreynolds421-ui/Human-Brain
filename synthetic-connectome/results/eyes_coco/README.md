# Stage 142: VEGA's eyes on COCO photos, joined to VEGA's reader (26 Dec 2026)

`scripts/eyes_coco.py`, workflow `eyes-coco.yml`, run e1 (51878902469). 118,287 COCO photos (112 px, eyes see 96 px),
5 descriptions each, read by VEGA's frozen reader. One GitHub machine per condition, 280 minutes each.
Tests: the 5,000 COCO val photos, never seen.

| condition | photo for a description, of 1,000: top 1 / top 5 | naming the objects (mean AP, 60 kinds) |
|---|---|---|
| eyes trained with words three times as long (run e4) | **8.0 % / 26.0 %** | **0.27** |
| eyes trained with words for twice as long (run e3: e1 continued 280 min) | 7.1 % / 23.6 % | 0.24 |
| eyes self-taught first (280 min, no words), then words (`ssl_ground`, run e2) | 5.5 % / 19.7 % | 0.22 |
| eyes trained with words (`ground`, ~8 passes) | 4.8 % / 16.0 % | 0.19 |
| eyes left random, only the links trained | 1.6 % / 5.6 % | 0.07 |
| descriptions paired with the wrong photos | 0.1 % / 0.5 % (chance 0.1 %) | 0.04 (chance 0.04) |

- The eyes learn to put VEGA's words to things: best named are person (0.85), tennis racket, airplane, bus, pizza,
  table, toilet; worst are small things (scissors, mouse, remote, parking meter). 20 of the 80 kinds are not yet
  named because their word is not among the 4,176 words the eyes were taught, or VEGA can't read it as one word.
- For scale, CLIP-sized models reach about 30-60 % top 1 on this test with millions of photos and far larger nets;
  this is a small own network after 8 passes on one CPU machine.
- Self-taught first (two glances at a scene, no words; 1.06 M glances), then the same words training: better on every
  test (top 5 16.0 -> 19.7 %, naming .19 -> .22; biggest gains train +.28, cat +.22, elephant +.20). But it had twice
  the machine time. The fair control (run e3: words-only eyes continued for another 280 min, same total time) beats it
  on every test. Verdict: at equal machine time, looking without words first does not help here; time spent with words
  helps more. A third block (e4) still improves everything, more slowly (+0.9 top 1, +0.02 naming).

# Stage 144: the eyes joined to VEGA (27 Dec 2026)

`scripts/see.py`, run see1 (52070033950), eyes from e4. A photo goes in; out come the 8 words that stand out most for
it (each word's score minus its usual score over 3,000 photos). In the app: "Look at a picture" (Stories / Read a page).

Picture questions: 1,000 held-out photos; one person's description with the name of an object in the photo replaced
by "what"; VEGA's reading network (the app's) fills it in from

| VEGA was given | right |
|---|---|
| the 8 words its eyes saw in the photo | **4.4 %** |
| the 8 words its eyes saw in another photo (chance) | 0.2 % |
| the photo's other 4 descriptions (reading about it instead) | 27.9 % |

- The object's name is among the 8 words seen 28 % of the time; when it is, VEGA picks it 15 % of the time. The
  reading network was trained to copy from sentences, not from a list of words, so it often picks another seen word.
- Examples: "a man running towards a ball with a tennis what" - seen "tennis racket man serve court ..." -> racket;
  "a what tower behind a building" - seen "clock tower ..." -> clock.
- Next: say what is seen as sentences VEGA's reader knows, or train the reading network on seen words.

# Seed batches (Andrew, 29 Dec: "take the best seed from this batch, run another batch with that version as the baseline")

Each batch: 4 machines continue the same eyes for 280 min, each with its own seed (order and crops of the photos).
The best is picked on val photos 1-2,000 (mean top 5, both directions) and reported on photos 2,001-5,000.

| batch | started from | picked | picked on 2,000 | reported on 3,000 | full test top 1 / top 5 / naming |
|---|---|---|---|---|---|
| b1 | e4 | seed 2 (others .263-.273) | .284 | .277 | 8.5 % / 28.3 % / .276 |
| b2 | b1 seed 2 | seed 1 (others .274-.281) | .286 | .287 | 9.5 % / 28.9 % / .285 |
| b3 | b2 seed 1 | seed 1 (others .288-.291) | .297 | .301 | 9.8 % / 30.0 % / .288 |
| b4 | b3 seed 1 | seed 1 (others .295-.299) | .307 | .295 | 10.2 % / 30.1 % / .288 |

Seeds differ by 1-2 points. Batches 2 and 3 each gained about a point; batch 4 gained nothing on the photos held for reporting
(.295 vs .301; the full test is level, 30.1 vs 30.0 % top 5), so the batches stopped there.
Batch 4's seed 1 (picked by the rule, on photos 1-2,000) became the eyes in the app (run see2).
From e4 to the end of the batches, 4 more blocks of 280 min: top 1 8.0 -> 10.2 %, top 5 26.0 -> 30.1 %, naming .27 -> .29.

Picture questions with the batch-4 eyes (run see2, 1,000 questions; seed 1 draws a different question set than see1, so compare loosely):
seen words 5.6 % right (see1: 4.4 %), the text 30.1 % (27.9 %), another photo 0.5 % (0.2 %); answer among the 8 seen words 33.7 % (28.4 %).
