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
