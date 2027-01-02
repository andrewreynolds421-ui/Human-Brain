# Stage 148: new links while the culture learns

Next step proposed in [Stage 147](stage-147-organoid-steps.md). Andrew was away; the project coordinator gave the go-ahead because it is a
reversible side-study run.

**Result: letting the culture grow new links did not help on any of the three tasks.**

![Results](../synthetic-connectome/results/organoid/stage148.png)

## The idea, and a check on it

Stage 147's gains came mostly when the right output group was the nearer one. The guess was that few links reach the
farther group. Counted in 8 spare cultures, that is only partly true: a spot has about 37 links into the nearer group and 23 into the farther one.

## What was built

`Culture.turnover()`: every 20 questions, excitatory links weaker than a fifth of the usual strength are dropped and as many new
ones sprout, with partners drawn by distance. Each cell keeps its number and total strength of inputs. The settings were the best of three on the
8 spare cultures (67.7 % right on two lessons, against 63.9 % without growth).

## Results (16 other cultures)

| | Fake dopamine + new links | Dopamine (Stage 147) | Dopamine + new links | Gain from new links (standard error) |
|---|---|---|---|---|
| Two lessons, % right | 49.9 | 62.6 | 63.2 | +0.6 (1.6) |
| Moving target, % of time on target | 24.7 | 36.4 | 32.9 | -3.5 (3.8) |
| An hour of Pong, % of balls hit | 24.2 | 26.6 | 28.5 | +2.0 (3.4) |

The gain seen on the spare cultures did not repeat. In the crossed cultures, which this was meant to help, the changes were +2.3 (2.6),
+1.5 (4.1) and +5.2 (4.5): all small and within chance. On Pong, dopamine with growth did not clearly beat fake dopamine with growth either: +4.4 (4.5).

## What holds learning back instead

`scripts/organoid_inside.py` measures where the output groups' input comes from after the two-lesson task (8 spare cultures):

| | From the right spots | From the wrong spots |
|---|---|---|
| As grown | 7.6 % | 7.9 % |
| Dopamine | 9.8 % | 6.6 % |
| Dopamine + new links | 10.5 % | 7.4 % |
| Wired by hand | 24.7 % | 0.7 % |

Dopamine moves the wiring the right way, but only about an eighth of the distance that hand-wiring covers. More than 80 % of the input
comes from cells that have nothing to do with the question. **Likely cause, not tested:** when dopamine arrives, it changes every link that was active in the last half
second or so, and most of those had no part in the answer.

## Limits

- Link replacement is very fast here: 5 to 10 times the whole set in 30 to 60 minutes. Real tissue takes days.
- The runs without growth are those of Stage 147, on the same 16 cultures. Those cultures have now been used in three stages.

## Charter checklist

1. General or narrow: a growth rule, not a score. 2. Brain reference: turnover of dendritic spines. 3. Training or design change: a design change,
tried after an hour of training levelled off low. It did not earn its place, so it stays off by default. 4. Learned or hand-written: as Stage 147. 5. Full and small brains: not yet.
6. Hardware: 4 cores, free. 7. Own networks: yes. 8. Honest measure: failure meant no gain over Stage 147, and that is what happened.

## Next

Make the tags pickier, so that only links that fired just before the answering cells get credit. The pairing window is now 20 ms.
The check is whether the right spots' share of input climbs well past 10 %.
