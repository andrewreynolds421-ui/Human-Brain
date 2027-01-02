# Stage 149: does dopamine credit the wrong links, and does fixing that help?

Next step proposed in [Stage 148](stage-148-organoid-growth.md). Andrew was away; the project coordinator gave the go-ahead because it is a
reversible side-study run.

**Result: the suspicion about credit is right, but it is not what holds learning back. Even perfect credit, handed out by code,
leaves the culture at the same 66 %.** Nothing beat Stage 146's rule, so the rule is unchanged and no final test was run.

## Where the credit goes (`scripts/organoid_credit.py`)

Two-lesson task, 8 spare cultures. When dopamine arrives, 94 % of the credit inside the group that answered sits on links that
do not come from the spot just pulsed. Some of those may be relays that carried the signal on, so 94 % is an upper limit.
Over the whole culture, 95 % of the credit lies outside the two output groups.

## Attempts (8 spare cultures, two lessons, % right)

Untrained 51.7, wired by hand 85.1. Dopamine strength was scaled so that a typical tag has the same effect under each pickier rule.
For the wider tag the scaling was estimated, not measured.

| Rule | Right | Against the old rule (standard error) |
|---|---|---|
| **Old rule** (pairs within about 20 ms) | **66.2** | |
| Pairs within 10 ms | 60.8 | -5.4 (3.4) |
| Pairs within 5 ms | 59.6 | -6.6 (1.7) |
| The reverse order takes credit away | 59.3 | -6.9 (2.8) |
| Both, 10 ms | 58.3 | -7.9 (3.0) |
| Both, 5 ms | 52.2 | -13.9 (3.9) |
| Only unusual tags count | 65.0 | -1.2 (2.6) |
| Wider, 40 ms | 64.5 | -1.7 (2.8) |
| A third of the strength, three times the practice | 64.2 | -2.0 (2.9) |
| Same strength, three times the practice | 66.7 | +0.6 (3.2) |
| **Perfect credit**: code wipes every tag except on links from the pulsed spot into the two groups | 66.1 | -0.1 (2.0) |

Pickier tags make learning worse, and more practice does not help. With perfect credit the right spots' share of input, minus the
wrong spots', rises from 2.6 to 8.3 points (24.0 when wired by hand), yet the score does not move.

## What this means

Four changes in a row, new links, pickier tags, more practice and perfect credit, all end near 65 %. The ceiling is real and its
cause is not known. One thing that is ruled out is a task that cannot be solved: wiring by hand gets 85 %.

## Limits

- These are comparisons on the 8 spare cultures, so differences under about 6 points could be missed.
- Perfect credit cuts out relays too. It shows that direct links alone, well credited, are not enough under this rule.
- Only the two-lesson task was used.

## Charter checklist

1. General or narrow: a learning rule. 2. Brain reference: spike-timing windows and dopamine-gated tags. 3. Training or design change:
both tried; neither helped. 4. Learned or hand-written: perfect credit is a test only, not a rule to keep. 5. Full and small
brains: not yet. 6. Hardware: 4 cores, free. 7. Own networks: yes. 8. Honest measure: failure meant no gain over the old rule, and that is what happened.

## Next

Suggested: pause here and keep the work as a record. If it is picked up again, start by looking at which questions the
trained cultures get wrong, before changing the rule once more.
