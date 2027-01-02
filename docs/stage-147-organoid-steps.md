# Stage 147: small steps toward Pong for the simulated culture

Andrew approved this plan on 2 Jan 2027: two lessons at once, then a moving target, then Pong. Follows
[Stage 146](stage-146-organoid-dopamine.md). Still a side study.

**Result: the culture learns the first two steps. On Pong there are first signs of learning after an hour of practice, but
the evidence is weak and play is poor.**

![Results](../synthetic-connectome/results/organoid/stage147.png)

## Setup (`scripts/organoid_steps.py`)

Once a second one of four spots is pulsed and one of two output groups should answer. Dopamine follows each answer. The
strength and timing are those of Stage 146, with no new tuning. 16 cultures, tests with synapses fixed. In half the
cultures the pairing is crossed, so the right group is the farther one.

**Pong is changed from Stage 145.** There the culture was told the ball's height but never where its own paddle was. Here it is
told where the ball is relative to the paddle. The old and new Pong scores cannot be compared.

Each step was first checked by wiring the right links by hand; all three can be solved that way.

## Results

| Score | Coin flips | Untrained | Fake dopamine | Dopamine | By hand |
|---|---|---|---|---|---|
| Two lessons mixed, % right | 50 | 50.4 | 52.2 | **62.6** | 82.6 |
| Moving target, % of time on target | 25 | 22.1 | 24.2 | **36.4** | 70.4 |
| Pong, 30 min of training, % of balls hit | 21 | 18.0 | 22.9 | 24.3 | 63.1 |

Dopamine minus fake dopamine: lessons +10.5 points (standard error 1.9), target +12.2 (2.9), Pong +1.4 (2.3). Dopamine won in
15, 15 and 7 of 16 cultures. With glutamate blocked, all three trained scores fall back to the untrained level.

**One lesson after the other.** Lesson 1 reaches 71 % right, then falls to 60 % once lesson 2 is taught: about half of the gain is forgotten.

**An hour of Pong practice**

| | Balls hit | Against an hour of fake dopamine (standard error) |
|---|---|---|
| Fake dopamine, Pong only | 20.4 % | |
| Pong only | 26.6 % | +6.1 (3.8) |
| 30 min moving target, then 30 min Pong | 29.3 % | +8.9 (3.9) |

Two to three standard errors at most, from about 40 balls per culture, so this is a sign and not proof. Starting with the moving target was not
clearly better than the same hour of Pong alone: +2.8 (3.8). The moving target alone did not carry over to Pong: 22.3 % against 20.4 % with fake dopamine.

**Nearly all the gain is in the uncrossed cultures.** After target and Pong, those hit 40 % (23 % untrained). Crossed ones hit
18 % (13 % untrained, 17 % with fake dopamine). On the moving target: 50 % against 23 %. Hand-wiring is also weaker when crossed (45 % against 81 % on Pong).
**Likely reason, not tested:** dopamine can only change synapses that exist, and few reach the farther group.

## Limits

- The reward says whether each answer was right, worked out by code. It is richer than hit or miss alone, and a scaffold.
- One question a second, with tags cleared between questions. The game waits for the culture.
- These are our own games. They are not the published lab protocols, so scores cannot be set beside real cultures.
- The fake-dopamine control for the target-then-Pong arm had an hour of Pong, not target then Pong.

## Charter checklist

1. General or narrow: one rule across three tasks. 2. Brain reference: dopamine-gated plasticity. 3. Training or design change:
training only. 4. Learned or hand-written: skill learned, reward a scaffold. 5. Full and small brains: not yet. 6. Hardware:
4 cores, free. 7. Own networks: yes. 8. Honest measure: against fake dopamine and a hand-wired ceiling.

## Next

Let the culture grow new links while it learns. The growth rule exists from Stage 145 but is switched off after the culture matures.
That targets the crossed cultures directly.
