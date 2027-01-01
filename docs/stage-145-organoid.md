# Stage 145: a VEGA modelled on lab-grown neurons and organoids on a chip

Andrew's ask (1 Jan 2027): "Could we try and build a version of VEGA that mimics Lab-Grown Neurons & Organoids on a
Chip?" Read as a software model of such cultures, not work with living tissue. **Side study.** Nothing in main VEGA uses it.

**Result: the simulated culture grows and fires much like a real one, but it does not learn the two games that real
cultures have been reported to learn.** Practice without answers does make it a little better at telling letters apart.

![Growth and results](../synthetic-connectome/results/organoid/stage145.png)

## What is built

`synthetic-connectome/synth/organoid.py`. About 1,000 cells on a 2 mm chip with 1,024 electrodes. Nothing is wired by
hand or taken from a connectome.

| Part | Reference |
|---|---|
| Neurites grow when a cell is too quiet and pull back when it is too active; cells connect where they overlap | Van Ooyen & Van Pelt 1994 |
| GABA excites early and inhibits later | Ben-Ari 2002 |
| Spiking cells, 80 % excitatory, AMPA/NMDA/GABA-A synapses, distance delays, short-term depression | Tsodyks & Markram 1997 |
| Spike-timing plasticity that keeps strengths uneven; synaptic scaling during growth | Bi & Poo 1998; Gilson & Fukai 2011; Turrigiano 1998 |
| Electrodes that make nearby cells fire and hear nearby cells | HD-MEA chips |

## Does it behave like a culture? (16 cultures)

| | Simulated | Real organoids |
|---|---|---|
| Development | sparse firing, then network bursts once wired | the same order ([Sharf et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9338020)) |
| Burst length | 134 ms | several hundred ms: **ours are too short** |
| Spiking lost with glutamate and GABA blocked | 62 % (sd 3) | 72 % (sd 29), same paper |
| Synapse strengths | strongest tenth hold 30 % of the total | a few strong links among many weak ones |

The first synapse rule gave nearly equal strengths (strongest tenth held 13 %), which real tissue does not show. It was
replaced with log-STDP. The pole task had already failed twice by then; the replacement was chosen on strengths and firing
rate, before any task was rerun. (First rule: strengthen by
0.008 x (0.45 - w), weaken by 0.010 x w, per pairing.) Files from the first rule are in `results/organoid/first_rule/`.

## Can it learn? Three lab experiments

**Pole balancing** ([Robbins et al.](https://www.biorxiv.org/content/10.1101/2024.12.07.627350.full.pdf)). Same loop, same
score (90th-percentile balance in a 15-minute cycle), same threshold definition. 16 cultures per round.

| | Real organoids, cycles counted as skilled | Round 1 | Round 2 | Round 3 (new synapse rule) |
|---|---|---|---|---|
| No training | 2.3 % | 3 % | 19 % | 0 % |
| Random pulses | 4.4 % | 0 % | 19 % | 0 % |
| Chosen pulses | **22.8 %** | 3 % | 19 % | 0 % |
| Chosen minus none, seconds (standard error) | | +0.42 (0.12) | +0.46 (0.56) | +0.16 (0.27) |

Round 1 kept every electrode layout (two per culture). Rounds 2 and 3 used the lab's rule of dropping layouts that never
balance 10 s. Round 1's 0.42 s is statistically clear but tiny, and did not hold up. Blocking glutamate, which abolished the
gain in the lab, did not hurt here (rounds 2 and 3), so what balancing there is does not come through the synapses. In
round 3 balancing got worse during the cycle (7.9 s to 5.3 s per try) unless plasticity was off (7.8 s to 7.9 s).

**Pong** ([Kagan et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182), DishBrain). Predictable pulses after a hit,
random ones after a miss, no reward. 16 cultures. Hits per rally went 0.36 to 0.34 with that feedback, no different from
silence, no feedback, plasticity off or never showing the ball. The paddle covers a quarter of the court, so about 0.33 is chance.

**Letters in unseen fonts** (after Brainoware, [Cai et al. 2023](https://www.nature.com/articles/s41928-023-01069-w)). Only a
linear read-out is trained. 8 cultures, chance 3.8 %.

| Read-out sees | Right |
|---|---|
| The plain 10 x 10 pixels, no culture | 63.7 % |
| The culture with glutamate blocked | 43.4 % |
| The culture after 10 minutes of letters, no answers given | 41.5 % |
| The culture after 10 minutes of scrambled letters | 40.2 % |
| The culture left alone for 10 minutes | 37.2 % |
| The culture, fresh | 37.0 % |

Practice helps by 4.5 points (se 0.7). Most of that (3.2) comes from being stimulated at all; 1.3 points (se 0.4) are
specific to real letter shapes. The culture is still a worse way to read letters than the plain pixels.

## Why it does not learn the games

`scripts/organoid_imprint.py` gives one electrode pair the pole task's whole dose. Those links end 8.5 points stronger than
in an untrained copy (se 1.2) and stay so 5 minutes later, so training does leave a mark. But the average synapse moves 47 %
in the same 20 minutes on its own, and about 100 % during the pole task. **Likely cause, not yet tested:** every spike pairing
changes the wiring, whether or not it mattered, so the lesson is lost in the drift.

## Limits

- 1,000 cells stand in for tens of thousands. Growth steps are not days. Synapse counts
  were still rising, more slowly, when growth was stopped at step 30.
- The pole's length is not printed in the paper. It was set so random pushing gives about the paper's 20.5 s threshold (ours: 20.2 s).
- The shape of the angle-to-pulse curve is fitted to three published points. The Pong paddle speed and court size are ours.
- Real recordings from the pole experiment are public (Zenodo 17684862) but this workspace cannot reach Zenodo, so
  the comparison uses published numbers only.
- The labs rest cultures 45 minutes between cycles and repeat; here each condition gets one cycle.

## Charter checklist

1. General or narrow: a learning substrate, not a test score. 2. Brain reference: developing human and mouse cortical tissue.
3. Training or design change: neither; a side study. 4. Learned or hand-written: wiring is grown. In the pole task the choice of
pulses is made by code outside the culture, as in the lab. 5. Full and small brains: no part in the plan yet. 6. Hardware:
4 cores, about 20 times faster than real time, no cost. 7. Own networks: yes. 8. Honest measure: the labs' own scores;
failure was defined as trained cultures doing no better than untrained ones, and that is what happened on both games.

## Next

Let dopamine decide which changes are kept. VEGA already has that rule (`learning/rstdp.py`). It aims at the
likely cause above: spike pairings would fade unless a reward follows. Same cultures, same tasks, same controls.

## Run it

From `synthetic-connectome/`: `python scripts/organoid_growth.py`, `organoid_imprint.py`, `organoid_letters.py`,
`organoid_cartpole.py --seeds $(seq 0 15) --layouts 1`, `organoid_pong.py --seeds $(seq 0 15)`, `organoid_figure.py`.
Cultures are grown once and cached. About 1.5 hours in all on 4 cores.
