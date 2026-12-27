# Stage 137: a VEGA with reward and punishment (the dopamine circuit trains the language networks)

Andrew's ask (21 Dec 2026): "There should also be a version with a reward system", one like the mesocorticolimbic
circuit. That circuit already exists in the spiking model (`synth/basal_ganglia.py`, `DopamineSystem`, Stages 25-31):
64 SNc/VTA dopamine cells, a reward input, a lateral habenula -> RMTg punishment input, and a striosomal critic that
learns to predict the reward. Its dopamine signal trains the spiking model's synapses (`learning/rstdp.py`), and since
Stage 130 it also chooses VEGA's lessons. It has never trained the reading, memory and answer networks. Those networks
learn by correction only (CHARTER.md, brain-region table). Stage 96 gave them reward once, as a policy gradient on hard
recall choices, and it hurt (12.9 % mean bAbI error with correction, against 10.4 % with correction alone).

## What is built

`DOPA=1` in `scripts/hippo_events.py`, with the circuit in `scripts/dopamine.py`. Every lesson:

| Part | Brain reference | What it does |
|---|---|---|
| Reward and punishment inputs | Lateral hypothalamus / PPTg reward input; lateral habenula -> RMTg punishment input (Matsumoto & Hikosaka 2007; Jhou et al. 2009) | The answer VEGA actually says, marked as the tests mark it: right = reward, wrong = punishment |
| Critic | Striosomes and ventral striatum (nucleus accumbens) (Gerfen 1984; O'Doherty et al. 2004) | Reads the prefrontal state the answer comes from and how sure the answer is, and predicts the chance of reward. It learns from the language networks; they do not learn to please it |
| VTA dopamine | Schultz, Dayan & Montague 1997 | delta = reward - prediction. A burst when better than expected, a pause when worse. The pause is 0.9 as deep as the burst, as the spiking DopamineSystem measures (+1 for an unpredicted reward, -0.9 for an unpredicted error) |
| Mesocortical and mesolimbic gating | Dopamine-gated plasticity in cortex and hippocampus (Reynolds et al. 2001; Lisman & Grace 2005; Fremaux & Gerstner 2016) | Each lesson's correction is weighted by 1 + abs(delta), with the batch mean kept at 1. Surprises are learned more, outcomes it already predicted less. The overall learning rate is unchanged |
| D1 "go" and D2 "no-go" | Frank 2004; Shen et al. 2008 | The answer it said is pushed up by a burst and down by a pause (weight 0.3). A confident wrong answer is punished directly, which correction alone does not do |

Correction stays. This differs from Stage 96 in three ways: reward acts on the answer said rather than on each recall
step, recall stays soft, and dopamine scales learning instead of replacing it.

**Stand-ins (stated):** a rate copy of the circuit, not the spiking cells (a brian2 run takes several seconds per lesson,
for 60,000 lessons). The critic is a small two-layer network, not a three-factor striosome. The gain of 1 and the push
weight of 0.3 are round numbers, not fitted. Dopamine moving from the outcome to the cue (temporal difference within a
question) is not modelled; the critic's prediction stands in for the cue response.

The results file gets a `dopamine` section, one row per 1,000 steps: accuracy, the critic's prediction, its Brier score,
the mean burst on reward, the mean pause, and the largest lesson weight. If the circuit works as in the brain, the burst
on reward shrinks as the critic learns to predict success (Schultz 1998), while errors still cause a pause.

## Runs

These are the same as `o133_read` (from `s130_random`, plus 960,000 questions, wiki, SQuAD, new names, random lessons),
so `o133_read` is the seed-0 control. The code without `DOPA` is unchanged: with no weights, the weighted losses equal the
old means.

| Run | Seed | What |
|---|---|---|
| r137_reward | 0 | full circuit |
| r137_reward_s1 | 1 | full circuit, second seed |
| r137_control_s1 | 1 | no dopamine (seed-1 control) |
| r137_gate_only | 0 | gating only, no D1/D2 push (`DOPA_ACT=0`) |

About 3.3 h each, on four free GitHub machines at once.

**Local smoke test** (1,600 questions, 40 test items per kind, a stand-in wiki made from book paragraphs): it ran from
start to finish. The critic predicted 81 % against 76 % actually right; mean burst on reward +0.14, mean pause -0.59,
largest weight 1.69.

## Checklist (CHARTER.md)

1. **General or narrow?** General. It changes how every lesson is learned and adds no test-specific part.
2. **Brain reference?** The mesocorticolimbic dopamine system: VTA, nucleus accumbens and striosomes, lateral habenula,
   D1/D2 striatum. The table above lists the references.
3. **Training or a design change?** Training. The charter lists reward among the training methods to try before
   changing the design. The networks keep the same shape; only how they learn changes. The critic sits outside them.
4. **Learned or hand-written?** Learned. The critic learns what to expect. The reward is the test's own right or wrong
   mark, the same one correction uses.
5. **Full brain and small brains?** Yes. The circuit is the same at any size, and a small brain can carry its own.
6. **Hardware and money?** Free GitHub machines. The critic is small (a 64-unit layer) next to the networks it watches.
7. **Its own networks?** Yes.
8. **Honest measure?** The fixed battery and the o133 tests: bAbI tasks passed, mean error, wiki cloze, two pages,
   SQuAD, new names. **Failure:** the reward runs are no better than both controls (seed 0 `o133_read`, seed 1
   `r137_control_s1`) on wiki and SQuAD, or they lose more than 2 points on the battery.

## Results (26 Dec 2026)

Four runs, all finished, 960,000 questions each. Test sets: bAbI 20 tasks + nested containers, 1,000 wiki items per
kind, 2,000 SQuAD items per kind (one point is about one standard error on SQuAD).

| Run | bAbI mean error | tasks passed | wiki cloze | two pages | SQuAD one | SQuAD two | new names | minutes |
|---|---|---|---|---|---|---|---|---|
| o133_read (control, seed 0) | 9.93 % | 18 | 67.7 % | 69.4 % | 29.4 % | 27.8 % | 85.0 % | 194 |
| r137_reward (seed 0) | 9.99 % | 17 | 69.5 % | 68.0 % | 29.5 % | 28.8 % | 84.2 % | 209 |
| r137_gate_only (seed 0) | 9.84 % | 18 | 68.6 % | 68.9 % | 29.8 % | 27.1 % | 84.3 % | 257 |
| r137_control_s1 (control, seed 1) | 22.22 % | 8 | 70.1 % | 68.2 % | 29.2 % | 28.8 % | 75.9 % | 180 |
| r137_reward_s1 (seed 1) | 21.95 % | 8 | 69.3 % | 66.2 % | 30.6 % | 30.8 % | 75.9 % | 251 |

What this shows:
- **No clear gain, and no harm.** Every difference from its own control is within about 2 points, in both directions.
  SQuAD is a little higher with reward in both seeds (+0.1 / +1.0 and +1.4 / +2.0), about one to two standard errors;
  wiki two pages is a little lower in both (-1.4, -2.0). By the failure line set before the runs, this does not yet
  count as a success. Unlike Stage 96, reward did not hurt.
- **The D1/D2 push adds nothing measurable** over gating alone (gate_only is level with the full circuit).
- **The dopamine signal behaves like the brain's.** In the seed-1 runs, which start almost from scratch (8 % right in
  the first block), the burst on reward falls from +0.89 to +0.30 as the critic learns to predict success, while
  errors still pause the cells (Schultz 1998). The critic stays calibrated throughout (predicted vs actual right within
  0.5 points in every block).
- **Seed 1 is not a second copy of seed 0.** The seed also picks the data split, so a seed-1 run does not match the
  seed-0 starting network (it starts at 8 % right and ends at 22 % bAbI error). The seed-1 pair is still a fair
  comparison with each other, but it is a different condition from seed 0.
- Dopamine runs took 8-40 % longer on the same machines (wall time varies between machines).

Next, if reward is kept: make the signal stronger (the lesson weights only reached 1.7x), or reward more than right
and wrong, such as learning progress (Stage 130's signal) or the surprise of a new fact.

## Stage 138: a stronger reward signal (27 Dec 2026)

Andrew asked to try a stronger reward system. In Stage 137 the dopamine signal changed lesson weights by at most
1.7x, which may be too gentle to matter. Three runs, all seed 0 (seed 1 does not match the starting network), against
`o133_read`:

| Run | Lesson weight 1 + gain x abs(delta) | D1/D2 push | Largest weight before renormalising |
|---|---|---|---|
| r138_gain4 | gain 4 | 0.3 | about 4.6x |
| r138_gain4_act1 | gain 4 | 1.0 (punished answers pushed down hard) | about 4.6x |
| r138_gain10 | gain 10 | 0.3 | about 10x |

The batch mean of the weights stays 1, so the overall learning rate is unchanged. A stronger signal moves learning
from lessons it already expected onto surprises. **Failure:** no run beats `o133_read` by more than about 2 points
on SQuAD or wiki, or any run loses more than 2 points on bAbI or new names.

## Stage 139: dopamine for learning progress (27 Dec 2026)

Andrew asked to try rewarding learning progress. Dopamine cells respond to information and to getting better, not
only to a right answer (Bromberg-Martin & Hikosaka 2009). Learning progress as a reward is a known drive for curiosity
(Oudeyer & Kaplan 2007; Gottlieb et al. 2013), and Stage 130 already uses it to pick VEGA's lessons.

`DOPA_LP=1` (`scripts/dopamine.py`, `Progress`): on every 4th lesson batch, VEGA's loss on the right answer is measured
again after it has learned from that batch.
- **Progress** is the loss before the update minus the loss after it. It is scaled by a running mean of its size and
  squashed with tanh.
- **A second critic** predicts how much progress to expect. delta_lp = progress - prediction.
- **A burst** (more learning than expected) consolidates that lesson with one more update weighted by delta_lp: the
  synapses it just used still carry an eligibility trace that late dopamine strengthens (Yagishita et al. 2014).
- **A pause does nothing.** There is no unlearning.

Stand-ins (stated): progress is measured only every 4th batch, because the extra pass costs time (about +25-40 %). The
weight of 1 and the tanh scaling are round choices, not fitted.

Local smoke test (1,600 questions): ran from start to finish. Mean progress was +0.29, the critic predicted +0.20, and
half of the measured lessons got a burst.

| Run | What |
|---|---|
| r139_progress | right/wrong dopamine (Stage 137) plus progress dopamine |
| r139_progress_only | progress dopamine alone (right/wrong gating and push off) |

Both runs are seed 0 against `o133_read`, with the same failure line as Stage 138.

## Results, Stages 138 and 139 (27 Dec 2026)

Same tests as Stage 137, all seed 0. `r139_progress` hit the 5.5-hour limit at 816,000 of 960,000 questions and was
resumed from its checkpoint.

| Run | bAbI mean error | passed | wiki cloze | two pages | SQuAD one | SQuAD two | new names | largest weight | minutes |
|---|---|---|---|---|---|---|---|---|---|
| o133_read (no dopamine) | 9.93 % | 18 | 67.7 % | 69.4 % | 29.4 % | 27.8 % | 85.0 % | 1 | 194 |
| r137_reward (gain 1) | 9.99 % | 17 | 69.5 % | 68.0 % | 29.5 % | 28.8 % | 84.2 % | 1.8 | 209 |
| r138_gain4 | 10.05 % | 17 | 66.3 % | 69.3 % | 29.6 % | 28.9 % | 84.0 % | 3.6 | 201 |
| r138_gain4_act1 (hard punishment) | 9.97 % | 17 | 68.7 % | 68.0 % | 30.8 % | 28.3 % | 84.3 % | 3.6 | 218 |
| r138_gain10 | 10.36 % | 17 | 66.7 % | 69.2 % | 29.4 % | 28.6 % | 84.7 % | 6.1 | 306 |
| r139_progress_only | 10.00 % | 17 | 68.6 % | 68.6 % | 29.4 % | 28.7 % | 83.8 % | 1 | 284 |
| r139_progress (progress + right/wrong) | 10.01 % | 17 | 67.7 % | 68.7 % | 30.2 % | 28.0 % | 84.7 % | 1.8 | 379 |

What this shows:
- **A stronger signal does not help.** Raising the gain from 1 to 4 and 10 left every score within about 2 points of
  no dopamine. The strongest (gain 10) is the only one slightly worse on bAbI (+0.4 points of error) and on cloze
  (-1.0). Hard punishment gives the best SQuAD single-page score (30.8 %, +1.4), about one standard error.
- **Rewarding learning progress does not help either.** Progress dopamine, alone or with the right/wrong signal, is level with no dopamine.
  Its critic learned to predict the progress a lesson brings almost exactly (0.408 predicted vs 0.409 measured in the
  last block), so few lessons were better than expected. A well-trained critic leaves little surprise to reward.
- **None of these passes the failure line** set before the runs (more than 2 points better on SQuAD or wiki).
- **Reading of the evidence:** on this setup (a network already trained on these tasks, then 960,000 more questions),
  how much each lesson counts is not what limits VEGA. Dopamine in this form re-weights learning that correction
  already does. Where reward could matter more is where there is no correction to give: choosing what to read,
  when to check, or answering open questions with no answer key.
