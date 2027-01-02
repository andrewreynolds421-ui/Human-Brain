# Stage 146: dopamine in the simulated neuron culture

Andrew, 1 Jan 2027: "Lets try the dopamine rule." Follows [Stage 145](stage-145-organoid.md). Still a side study.

**Result: with dopamine the culture learns a simple two-choice lesson, which it cannot do without it. It still does not
learn pole balancing or Pong.** For the pole, the setup itself is the limit: wiring the right links by hand does not solve it either.

![Results](../synthetic-connectome/results/organoid/stage146.png)

## The rule

Before, every spike pairing changed a synapse. Now a pairing only leaves a tag that fades within about a second. Dopamine
above its usual level makes tagged synapses stronger; below, weaker; at its usual level nothing changes. Each cell's total input is held
fixed. This is the rule of `learning/rstdp.py` (Izhikevich 2007), now inside a grown culture of about 45,000 synapses.

## The two-choice lesson (`scripts/organoid_choice.py`)

Pulse spot A and group 1 should fire more; pulse spot B, group 2. One try a second for 15 minutes, dopamine up when right
and down when wrong. Then 300 tries with synapses fixed. In half the cultures the pairing is crossed, so that simple
nearness cannot pass for learning. Settings were chosen on 4 spare cultures; these are 16 others.

| | Right in the test | Against untrained (standard error) |
|---|---|---|
| Untrained | 48.8 % | |
| Fake dopamine (same values, random moments) | 49.6 % | +0.8 (2.1) |
| Every pairing counts (Stage 145's rule) | 52.9 % | +4.1 (2.9) |
| **Dopamine** | **65.5 %** | **+16.7 (2.5)** |
| The dopamine cultures with glutamate blocked | 49.4 % | +0.6 (2.7) |
| Wired by hand | 82.4 % | +33.6 (2.3) |

- Dopamine beat fake dopamine in 14 of 16 cultures. Blocking glutamate removes the skill, so it is stored in the synapses.
- It gets about half of the gain that wiring by hand gives.
- The crossed lesson is much harder. Straight pairs went from 57 % to 76 %. Crossed pairs went from 41 % to 56 %, which
  undoes the built-in bias but ends only a little above chance.

## Pole and Pong (`scripts/organoid_dopamine.py`)

16 cultures, 15 minutes of training, then a test with synapses fixed. Dopamine came either moment by moment or only at the end of a try.

| | Pole, seconds (90th percentile) | Pong, hits per rally |
|---|---|---|
| Untrained | 9.7 | 0.31 |
| Fake dopamine | 10.5 | 0.34 |
| Dopamine at the end only | 9.6 | 0.34 |
| Dopamine moment by moment | 9.4 | 0.33 |

**Why not the pole:** `scripts/organoid_pole_limit.py` sets the right input-to-output links to full strength by hand and cuts
the wrong ones. The score only goes from 9.9 s to 11.8 s, far below the 20.2 s that counts as skilled. Each output hears 2
or 3 cells, and their chance firing drowns the signal. So the pole result says nothing against the dopamine rule.

**Why not Pong, as far as we know:** in the 4 spare cultures, a pulse at any ball position raised the "up" and "down" groups
equally. A wiring that plays well has not been shown to exist, so this is open, not explained.

## Limits

- The reward is worked out by code from the game. In the pole task a small learned critic subtracts what the pole's state already
  predicts, and its four inputs are chosen by hand. Both are scaffolds.
- Tags are cleared at the start of each two-choice try, as in `rstdp.py`. Real tissue has no such reset.
- Real cultures do not make their own dopamine; a lab would have to add it.
- The synapses still move a lot (81 % on average over the lesson), most of it not useful. Holding on to several lessons has not been tested.
- Earlier, weaker dopamine strengths (0.0003 to 0.03) were tried on the pole with the spare cultures and did not help.

## Charter checklist

1. General or narrow: a learning rule, not a score. 2. Brain reference: dopamine-gated plasticity. 3. Training or design
change: a design change, after three rounds of training with the old rule showed nothing. 4. Learned or hand-written: the
skill is learned; the reward signals are labelled scaffolds. 5. Full and small brains: not yet. 6. Hardware: 4 cores, free.
7. Own networks: yes. 8. Honest measure: fixed-synapse tests against fake dopamine; failure meant no better than fake, which
happened on the pole and Pong.

## Next

Climb in smaller steps: two lessons at once, then a moving target, before going back to Pong. Check by hand-wiring first that each step can be solved.
