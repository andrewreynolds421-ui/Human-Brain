# Side study S1: training a network under the measured wiring (16-17 Dec 2026)

A side study, not a rung of the ladder (Andrew, 16 Dec: "try it as a side study; if it proves itself, we'll make
it a main step"). Design doc: https://claude.ai/artifact/X7ZqzTPNXB12jqezTFKqH3.

**Result in one line:** the H01 wiring learned both tasks far better than a shuffled probability table or an
unconstrained network, but it did **not** beat the same wiring with each unit's partners shuffled
(degree-preserving rewire). That is the pre-registered test, so S1 does not yet show that *who connects to whom*
in H01 helps. What helped is something the rewire keeps: each unit's number of inputs and outputs and its
sign, which come from the H01 probabilities.

## What was built

* `synth/wired_rnn.py` — rate network, 1,000 units in two areas (46d -> 9/46d), 12 populations each. The mask
  (who connects) is drawn from the H01 type-to-type probabilities, signs follow Dale's law, between-area wiring
  follows the macaque FLN, starting strengths and time constants come from the Allen data. Training sets only
  pathway strengths (one per population pair), one time constant and one bias per population, plus the input map
  (into 46d L4E) and read-out (from 9/46d L5E): 624 trained numbers inside the network. Method after Lappalainen
  et al. 2024 (fly visual system). Every number not from data is labelled ASSUMED or CALIBRATED in the module.
* `scripts/wired_study.py` — the two tasks, training (backpropagation through time, Adam, 4,000 batches of 64),
  held-out test, 10 % silencing, population activity. `scripts/analysis/s1_summary.py` — the table below.
* `tests/test_wired_rnn.py` — mask and signs never change during training; the rewire keeps every unit's in- and
  out-degree; the shuffle keeps the probability values.

Conditions (same units, labels, input and read-out units): **h01** measured wiring; **rewire** h01 mask with
partners swapped, every in-degree, out-degree and sign kept; **shuffle** the 12 x 12 probability table permuted,
new mask; **free** all 1 M weights trained, no mask, no signs.

## Results (4 seeds each, seeds 0-3; settings fixed on spare seed 100)

| Task | Condition | Held-out accuracy, mean [range] | Reached 90 % on the check set | 10 % of units silenced |
|---|---|---|---|---|
| Delayed recall (chance 12.5 %) | h01 | 72.3 % [52.2-98.2] | 4/4, at 2,750-3,750 batches | 14.8 % |
| | rewire | **100 %** [100-100] | 4/4, at 1,000-1,250 batches | 16.2 % |
| | shuffle | 12.5 % [12.2-13.0] | 0/4 | 12.4 % |
| | free | 34.2 % [12.2-100] | 1/4 | 16.0 % |
| Container chains (chance ~14 %) | h01 | 47.8 % [47.0-48.7] | 0/4 | 26.3 % |
| | rewire | 48.6 % [48.0-49.4] | 0/4 | 29.1 % |
| | shuffle | 22.4 % [12.8-33.4] | 0/4 | 17.9 % |
| | free | 20.9 % [12.8-43.3] | 0/4 | 17.9 % |

Raw files: `results/s1_wired/s1_<task>_<condition>_s<seed>.json`, summary `results/s1_wired/summary.json`.

What the numbers say:

1. **Pre-registered test failed.** H01 had to beat rewire by more than the seed spread on at least one task. On
   recall rewire was better on every seed; on chains the two overlap (rewire 0.8 points higher).
2. **The H01 degree structure matters a lot.** h01 and rewire beat shuffle and free on both tasks, every seed.
3. **H01 training is unstable.** Its check-set accuracy swings (seed 2: 98 % at 3,750 batches, 53 % at 4,000), so
   its final accuracy understates what it reached: its best check-set accuracy was 98-99 % on all four seeds. So h01 does learn recall, about 3x more slowly than rewire and unstably. The rewire did not swing.
4. **No network learned to chain.** Chain accuracy is the same for 1, 2 and 3 recalls (h01 46 / 48 / 49 %), so
   the ~48 % comes from a shortcut, not from following the links.
5. **Fragile to damage.** Silencing a random 10 % of units drops every constrained network to near chance. The
   read-out reads 62 L5E units; losing some of them is enough. Not what a brain does.
6. **Biology check (weak):** after training, fast-spiking populations are the most active and L5/L6 pyramids
   among the least, the same ordering as cortex. Activity is in arbitrary units, so only the ordering is compared.

## Why rewire may have won (open, not tested)

* **More trained numbers in use.** Strengths are trained per population pair. Rewiring spreads the same 48,408
  synapses over 556 population pairs instead of 221, so the rewired net uses about 2.5x as many pathway strengths.
  A fair rerun gives each rewired synapse the pathway label of the synapse it replaced.
* **Shorter routes.** Shuffling partners creates direct input-to-read-out paths the laminar H01 pattern does not
  have; delayed recall rewards that.
* **The rate units and the gain.** `GAIN` (Allen amplitudes rescaled so the mean excitatory one is 1) was set on
  one pilot seed; with raw amplitudes nothing reached the read-out. H01's instability suggests the gain or the
  learning rate is off for it.
* **The free baseline is weak.** Unconstrained nets mostly failed at lr 1e-3; a GRU learned the same kind of task
  in ~3,000 batches. "Free" here is not the best machine-learning baseline.

## Changes made during the pilot (all on seed 100, before the reported seeds ran)

* Match-to-sample (in the design doc) was replaced by delayed recall: on match-to-sample even the unconstrained
  network stayed at chance after 5,000 batches, and a GRU needed ~3,000-5,000.
* `GAIN` added (see above).

## Cost

All 32 networks on one 4-core machine with no GPU: about 2.5 h of wall time (recall ~15 min per network, chains
~6 min, 4 at a time). No GPU was needed or rented.

## Next steps, in order

1. Parameter-matched rewire (each rewired synapse keeps its original pathway label) - decides point 1 above.
2. Stability: lower learning rate or a smaller `GAIN` for h01, keep the best check-set point.
3. A task where layered routing should matter (e.g. recall with distractors during the delay), and a chain task
   that removes the shortcut.
