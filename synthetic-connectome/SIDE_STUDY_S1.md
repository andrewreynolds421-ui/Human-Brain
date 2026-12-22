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

# Run 2: a fair rewire, a stability fix, chains without the shortcut (17 Dec 2026)

Andrew asked whether the fairer rerun also fixes the H01 instability and the chaining. It does not by itself, so
run 2 changed three things, each chosen on spare seed 100 before seeds 0-3 ran:

* **rewire_matched**: the same rewired synapses as `rewire`, but each keeps the pathway label and starting strength
  of the H01 synapse it replaced, so it trains exactly H01's 221 pathway strengths.
* **Stability**: every network is scored at its best check-set point (`--best`), not wherever training stopped.
  A lower learning rate (1e-3) and a tighter step limit (0.25) were tried on the pilot seed. Neither calmed H01
  (best 77 % and 60 % against 98 % at the run-1 setting), so the run-1 learning rate (3e-3) was kept.
* **chain2**: 4 chains per story ending in 4 different places, so guessing among the places in the story scores
  25 %. Training runs 1 link, then up to 2, then up to 3 (a third of the batches each), with 12 thinking steps.

Results (`results/s1_wired_run2/`, 4 seeds each):

| Task | Condition | Held-out accuracy, mean [range] | Reached 90 % on the check set |
|---|---|---|---|
| Delayed recall (chance 12.5 %) | h01 | 93.9 % [76.5-100] | 3/4, at 2,500-3,750 batches |
| | rewire | 100 % | 4/4, at 1,000-1,250 |
| | **rewire_matched** | **100 %** | 4/4, at 1,000-2,250 |
| | shuffle | 13.1 % | 0/4 |
| | free | 34.8 % [13.0-100] | 1/4 |
| Chains without shortcut (guessing among the story's places: 25 %; chance over all places 14 %) | h01 | 25.0 % [24.6-25.6] | 0/4 |
| | rewire | 24.1 % | 0/4 |
| | rewire_matched | 23.6 % | 0/4 |
| | shuffle | 16.1 % | 0/4 |
| | free | 14.5 % | 0/4 |

1. **The confound is ruled out.** With the same 221 pathway strengths as H01, the rewired wiring still learned
   recall on every seed and 1.5-3x faster. In this setup, random partners with H01's degrees and signs beat
   H01's own partners. H01's own wiring has not been shown to help.
2. **Instability: measured fairly, not cured.** Scoring the best point lifts H01 from 72 % to 94 % on recall. Its
   swings are still there; a smaller learning rate or step limit did not remove them. Likely causes to test next:
   strong local excitatory loops in the H01 pattern (L5E onto L5F 0.82, L6 onto L6F 0.86), and `GAIN`, which was
   set on one seed.
3. **Chaining: the shortcut is gone and nothing chains.** The wired networks sit at 25 %, which is guessing among
   the places in the story; accuracy does not rise for 1 link. Holding several facts and following them in order
   is beyond these networks. VEGA's hippocampus (Stages 75-81) stores events for exactly this; wiring it to the
   S1 network is the next experiment for chaining.

Cost: 40 networks, about 2 h 20 min on 4 CPU cores, no GPU.

# Run 3: the wired cortex with VEGA's hippocampus (night of 16-17 Dec 2026)

Andrew asked to plug the hippocampus in and train overnight. `scripts/wired_hippo.py` attaches the Stage 81
data-wired hippocampus (`scripts/hippo_wired.py`, unchanged) to the S1 cortex on the shortcut-free chains
(chain2). Each sentence is shown for 2 steps and written as one event; then 12 thinking steps, each a recall
whose content goes back into the cortex. The answer is read from 9/46d L5E as before. 8,000 batches, scored
at the best check-set point. Every wiring gets the same hippocampus. Files: `results/s1_wired_run3/`.

**Result in one line:** the hippocampus can chain, but no wired cortex could use it. H01, rewired and
shuffled cortices stayed at guessing level. Only the unconstrained cortex passed on even 1-link answers.

## What was found, in order

1. **First hookup (cortex writes the memories, cortex cues, cortex answers), seed 0:** H01 24.7 %, matched
   rewire 24.7 %, shuffled 14.3 %, unconstrained 14.3 % (guessing among the 4 places is 25 %, chance 14 %).
2. **The hookup itself was wrong.** Even with the cortex bypassed for storing and cueing, 1-link questions
   failed. A stand-alone check (`scripts/analysis/s1_hippo_chain_check.py`) found two causes:
   * the hippocampus side was trained at the cortex's learning rate (3e-3); at Stage 81's 1e-3 it answers 1-link
     questions at 100 % (now `HIPPO_LR`);
   * keys and contents were in different codes, so a recalled container could not be used as the next cue. With
     ONE word code for every word (`--store_from words`) and each recall used as the next cue, the hippocampus
     alone chains: 1 link 100 %, 2 links 88 %, 3 links 83 % after 3,000 batches
     (`hippo_chain_check_identity.txt`).
3. **Shared-code version** (memories in the word code; the cortex sends the cue on every thinking step and
   gives the answer), seeds 0 and 1. *Correction, 17 Dec: an earlier version of this note said the cortex sent
   only the first cue and each recall was the next cue. The runs used `--cue_from cortex` (a cue from the cortex
   on every step; see `cue_from` in each result file). Run 4 tests the recall-as-next-cue version.*

| Cortex | 1 link | 2 links | 3 links | All |
|---|---|---|---|---|
| H01 | 30 / 23 % | 25 / 23 % | 25 / 25 % | 26.8 / 23.6 % |
| Matched rewire | 26 / 27 % | 24 / 20 % | 26 / 23 % | 25.5 / 23.6 % |
| Shuffled | 15 / 15 % | 13 / 13 % | 14 / 14 % | 14.3 / 14.3 % |
| Unconstrained | **97 / 100 %** | 26 / 13 % | 21 / 13 % | 47.6 / 42.0 % |
| *Reference: hippocampus cues and answers itself (cortex bypassed)* | 100 / 100 % | 36 / **100 %** | 35 / **100 %** | 57.1 / **100 %** |

(seed 0 / seed 1)

## What it means

* **The bottleneck is the cortex, not the memory.** Inside the full setup the hippocampus answered every
  question correctly on seed 1 when it cued itself and its last recall was read directly.
* **The wired cortices cannot pass recalled content on.** The answer has to travel from 46d L4E (where recalls
  enter) to 9/46d L5E (where answers are read). H01 and the rewired cortex manage this for 8 trained patterns
  (delayed recall, runs 1-2) but not for the 7 places here. Neither learned to send useful cues either, and in these runs the cortex had to make every cue itself. Wiring
  makes no difference here: H01 and matched rewire are the same.
* **The unconstrained cortex relays one recall but cannot pick the last one.** It answers 1-link questions at
  97-100 % and then guesses. To answer a 3-link question it has to keep the final place and ignore the two
  containers recalled before it. The reference does this by taking the strongest answer from any recall step.

## Next steps

1. Return recalled content where it can reach the read-out, for example into 9/46d L2/3 as well as 46d L4E.
   The hippocampus projects back to many association areas, so this is anatomically reasonable (ASSUMED until
   sourced).
2. Give the cortex a "stop" signal or a recall-by-recall read-out, as the reference has.
3. Before the hippocampus is blamed again: seed 0's reference chained only 36 % at 2-3 links, so the memory
   side is also seed-sensitive. Run more seeds.

Cost: about 6 h on 4 CPU cores, no GPU.

# Run 4: fixing the cortex (17 Dec 2026)

Andrew: "Let's try and fix the cortex." The GPU-free diagnosis ran on spare seed 100 (`/tmp` pilots, settings
recorded in each result's `env`); the reported run is seeds 0-3 in `results/s1_wired_run4/`.

## Diagnosis

* **Hookup is fine.** A standard GRU (256 units, as VEGA's reader) in place of the cortex did both of the
  cortex's jobs at 100 % on 1-link questions: sending the first cue, and passing the recalled answer on.
* **Wiring is not the cause.** The H01 and unconstrained rate cortices failed in the same way. The rate cortex's
  dynamics were the cause.
* **Passing the answer on** failed because rates grew without bound. With saturating rates (tanh of softplus,
  0-1, like a maximum firing rate: `RATE_FN=bounded`), H01 passed it on at 99.8 % (was ~30 %).
* **The first cue** stalled at ~62 % whatever was changed: no training noise, cue read from every excitatory
  layer, 5 steps to read the question, or a cleared cortex. Trained directly to reproduce the item's stored code,
  the H01 cortex reached a perfect cue (cosine 1.0) in 500 batches. So it could make the cue; learning only from
  the final answer never taught it to.
* **Saturating rates fill up during the story.** With them, H01 and matched rewire stopped learning unless
  activity was cleared before the question.

## The three fixes (all ASSUMED design choices, labelled in `scripts/wired_hippo.py`)

1. Saturating firing rates (`RATE_FN=bounded`).
2. A reinstatement signal (`--cue_aux 1`): the cortex's first cue should match the code the item had when it
   was stored. That code is what the cortex itself sent to the hippocampus while reading, so it gives away no
   answer.
3. A pause that clears cortical activity between reading and the question (`Q_RESET=1`).

Also: recalls enter 9/46d L2/3E as well as 46d L4E (`--return_both`), the answer may come at any thinking step
(`--answer_any`), the cortex cues once and each recall is the next cue (`--cue_from cortex_then_recall`), and
lessons move to longer chains only at 90 % on the check set, or at 50 % / 75 % of the batches (`--mastery`).

## Results (8,000 batches, best check-set point, seeds 0 / 1 / 2 / 3)

| Cortex | 1 link | 2 links | 3 links |
|---|---|---|---|
| H01 | 37 / **100** / **98** / **100** % | 14 / 15 / 15 / 15 % | 15 / 13 / 15 / 13 % |
| Matched rewire | **100** / 68 / **100** / **100** % | 13 / 13 / 13 / 13 % | 15 / 15 / 14 / 14 % |
| Shuffled | 30 / 15 / 27 / 15 % | 13 % | 14 % |
| Unconstrained | 17 / 42 / 46 / 17 % | 14-16 % | 12-15 % |

1. **1-link questions are fixed for the wired cortices.** H01 and matched rewire answer them through the
   hippocampus on 3 of 4 seeds each. Before run 4, no rate cortex did.
2. **Here the H01 degree structure clearly helps.** Both cortices that keep H01's in-degrees, out-degrees and
   signs beat the shuffled table and the unconstrained network on every seed. H01's own partners still do not
   beat the matched rewire.
3. **Chains of 2-3 links are not fixed.** Every network sits at 12-16 %, below the 25 % that guessing among the
   story's places would give. The cortex reports a place, but not the one at the end of the chain. The likeliest
   reason: on a 2-link question the first recall is a container, and the cortex has to ignore it and wait for the
   next recall. The answer-at-any-step read-out lets the first recall's guess win. Only the hippocampus-alone
   reference (run 3) has chained.

## Next

* Give the cortex a way to say "not yet": a read-out that is trained to stay silent until the recall is a place.
  This is a per-step target, a known method for this kind of multi-step answer.
* Or read the answer from the hippocampus once the cortex has sent its cue (the run-3 reference). The cortex's
  part would then be the question, not the answer.

Cost: about 6 h on 4 CPU cores including the pilots, no GPU.

---

# Run 5: two ways to answer multi-link chains (17-18 Dec 2026)

Andrew asked to try both next steps from run 4 and keep the better one. Both keep run 4's set-up (bounded rates,
`--cue_aux 1`, `Q_RESET=1`, `--return_both`, `--cue_from cortex_then_recall`, `--mastery`, shared word code,
hippocampus pretrained). Task: chain2 (4 chains ending in 4 places; overall chance 14 %).

* **A, "not yet" read-out from the cortex** (`--answer_from staged`): the cortex read-out gets one extra class,
  "not yet". At every thinking step it is trained to say "not yet" until the recall that holds the place has come
  back, then the place from `STAGE_LAG`=2 steps later (ASSUMED). The last step is scored.
* **B, answer from the hippocampus** (`--answer_from recall`): the cortex asks once (its cue is the item's
  reinstated word code), each recall cues the next, and a read-out on the recalls gives the answer (any recall
  step may carry it). The cortex's job is the question, not the answer.

## Pilot (spare seed 100, H01 and matched rewire)

| | 1 link | 2 links | 3 links |
|---|---|---|---|
| A, H01 / matched rewire | 15 / 15 % | 13 / 13 % | 14 / 14 % |
| B, H01 / matched rewire | 100 / 100 % | 86 / 84 % | 70 / 73 % |

A never left chance. B went to the full run.

**Why A failed (check, seed 100):** the same A read-out on a GRU cortex (`CTX_GRU=64`) gets 1-link answers
right (100 %) but stays at chance on 2 and 3 links (13 / 14 %; `pilot_s100/Agru.log`). So the wired rate cortex
cannot even hold a recalled place steadily to the end of thinking, and even a GRU cortex does not learn to wait
past the first, container recall with this target. A is set aside for now.

## Full run, option B (8,000 batches, best check-set point, seeds 0 / 1 / 2 / 3)

| Cortex | 1 link | 2 links | 3 links | mean 2 / 3 links |
|---|---|---|---|---|
| H01 | 100 / 100 / 100 / 55 % | 13 / 13 / 99 / 3 % | 14 / 14 / 96 / 4 % | 32 / 32 % |
| Matched rewire | 100 / 100 / 100 / 100 % | 72 / 86 / 100 / 100 % | 46 / 50 / 99 / 100 % | **90 / 74 %** |
| Shuffled | 100 / 76 / 100 / 100 % | 46 / 6 / 100 / 100 % | 35 / 6 / 100 / 100 % | 63 / 60 % |
| Unconstrained | 98 / 100 / 100 / 100 % | 35 / 89 / 79 / 100 % | 27 / 80 / 59 / 100 % | 76 / 67 % |

1. **Multi-link chains are solved for the first time with a trained cortex in the loop.** 6 of 16 networks reach
   >= 96 % on 3-link questions, and every wiring solves them on at least one seed.
2. **The wiring barely matters with this read-out, and H01 is the least reliable.** Once the hippocampus carries
   the chain, the cortex only has to send one good cue. Shuffled and unconstrained cortices do that as well as
   the H01-degree cortices. Matched rewire has the best mean, but 4 seeds cannot separate it from the
   unconstrained net. The pre-registered prediction (H01 > controls) fails here.
3. **H01's failure is the old instability.** On seeds 0 and 1 H01 learned 1-link answers fastest (loss 0.004 by
   batch 500) and then stayed at chance on 2-3 links for the rest of training. On seed 3 it never settled even on
   1 link (best check point 19 %, training loss back at 1.96 by the end). Seed 2 shows the same wiring can solve
   all three depths (99 / 96 %). ASSUMED cause, not tested: H01's strong L5/L6 loops let cortex gradients swamp
   the shared word code that the hippocampus also uses.
4. Large seed-to-seed spread for every wiring: single runs of this set-up should not be trusted.

## What it means for S1

With B, VEGA can chain, but the result is a hippocampus result. It says nothing in favour of the measured wiring.
The study's question (does H01 wiring help a trained network?) now has three answers: yes against a shuffled
table for holding a pattern (runs 1-4), no against a degree-preserving rewire (every run), and no help at all
once the hippocampus does the reasoning (run 5).

## Next candidates

* Stop the H01 instability from reaching the hippocampus: detach or clip the cortex's gradient into the shared
  word code, or a separate lr for it, then rerun H01 seeds 0, 1, 3.
* Use B in main VEGA (the hippocampus chains; the cortex asks), independent of the wiring question.
* Revisit A only if the cortex should report the answer itself; even a GRU cortex failed it past 1 link.

Cost: about 3.5 h on 4 CPU cores for the full run, plus about 1.5 h of pilots and checks. No GPU.

---

# Run 6: fixing H01, then training longer (night of 17-18 Dec 2026)

Andrew asked to try the next steps from run 5 and to "see how well we can train it" overnight. Set-up as run 5
option B (answer from the hippocampus), plus two candidate fixes (both ASSUMED, in `scripts/wired_hippo.py`):

* `SEP_CLIP=1`: clip the cortex's and the hippocampus's gradients separately (run 5 clipped them together).
* `CUE_DETACH=1` (with `SEP_CLIP`): the answer loss stops at the cortex's cue. The cortex is trained only to
  reinstate the item's stored word code (`--cue_aux 1`); the hippocampus and its read-out learn from the answer.

Gradient logs (new) showed the cortex's gradients are tiny (about 1e-3) and the hippocampus's large (0.1-30),
so the run-5 guess that cortex bursts starved the hippocampus was wrong. What helps is that, without the answer
loss, the cortex no longer gets a moving target through the hippocampus.

## Fix test (8,000 batches, the H01 seeds that failed in run 5, plus matched rewire seed 0)

| | H01 s0 | H01 s1 | H01 s3 | rewire s0 |
|---|---|---|---|---|
| Run 5 (no fix), overall | 42 % | 42 % | 38 % | 73 % |
| `SEP_CLIP` | 74 % | 43 % | 100 % | 70 % |
| `CUE_DETACH` + `SEP_CLIP` | 89 % | 75 % | 77 % | 76 % |

`CUE_DETACH` was picked automatically (higher mean) for the long run.

## Long run (16,000 batches, twice run 5; best check-set point; seeds 0 / 1 / 2 / 3)

| Cortex | 1 link | 2 links | 3 links | mean overall |
|---|---|---|---|---|
| H01 | 100 / 100 / 100 / 100 | 87 / 83 / 100 / 100 | 79 / 56 / 100 / 100 | 92 % |
| Matched rewire | 100 / 100 / 100 / 100 | 82 / 50 / 100 / 66 | 65 / 40 / 100 / 47 | 79 % |
| Shuffled | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 98 / 100 / 100 | 100 % |
| Unconstrained | 100 / 100 / 100 / 100 | 96 / 100 / 100 / 100 | 93 / 100 / 100 / 100 | 99 % |

(Run 5, 8,000 batches, no fix: H01 32 / 32 %, matched rewire 90 / 74 %, shuffled 63 / 60 %, unconstrained 76 / 67 %
at 2 / 3 links.)

1. **H01 is fixed.** Every H01 seed now chains (3 links: 56-100 %, was 4-14 % on three seeds), and 2 of 4 are
   perfect. For the first time in this study H01 beats its matched rewire (92 vs 79 % overall), though 4 seeds
   with this spread cannot call that difference real.
2. **The cortices without H01's degree structure train best.** Shuffled (16/16 depth-seed cells >= 98 %) and
   unconstrained (>= 93 %) reach their best by batch 2,500-4,000 on most seeds. H01 and matched rewire were still
   improving at batch 12,000-15,500 on 4 of 8 seeds, so more training would probably lift them further.
   Plain reading: when the cortex's only job is to turn a word into its stored code, the sparse H01-like degree
   structure makes that slower to learn, not better. This is the opposite of run 4 (1-link answers from the
   cortex), where only the H01-degree cortices succeeded.
3. **Late collapses are not H01's alone.** Shuffled seed 1 and unconstrained seed 3 collapsed to chance late in
   training after being perfect; best-checkpoint scoring hides this. The instability now looks like a property of
   the hippocampus training (large gradients), not of the wiring.
4. Silencing 10 % of cortex units costs almost nothing (0 points on 14 of 16 nets, at most 2.7; in each JSON).

## What it means for S1

The pre-registered test (H01 beats a degree-preserving rewire by more than noise) still has not passed in any run.
With the H01 fix, VEGA's wired cortex + hippocampus answers 1-3 link chains well, but a shuffled or unconstrained
cortex does it as well or better. By the charter rule "promote only if it proves itself", S1 has not earned a main
step. Main VEGA (`hippo_events.py`, Stage 89+) already answers by chained hippocampal recall with a GRU working
memory, so option B needs no porting.

## Next candidates (not started)

* Train H01 and matched rewire longer (32,000 batches) to see if the gap to shuffled closes.
* A task where the cortex must do more than look up a code (for example combine two cues), where run 4 showed
  the H01 degree structure can matter.
* Stop the late collapses: lower hippocampus lr after mastery, or early stopping on the check set.

Cost: about 7 h on 4 CPU cores (one restart cost about 1 h). No GPU.

---

# Run 6b and run 7: longer training, and a cortex task that needs the cortex (18 Dec 2026)

Andrew asked to try both next steps from run 6. Both use the run-6 set-up (`CUE_DETACH=1 SEP_CLIP=1`, answer
from the hippocampus).

## Run 6b: 32,000 batches for the nets still improving at 16,000

| Net | 16,000 batches | 32,000 batches |
|---|---|---|
| H01 seed 0 | 89 % | **100 %** (1-3 links all 100 %) |
| H01 seed 1 | 80 % | **100 %** |
| Matched rewire seed 0 | 83 % | **100 %** |
| Matched rewire seed 1 | 63 % | 81 % (3 links 49 %) |
| Matched rewire seed 3 | 71 % | 87 % (3 links 70 %) |

Taking each net at its longest run, H01 is now 100 % on all 4 seeds, the same as shuffled (100 %) and
unconstrained (99 %, all at 16,000). Matched rewire is 92 % (two seeds still short on 3 links). So H01 is no
longer worse than the controls on this task given enough training, but it is not better than shuffled either.

## Run 7: the cortex has to combine two words (`Q_CONJ=1`)

The question no longer names the item. It gives two cue words a and b (6 of each, fixed random codes), and the item
is number (a + b) mod 6. Neither word alone says which item is meant, so the cortex has to combine them before it
can cue the hippocampus. This is the cortex's own computation; the 1-link score measures it directly (the
hippocampus solves 1-link recall whenever the cue is right). 8,000 batches, 4 seeds, best check-set point.

| Cortex | 1 link | 2 links | 3 links | mean overall |
|---|---|---|---|---|
| H01 | 100 / 100 / 100 / 100 | 13 / 66 / 13 / 98 | 14 / 38 / 14 / 97 | 63 % |
| Matched rewire | 100 / 100 / 100 / 28 | 98 / 17 / 62 / 11 | 96 / 17 / 43 / 8 | 57 % |
| Shuffled | 100 / 100 / 100 / 100 | 65 / 30 / 36 / 96 | 49 / 16 / 37 / 93 | 69 % |
| Unconstrained | 30 / 38 / 30 / 45 | 25 / 20 / 23 / 19 | 22 / 17 / 24 / 10 | 25 % |
| Unconstrained, wired lr 3e-3 (check) | 23 / 29 / 48 / - | 26 / 25 / 17 / - | 27 / 18 / 11 / - | 25 % |

1. **Combining the two words: every sparse, signed cortex can; the unconstrained one cannot.** H01 and shuffled
   solve it on 4 of 4 seeds, matched rewire on 3 of 4. The dense unsigned network never gets past 48 %, also at the
   wired networks' learning rate, so its lower default rate is not the reason. This is the first task in S1 where
   the cortex's structure decides whether the job can be done at all, but the deciding part is sparsity / Dale's
   law, not H01's specific wiring: the shuffled table does it as well as H01.
2. **H01 is the only wiring with no failure on the combining step** (4/4; rewire 3/4). One seed is not a
   difference anyone should trust.
3. **Chaining after combining is the weak point for everyone at 8,000 batches** (2-3 links mostly 13-66 %).
   H01 seeds 0 and 2 show the same pattern as run 5: perfect 1-link, then exactly guessing level on longer chains.
   Run 6b says more training fixes this, so 8,000 batches is too short for this harder task.

## What it means for S1

* The pre-registered test (H01 beats a degree-preserving rewire) still has not passed: H01 >= rewire in runs 6b
  and 7, but within seed noise.
* New and robust: a sparse, Dale's-law cortex can learn to combine cues that a dense unconstrained one of the same
  size cannot (8 of 8 seeds at chance for the dense one). That is a property of brain-like wiring in general, not
  of the H01 measurements.
* Verdict unchanged: S1 stays a side study.

## Next candidates (not started)

* Run 7 at 32,000 batches, to see whether H01's clean combining step turns into better chaining than shuffled.
* Find out why dense fails (too many weights for 8,000 batches, or no inhibition): a dense signed (Dale) control.

Cost: about 9 h on 4 CPU cores. No GPU.

## Runs 8 and 9: 8 seeds, up to 32,000 batches, dense controls and MICrONS wiring

Same task as run 7 (`Q_CONJ=1`: the item is (a+b) mod 6 of two cue words, then 1-3 hippocampal recall links),
`EARLY_STOP=8` (stop at >= 99.5 % or after 4,000 batches without improvement), 8 seeds per cortex. Run on GitHub's
free machines (`.github/workflows/s1.yml`, 18 shards of 4 networks, 20 Dec 16:10 - 21 Dec 01:10 UTC).
Run 9 wires the cortex from the MICrONS v1412 proofread column (1,352 neurons, 75,280 connected pairs, mouse VISp,
`synth/microns_wiring.py`); its rewire keeps every neuron's in- and out-degree, its table draws a new mask from the
column's own 8 x 8 type-to-type probabilities.

| Run | Cortex | test accuracy per seed 0-7 (%) | mean | seeds >= 95 % | 3-link mean |
|---|---|---|---|---|---|
| 8 | Dense, Dale signs, every weight trained | 100 / 100 / 100 / 100 / 100 / 73 / 85 / 44 | 88 % | 5/8 | 79 % |
| 8 | H01 matched rewire | 70 / 99 / 100 / 100 / 64 / 63 / 42 / 100 | 80 % | 4/8 | 65 % |
| 8 | H01 table | 74 / 99 / 78 / 42 / 100 / 100 / 70 / 68 | 79 % | 3/8 | 64 % |
| 8 | Shuffled H01 table | 99 / 42 / 66 / 85 / 22 / 100 / 42 / 43 | 62 % | 2/8 | 44 % |
| 8 | Dense, no signs (free) | 25 / 24 / 24 / 26 / 24 / 23 / 24 / 25 | 24 % | 0/8 | 14 % |
| 8 | Dense, Dale signs, per-pathway scales only | 25 / 26 / 25 / 19 / 25 / 25 / 23 / 25 | 24 % | 0/8 | 11 % |
| 9 | MICrONS degree-preserving rewire | 100 / 71 / 100 / 77 / 79 / 100 / 100 / 100 | 91 % | 5/8 | 81 % |
| 9 | MICrONS measured partners | 100 / 90 / 67 / 69 / 64 / 67 / 99 / 84 | 80 % | 2/8 | 63 % |
| 9 | MICrONS type table | 100 / 71 / 36 / 62 / 43 / 83 / 84 / 100 | 72 % | 2/8 | 53 % |

Permutation tests on the 8 seed means (two-sided): h01 vs free p = 0.0004; dense_dale vs h01 p = 0.38; h01 vs
rewire_matched p = 0.97; h01 vs shuffle p = 0.21; MICrONS measured vs its rewire p = 0.14; MICrONS rewire vs type
table p = 0.08; MICrONS measured vs h01 p = 0.91.

1. **Dale's law plus enough trainable freedom is what makes the task learnable.** Both dense nets without that
   combination sit at guessing level on all 8 seeds: no signs (free), or signs but only one trained scale per pathway
   (dense_pathway). Dense with signs and every weight trained is the best cortex (88 %, 5/8 perfect). Sparse wiring
   with per-pathway scales also works (79-91 %): sparsity gives each unit a different input mix, which a dense mask
   with shared pathway scales does not.
2. **The measured partners are not what helps.** H01 = its matched rewire (79 vs 80 %), and MICrONS's measured
   partners do worse than the same neurons rewired with degrees kept (80 vs 91 %, p = 0.14). Keeping each neuron's
   degree may matter (MICrONS rewire vs type table 91 vs 72 %, p = 0.08), but no wiring comparison passes p < 0.05.
3. **Human (H01) and mouse (MICrONS) wiring train equally well** (79 vs 80 %).
4. Seed spread is large for every working cortex (42-100 %): one seed proves nothing either way.

## What it means for S1 (after run 9)

* The pre-registered test (measured wiring beats a degree-preserving rewire) failed again, now on two datasets.
* Robust result: excitatory/inhibitory signs (Dale's law) are needed; with them, a dense trainable net is at least as
  good as any measured wiring. For VEGA that points to `synth/ei_cell.py` with `condition="dense_dale"` as the
  brain-like working memory to try against the GRU (step 4), not to neuron-level wiring.
* Verdict: S1 stays a side study; the measured wiring is not promoted.

## Step 4: the signed cortex as VEGA's working memory (test branch `claude/s1-ei-pfc`)

VEGA's prefrontal working memory (`hippo_events.py` `s.pfc`, a 256-unit GRUCell) replaced by `synth/ei_cell.py`
EICell (256 rate units, Dale signs) via `PFC_CELL`; default stays `gru`. Trained from scratch, `--sup 1`,
160,000 questions, bAbI + book passages, 6 seeds per arm, on GitHub's machines (`.github/workflows/vega-ei.yml` on
the test branch; ~15 min per network). Results in `runs/ei_*` on that branch.

| Working memory | bAbI mean (6 seeds) | tasks >= 95 % | qa3 (3 facts) | passages | vs GRU |
|---|---|---|---|---|---|
| GRU (current VEGA) | 85.5 % | 9.0 | 60 % | 30.5 % | - |
| Signed dense (dense_dale) | 84.3 % | 8.3 | 55 % | 29.8 % | -1.2, p = 0.006 |
| H01-wired | 83.3 % | 7.3 | 49 % | 30.0 % | -2.2, p = 0.002 |
| Signed dense, 4 micro steps | 83.1 % | 7.8 | 50 % | 29.6 % | -2.4, p = 0.001 |

The GRU stays ahead by 1-2 points on every seed; giving the signed cortex more steps per item does not help. The GRU
has ~3x the trainable weights (429k vs 144k) and multiplicative gates, which the rate network lacks. Verdict: the
signed cortex is not promoted into VEGA.

## Run 10: a human-shaped MICrONS column

The MICrONS v1412 column reshaped with [Loomba et al. 2022](https://par.nsf.gov/biblio/10422063-connectomic-comparison-mouse-human-cortex):
interneurons x2.5 (164 -> 410, each new one a copy of a measured interneuron's inputs and outputs), I->I synapses x10
(3,589 -> 35,890; I->I probability 13 % -> 21 %), and I->E connections thinned so each pyramidal cell keeps ~22
inhibitory inputs (balance unchanged, as Loomba found). `synth/microns_wiring.py` `microns_human`; control
`microns_human_rewire` (degree-preserving rewire of that mask). Same task and settings as runs 8-9, 8 seeds.

| Cortex | test accuracy per seed 0-7 (%) | mean | seeds >= 95 % | 3-link mean |
|---|---|---|---|---|
| Human-shaped column | 81 / 43 / 100 / 96 / 78 / 100 / 82 / 100 | 85 % | 4/8 | 71 % |
| Human-shaped, rewired | 100 / 42 / 100 / 100 / 44 / 48 / 100 / 70 | 76 % | 4/8 | 61 % |
| Mouse column (run 9) | 100 / 90 / 67 / 69 / 64 / 67 / 99 / 84 | 80 % | 2/8 | 63 % |
| Mouse column, rewired (run 9) | 100 / 71 / 100 / 77 / 79 / 100 / 100 / 100 | 91 % | 5/8 | 81 % |

Permutation tests: human vs mouse column p = 0.56; human vs its rewire p = 0.43. The first 4 seeds in (2, 3, 6, 7:
95 vs 80 %) looked like a gain; the full 8 do not support one. The human inhibitory network neither helps nor hurts
this task.

## Verdict after runs 8-10 and step 4

* Robust: Dale's-law signs are needed for a rate cortex to learn the task at all (free and dense per-pathway nets at
  guessing level, p = 0.0004).
* Not supported: measured wiring (H01, MICrONS, human-shaped MICrONS) beats rewired or table-drawn copies; a signed
  cortex beats VEGA's GRU working memory (GRU +1.2 points, p = 0.006).
* S1 stays a side study; nothing is promoted to main VEGA.
