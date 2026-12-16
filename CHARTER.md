# VEGA charter: the goal and how we work

Dec 14, 2026 · @Andrew Reynolds

## The goal

Build something as close to artificial general intelligence as our limited hardware and money allow, using the human brain as the reference design. This charter is checked before every VEGA task and every plan for next steps.

In Andrew's words (14 Dec 2026):

> My goal is to have as close to an Artificial General Intelligence as possible on our limited hardware and finances. Ideally we would use parts of the human brain as reference and alter whenever it is truly necessary. Ideally we would try a significant amount of training before we ever actually alter it. I understand that we may not be able to always use a full brain which is why I would like to have smaller versions, really only capable of reading, understanding, research, and communication. Those would then be combined with the full brain to give it additional knowledge without necessarily having to have the full thing loaded at all times.

Restated:

- **General, not narrow.** One system that learns and uses knowledge broadly, not a collection of skills tuned to particular tests.
- **Brain-referenced.** Its parts follow parts of the human brain. The design changes only when that is truly necessary.
- **Trained before altered.** A significant amount of training is tried before any change to the design.
- **Modular.** A full brain, plus smaller versions that can read, understand, research and communicate in some capacity. Each is sent to learn one subject, such as coding, then combined with the full brain, so VEGA gains skills without the full brain always being active.
- **Cheap.** It trains and runs on free or low-cost hardware.

Earlier commitments that still stand: VEGA is taught the way people are (letters, words, sentences, reading, then research). It learns from correction and from reward and punishment. It uses its own networks, not a borrowed language model, and will eventually have its own eyes and ears. In the long run it takes over RASPUTIN's subminds.

### What the full brain should be able to do

In Andrew's words (15 Dec 2026):

> For the full brain I want to be able to have deep in-depth discussions, bounce ideas off of it, and ask it for advice. Then have it answer fluently and correctly. While also giving it a task and have it be able to complete that task. Say I tell it I would like it to make a game. It then goes and gets the tools necessary and makes the game.

Today VEGA answers about 20 kinds of question about a small simulated world and short real pages. It copies or picks its answer words and speaks in short sentences. The goal is far from there, so progress is measured on a ladder, one rung at a time:

| Rung | VEGA can | Measured by |
| --- | --- | --- |
| 1 | Answer questions about what it was told, in a sentence (reached) | Life and conversation tests |
| 2 | Hold a short open conversation about what it was told: follow-ups, corrections, asking back, saying what it does not know | Scripted conversations; live chat in RASPUTIN |
| 3 | Read real pages and answer, with its source, questions it was not trained on | Wikipedia reading, unseen pages |
| 4 | Put what it knows into its own words: explain, compare, give a reason | Answers judged against the source |
| 5 | Plan a task as steps and pick a tool for each step (the hybrid cortex choosing actions) | Simple tasks with a few tools |
| 6 | Carry out a small build, such as a simple game from parts, checking each step | Does the result run |
| 7 | Discuss ideas in depth and give sound advice, fluently | Conversations judged by Andrew |

**Decided (15 Dec 2026): tools.** VEGA's tools may include other programs, such as Unreal Engine 5. VEGA chooses, uses and checks them; they do not have to be its own networks. In-house tools are the long-term aim.

**Planned: long fiction.** Novels and whole series teach what short stories cannot: keeping track of characters, places and beliefs over hundreds of pages, and plot across books. Public-domain series come first, downloadable on GitHub's machines: the Oz books, Sherlock Holmes, the Barsoom and Tarzan books, the Musketeers trilogy. Copyrighted series (*Dungeon Crawler Carl*, *Harry Potter*, *The Lord of the Rings*, *A Song of Ice and Fire*) can be used only from copies Andrew owns. They would be read privately on a training machine and never put in the public repo or in any saved output.

## Guiding principles

Eight rules, in order of priority when they conflict.

1. **The brain is the reference.** Every part of VEGA corresponds to a brain region or circuit with a known job, and the reference is named when a part is added. Where the brain does something one way, VEGA tries that way first.
2. **Train first, alter last.** Before changing the design, try a substantial amount of training: more and broader data, longer runs, a better curriculum, sleep and replay, reward and correction. The design changes only when training has clearly levelled off and the evidence shows a missing ability, for example failing even on the training data. The training tried and the reason it was not enough are written down.
3. **Learned, not hand-written.** Skills are learned by the networks. A hand-written rule is allowed only as a temporary scaffold, labelled as one, with a plan to replace it by a learned part.
4. **General over benchmark.** A change counts when it helps VEGA learn and use knowledge more broadly, not when it only raises one test score. Warning signs: fixed answer lists, templated question kinds, heads built for one test.
5. **A full brain plus small learner brains.** Small versions that can read, understand, research and communicate are each sent to learn one subject; what they learn is merged into the full brain, taught to it, or loaded as a skill pack when a task needs it.
6. **Its own networks.** No borrowed language model. Borrowed sensory encoders only as stopgaps, until VEGA has its own eyes and ears.
7. **Taught like a person.** Letters, words, sentences, reading, then research, in school order, with correction, reward and punishment, and sleep.
8. **Fit the hardware and measure honestly.** Everything trains on free or cheap machines, so efficiency matters as much as size. Progress is measured against people and age levels where possible, and failures are reported as plainly as successes.

## The shape we are aiming for

One full brain, plus small brains that are miniature versions of it. Each small brain can read, understand, research and communicate in some capacity. So it can be sent off to learn one subject on its own (for example coding), learn all it can, and then be combined with the full brain. The full brain gains the skill without having to be active while it is learned. This is Andrew's "segment approach" from November: a learned skill is kept apart from VEGA and added when needed.

- **The full brain.** Every brain system, at the size the hardware allows. It holds general skills and the store of what VEGA has lived through.
- **A small brain.** The same systems at a smaller size, enough to read, understand, research and communicate. Given a subject, it studies on its own: finds material, reads it, checks what it learned.
- **Handing a skill back.** Three ways, still to be compared:
  - *Merged*, weight by weight. This needs the same size as the full brain; Stage 117 showed copies with a shared base merge and keep most of each skill.
  - *Taught.* The full brain learns from the small brain's answers on its subject (as in Stage 112b). This works across sizes.
  - *A skill pack*, kept apart and loaded beside the full brain only when a task needs it.
- **Many at once.** Several small brains can study different subjects at the same time on separate machines while the full brain is idle or busy with other work.
- **Memories are not weights.** What VEGA is told or reads is kept in its memory store (the hippocampus part), so every brain can use it.

*Diagram: Small brains each study one subject, then hand it to the full brain (full brain and four small brains)*

Each small brain starts from the full brain's base, studies one subject and hands what it learned back: merged in, taught to the full brain, or kept as a skill pack loaded only when needed. What it reads goes into the shared memory store.

| Brain region | Its job | VEGA part today | State |
| --- | --- | --- | --- |
| Cortical columns and areas (H01 connectome) | The wiring itself | Spiking model: 12 cell populations per column from H01 and Allen human data, 8 association areas, at 1.5–3% of real neuron counts (Stages 1–49) | Built, but separate from the language networks; full scale needs a GPU and 64 GB or more |
| Language cortex (Wernicke's area, angular gyrus) | Understanding words and sentences | The reader: 21,869 words, plus 5,000 grown from Wikipedia | Learned |
| Hippocampus (dentate gyrus, CA3) | Storing and recalling episodes | Event memory: sparse codes per word, recall in up to 5 thoughts | Learned |
| Prefrontal cortex | Working memory, deciding what to think next | Prefrontal loop, memory slots, thinking until sure | Learned |
| Broca's area | Forming sentences | Speech network, with inner speech that reads its own sentences back | Learned |
| Temporoparietal junction | Knowing what others know | Perspective gate | Partly a hand-written scaffold (room tracker) |
| Basal ganglia, thalamus, dopamine | Choosing actions, reward and punishment | Spiking model: basal-ganglia loop and a dopamine critic (Stages 25–31); the language networks learn by correction only | Built in the spiking model only |
| Sleep (replay from hippocampus to cortex) | Making memories last | Day and night training of the reader | Reader only |
| Visual cortex | Seeing | Spiking model: a V1-like edge front end that reads printed letters in unseen fonts (Stage 38) | Letters only |
| Auditory cortex | Hearing | None | Not started |

## Where VEGA follows the goal, and where it drifted

The region-level design and the teaching follow the goal; the last few weeks drifted toward test scores, hand-built question data and early design changes, and the connectome side was set aside.

**Following the goal**

- VEGA is built from parts named for brain regions: a reader, a hippocampal memory, a prefrontal thinking loop, and speech with inner speech.
- It was taught in order: books first, then stories, then simulated daily lives, with correction on every answer.
- It uses only its own networks; no borrowed language model.
- It runs on free machines, and Stage 116 made training about twice as fast with the same results.
- Merging copies with a shared base works (Stage 117), the first real piece of the small-brains plan.
- Plain longer training kept paying off: the conversation network improved from 480,000 to 960,000 questions with no design change.

**Drifted**

- **Chasing tests.** Many stages were tuned to bAbI, ToMi and haystack scores rather than to general ability.
- **Hand-built question data.** The conversation and question kinds (Stages 118 and 120) come from templates with fixed answer lists. They teach the shapes of questions, the way test preparation does, more than general use of language.
- **A hand-written rule.** The perspective gate's room tracker (Stage 120) is a rule, not learned. It is labelled as a scaffold; the learned witness head is meant to replace it.
- **Design changes before enough training.** The extra layers (Stage 117) and day-steered recall (Stage 119) were added early, and neither helped.
- **Two VEGAs, never joined.** Stages 1–49 built a spiking model from the H01 connectome and Allen human data: columns at 1.5–3% of real neuron counts, eight association areas, a basal-ganglia loop, a dopamine critic and a letter-reading front end. It runs as a RASPUTIN tool. From Stage 50 on, reading, memory and conversation moved to standard learning networks named after brain regions, built separately. The two were never joined, and the full-scale ("8 layer") version, which needs a GPU and 64 GB or more, was set aside.
- **No full brain yet.** Everything is small, so the full brain that the small brains would plug into does not exist.

## Checklist before every task and plan

Answer these eight questions before starting a VEGA task or planning a stage, and record the answers in the training doc with the stage.

1. **General or narrow?** Does this move VEGA toward general ability, or only raise one test score?
2. **Brain reference?** Which part of the brain is the model for this, and does the change follow it?
3. **Training or a design change?** If it is a design change: what training was tried first (data, curriculum, length, sleep, reward), and what evidence shows training cannot fix it?
4. **Learned or hand-written?** If it is a rule, is it labelled a scaffold, and what learned part replaces it later?
5. **Full brain and small brains?** Does it fit the plan of a full brain plus small learner brains that study one subject each? Can what they learn be merged, taught or loaded separately?
6. **Hardware and money?** Does it run on free GitHub machines (4 cores, 16 GB, about 5.5 hours per job) or the 512 MB live server, and at what cost?
7. **Its own networks?** Is everything VEGA's own, with no borrowed language model?
8. **Honest measure?** How will it be measured, against people or age levels where possible, and what result would count as failure?

## What this changes about the next steps

The next stages put training and the small-brains plan ahead of new parts, and bring the full brain and the connectome back into view.

1. **Judge today's runs by the checklist.**
   - Running on 14 Dec: open answers by copying, the bigger world and question kinds, the perspective gate, the unified network, and the grown vocabulary.
   - Keep what passes the checklist. Label scaffolds as scaffolds.
   - Template-only parts (fixed question kinds) stay as test sets, not as the main way VEGA learns to talk.
2. **Train before altering.**
   - The open weaknesses are long-ago recall, counting and false belief.
   - Each first gets more and broader training before any new part: longer runs, a better curriculum, sleep-style replay of hard cases, and reward.
3. **Learn from real text.** Teach reading and conversation from freely licensed real text in school order, such as public-domain children's books and Simple English Wikipedia, rather than from templates.
4. **Make the small brains concrete.**
   - Define the shared base: reader, memory and prefrontal loop.
   - Build one small learner brain that can read, understand, research and communicate, send it to learn one subject, and hand the result to the full brain.
   - Compare the three ways of handing a skill back: merged (same size), taught (any size), and a skill pack.
5. **Plan the full brain.**
   - Revisit the full-scale "8 layer" model and the H01 connectome. It needed an estimated 64 GB of memory or more.
   - Check whether free GPU notebooks (Kaggle, Colab) or a cheap rental can train it, and how connectome statistics shape its wiring.
6. **Replace scaffolds.** The perspective gate's room tracker is replaced by the learned witness head once that head learns who saw what.

## Hardware and budget

Everything trains on free machines today; the full brain is the part that does not fit them.

| Resource | Limits | Used for |
| --- | --- | --- |
| GitHub Actions (public repo, free) | 4 cores, 16 GB RAM, about 5.5 hours per job (resumes from checkpoints), up to 20 jobs at once | All training runs |
| Claude's workspace | 2 cores, about 7 GB RAM, no GPU, cannot reach Wikipedia | Writing and checking code, small tests |
| Render free tier | 512 MB RAM, no PyTorch | RASPUTIN's live VEGA (numpy port) |
| Claude account usage | Resets in 5-hour windows; helpers pause when it runs out | Building and analysis |
| Free GPU notebooks (Kaggle, Colab) | Not yet used | Candidate for the full brain |
| Full-scale "8 layer" model | Estimated 64 GB RAM or more | Set aside since November |

Andrew's choice (late Nov 2026): free or rented hardware over buying a PC for now.
