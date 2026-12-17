# VEGA

VEGA is an attempt at a mind built from what is measured about the human brain. A spiking model of human
association cortex is generated from real data (H01 synapse-level electron microscopy, Allen human cell and synapse
physiology, macaque long-range tracing, a published basal-ganglia circuit, a dopamine critic). Beside it, trained
networks in the roles of reading cortex, hippocampus, prefrontal working memory and speech learn to read, remember
what they are told, reason over it and answer in their own words. The aim is a system that learns and grows on its
own and can show why it answered as it did.

It is not a brain and not full-scale. What it can and cannot do today is below, with the files that back each number.

The goal, the eight rules VEGA is built under, the ladder of abilities it climbs (rungs 1-7) and the checklist answered
before every task are in [`CHARTER.md`](CHARTER.md).

## Where VEGA stands (17 Dec 2026, Stage 132)

Numbers are on test items never used in training. The app's reading tab and the fixed battery
([`eval/`](eval/)) use `o133_read` from 17 Dec; the battery's other suites still test m129 and b125.

| ability | network | result | baseline to beat |
|---|---|---|---|
| Stories: 20 bAbI reasoning tasks, one network, one answer list | `runs/b129_eval` (network b129) | 19 of 20 tasks at 95 %+, mean error 2.5 % | MemN2N 7.5 %, Entity Network 0.5 % |
| Stories with made-up names it never saw | same | 92.0 % | |
| False-belief stories (ToMi) | same | 80.0 % | |
| Conversation: told facts, where things are now / long ago, pronouns, corrections, yesterday | `runs/m129_conv_copy` | mean error 13.0 %, 8 of 22 kinds at 95 %+ | |
| Reading unseen Simple English Wikipedia, fill-in-the-blank | `runs/o133_read` | 67.7 % right word (two pages: 69.4 %) | |
| Real questions about Wikipedia (SQuAD v1.1, one-word answers) | `runs/o133_read` | 29.4 % (with nights, `o133_read_night`: 30.0 %) | |
| Spiking cortex: cue-action learning; text routing; letters in unseen fonts | `synthetic-connectome/` | 95-97 %; 58-63 %; 87 % | see `synthetic-connectome/AUDIT.md` |

What is missing, honestly: the language networks are trained PyTorch models in brain roles, not the spiking model
itself; words are tied to nothing outside text (no grounding); what the hippocampus learns does not yet flow back into
the reader (consolidation); VEGA does not yet choose what to read (Stage 130 is the first step).

## Layout

| folder | what it is |
|---|---|
| `app/` | the VEGA desktop app (Windows, Linux): talk to the conversation, stories and reading networks. Download from Releases (`vega-app-*`). See `app/README.md`. |
| `synthetic-connectome/` | everything VEGA is made of: the spiking model (`synth/`), the training and test scripts (`scripts/`, mainly `hippo_events.py`), data, results, `AUDIT.md`, `METHODS.md` (working standards), `HANDOFF.md` (how the pieces fit), `PLAN.md` (research review and plan) |
| `runs/` | one folder per training job: result JSON, last part of the log, status. Trained networks are in releases, not git (below). |
| `eval/` | the fixed battery, its baseline, and the comparison run after every change |
| `models/` | `MANIFEST.json` (every trained network: run, file, size, checksum, release) and `release.py` (upload / fetch) |
| `warmind-neural-core/` | the spiking learner running inside the RASPUTIN assistant (`warmind-backend` repository) |
| `docs/` | the stage-by-stage history: `stages-001-080.md` (written log), `stages-081-131.md` (from commit messages) |

## Training runs

Training runs on GitHub's machines (`.github/workflows/vega.yml`, CPU only, up to 6 hours a job). Edit
`runs/jobs.json` and push: one job per entry, all at once, and each job pushes its results to `runs/<name>/`. Entry
fields: `name`, `script`, `flags`, `seed`, `questions`, `env` (extra variables). `{"per_machine": k, "jobs": [...]}`
puts k jobs side by side on one machine (`runs/run_pack.py`). A job whose `runs/<name>/` already holds its network is
tested, not trained; a job stopped at the time limit resumes from its checkpoint when pushed again.

Networks and checkpoints a job makes go to releases, listed in `runs/<name>/models.json`; any network a job starts
from (`INIT_PT=$GITHUB_WORKSPACE/runs/<run>/...pt`) is fetched back automatically. Locally:
`python models/release.py fetch <run>`.

## Trained networks

Networks are kept as GitHub release assets, not in git, so the repository stays small enough to clone:

* `models-canonical`: the networks the app ships and the battery tests.
* `models-archive`: every other finished network (500+), so any old run can be restored.

`python models/release.py fetch --canonical` puts the canonical ones back under `runs/`; `fetch <run> ...` any other.

## The battery

After every change to `synthetic-connectome/`, `app/` or `eval/` on main, `.github/workflows/vega-eval.yml` tests the
canonical networks on the same fixed items (`eval/battery.json`) and compares with `eval/baseline.json`. A drop of more
than 2 points on any test, or a test that stopped running, fails the check. The baseline changes only in its own
commit, when a better network becomes canonical. Locally:

```bash
python eval/scoreboard.py runs/b125_understanding          # one run's numbers
python eval/compare.py eval/baseline.json battery.json      # what got better or worse
```

## Running the spiking model locally

```bash
cd synthetic-connectome && pip install -r requirements.txt
python -m pytest tests -q                       # fast tests
python scripts/run_column.py --preset human_h01 # one human column fitted to H01
```

More in `synthetic-connectome/HANDOFF.md` (cookbook, interfaces, numbers and the files behind them).

## Data

Large source files (e.g. the Allen Synaptic Physiology database) are attached to the `Data` release. H01 is read from
BigQuery. Wikipedia text is Simple English Wikipedia (CC BY-SA 4.0).
