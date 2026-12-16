# Making one canonical VEGA on main (draft, 16 Dec 2026)

**Status: proposal. Nothing here has been pushed, merged or uploaded.** Items marked *GUESS* are choices made without
Andrew's word and are easy to change.

## Where things are

* `main` is a 3-line README. All of VEGA lives on `vega-runs` (861 commits, Stage 131), which grew from `main` (no
  history conflict). Older lines: `neural-core` (to Stage 98, holds `PLAN.md`), `vega-bundle` (the reader/data bundle
  the CI unpacks), `vega-app-shots` (app screenshots), `machine-probe`, and 53 `stage81*` experiment branches.
* `vega-runs` holds 513 trained networks (3.8 GB of `.pt` files) in git; the repository's pack is 5.7 GB.
* Docs are spread over 6 READMEs; the stage log stops at Stage 80 and Stages 81-131 exist only in commit messages.
* The app cites a "VEGA charter" (rule 3; rung 5 of its ladder) that is in no branch or commit.
* There is no fixed test set run after every change (PLAN.md section 3, "one VEGA, one battery").

## What this draft does (branch `claude/project-thread-lapwjf`, from `vega-runs` @ 708598c)

1. **One README** at the root: what VEGA is, where it stands with numbers and files, layout, how to train, where
   networks are, the battery. `synthetic-connectome/README.md` (the 4,500-line stage log) moves to
   `docs/stages-001-080.md`; Stages 81-131 are collected from commit messages into `docs/stages-081-131.md`;
   `runs/README.md` is folded into the root README. References in HANDOFF, METHODS and NEURAL_CORE are updated.
   *GUESS:* `app/README.md` stays, because it is the download page the app's release notes link to.
2. **PLAN.md** copied from `neural-core` into `synthetic-connectome/PLAN.md` (it was not on `vega-runs`).
3. **Trained networks as releases**: `models/MANIFEST.json` lists all 513 networks (run, file, size, sha256, release);
   `models/release.py` uploads them (`upload --go`) and fetches them back with checksum checks. Two releases:
   `models-canonical` (the 4 files the app and battery need) and `models-archive` (the other 509). `.pt` files are
   removed from the tree (they stay in `vega-runs` history) and ignored by `.gitignore`.
4. **Fixed battery** in `eval/`: three suites, one per app network (conversation `m129_conv_copy`, stories
   `b125_understanding`, reading `w130_wiki_read`), 180 metrics, `baseline.json` from their own test results,
   `compare.py` fails on a drop of more than 2 points or a test that stopped running. `.github/workflows/vega-eval.yml`
   runs it on every push and pull request to `main` that touches the model, the app or the battery.
   *GUESS:* the canonical networks are the ones the app ships today, not the newer `m130`, `b129`, `q129`, `w131`.
   *GUESS:* 2-point tolerance. *Untested:* the workflow has not run; test time for three suites on one machine is unknown.
5. **CHARTER.md: not written.** Waiting for Andrew's text.

## Steps to finish, in order

| # | step | undoable? | who |
|---|---|---|---|
| 1 | Andrew reviews this draft and sends the charter text | yes | Andrew |
| 2 | Push the work branch and open a PR into `main` (so the diff can be read on GitHub) | yes | Claude, on Andrew's go |
| 3 | Create releases `models-canonical`, `models-archive`; `python models/release.py upload --go` (3.8 GB, ~513 uploads) | yes (assets can be deleted) | Claude, on Andrew's go |
| 4 | Point the training workflow at `main`: results JSON committed to `runs/<name>/`, the `.pt` uploaded to `models-archive` and added to the manifest instead of committed; a `fetch` step before jobs that use `INIT_PT`; `vega-app.yml` fetches canonical networks before `app/assemble.py` | yes | Claude |
| 5 | Land on `main` as a clean snapshot (decided by Andrew, 16 Dec) | hard to undo cleanly | Claude, on Andrew's go |
| 6 | First battery run on `main`; compare by hand with the baseline; if they agree, its numbers become the baseline | yes | Claude |
| 7 | Freeze `vega-runs` as the archive of the full history (no more training pushes there) | yes | Claude |
| 8 | Later, separately: delete the 53 `stage81*` branches and other stale ones (their results are in `runs/`) | **no** | Andrew decides |
| 9 | Later: update `warmind-backend`'s stale (Nov 27) VEGA reader from the canonical networks | yes | separate thread |

### The choice in step 5: how the code reaches `main`

* **Clean snapshot (chosen by Andrew, 16 Dec 2026):** one commit on `main` with this branch's files, no `.pt`. `main` clones at roughly
  300 MB instead of ~5.7 GB. `vega-runs` keeps every commit as the archive; the snapshot commit names the
  `vega-runs` commit it came from.
* **Merge with history:** every one of the 861 commits on `main`, so `git log` and `git blame` work on `main`, but
  every clone of `main` downloads all the old networks (~5.7 GB), because they are in that history.

## Open questions for Andrew

1. The charter text (rules and ladder of rungs). Should it go in `CHARTER.md` at the root?
2. Which networks are canonical: the app's current ones (this draft) or the newest (`m130`, `b129`, `q129`/`w131`)?
3. ~~Clean snapshot or merge with history?~~ Clean snapshot.
4. Should the stage experiment branches be deleted once the networks are safe in releases?
