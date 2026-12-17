"""Stage 130: VEGA chooses its own lessons - the small brain's 2-column spiking cortex plans its study (STUDY=<policy>).

Andrew (16 Dec 2026): give VEGA the tools models like Claude are trained with, and teach it to use them to learn for
itself. The tools it has: reading pages, questions it can check against the page (real questions, fill-in-the-blank,
stories), and practice with correction. What it lacked is choosing for itself what to practise, from how its own
learning is going. Here it chooses.

EVERY BLOCK (STUDY_BLOCK training steps) VEGA takes a short quiz on items it never trains on (each task's held-out
"val" items, the same items every time, so a change in score is a change in VEGA, not in the questions), and chooses
the next block's lessons:
  1 real questions      people's questions about Wikipedia paragraphs (kinds 63-64)
  2 fill-in-the-blank   a sentence of a page with one word missing (kinds 61-62)
  3 stories             bAbI stories (tasks 1-21)
  4 review mistakes     lessons it got wrong in recent blocks, again (replay, as in sleep)
REWARD = learning progress: the change in its mean quiz score over the three skills since the last block (each skill
counts the same, so forgetting one skill while learning another is paid for). Curiosity as learning progress:
Kaplan & Oudeyer 2007, Gottlieb et al. 2013; a bandit over lessons rewarded by progress: Graves et al. 2017.

WHO CHOOSES (STUDY=):
  cortex  the 2-column spiking cortex (H01 columns, basal-ganglia loop, dopamine critic; synth/learner.py, as Stage
          122's hybrid) at STUDY_SCALE of real neuron counts. Its cue cells get a place code of what VEGA knows about its
          own learning: the three quiz scores, their last changes, how much of the study time is used. It is rewarded
          after every choice with the progress the block made (standardised: a dopamine-like prediction error).
  fixed   lessons 1, 2, 3 in turn (an even timetable; no review)
  random  any of the four, at random
  rule    the skill with the lowest quiz score (a hand-written "study your weakest subject" rule, for comparison only)
The same training time for every policy (QUESTIONS); the final test is hippo_events' own (test sets never seen).
STUDY_SEED: the planner's seed (the cortex's wiring and noise, the random policy), for repeats.

CHOOSING WHAT TO READ (Stage 132, STUDY_READ=<K shelves>). The reading lessons (real questions, fill-in-the-blank) no
longer come from any page at random: VEGA's own reader sorts the training pages onto K shelves by what they are about
(k-means over the mean word vector of each page's content words, as VEGA reads them; no titles, no categories, no
hand-made subjects), and before every reading block a second planner of the same kind (a second 2-column spiking cortex
for STUDY=cortex; a fixed round, random, or the weakest shelf for the other policies) chooses the shelf. Each shelf has
its own small held-out quiz (STUDY_SHELF_QUIZ items, from the held-out "val" pages that fall on it); the shelf planner's
cue cells get every shelf's score and its last change, and it is rewarded with the progress the block made ON THE SHELF
IT CHOSE (learning progress by region, as Oudeyer, Kaplan & Hafner 2007's intelligent adaptive curiosity), standardised
as the lesson planner's. What VEGA chose to read is also what its nights replay (scripts/night.py). Each shelf is
described in the log by the reader's own words nearest its centre (words of VEGA's word table; no page text).

Numbers only are written (study_<tag>.json): no page text. A resumed job keeps the log; the cortex starts afresh then
(its spiking network cannot be checkpointed) and the log says so.
"""
import collections, json, os, sys, time

import numpy as np

E = os.environ.get
ACTIONS = {1: "real_questions", 2: "fill_in_the_blank", 3: "stories", 4: "review_mistakes"}
SKILLS = [1, 2, 3]


def code(x, n):
    """signals (0..1) as place codes on n cue cells: a bump per signal at its value (as scripts/hybrid_choice.py)"""
    m = n // len(x); out = np.zeros(n)
    for j, v in enumerate(np.clip(x, 0, 1)):
        c = v * (m - 1); idx = np.arange(m)
        out[j * m:(j + 1) * m] = np.exp(-0.5 * ((idx - c) / max(1.0, m / 10)) ** 2)
    return out


class Study:
    def __init__(self, policy, T, tasks, judge, rng, path, seed=0, vec=None):
        seed = int(E("STUDY_SEED", seed)); rng = np.random.default_rng(1300 + seed)               # (the planner's own seed: VEGA's --seed must stay 0, its reader is seed 0's)
        self.policy, self.judge, self.rng, self.path = policy, judge, rng, path
        self.block = int(E("STUDY_BLOCK", 64)); qn = int(E("STUDY_QUIZ", 96))
        self.groups = {1: [k for k, t in enumerate(T) if t in (63, 64)], 2: [k for k, t in enumerate(T) if t in (61, 62)],
                       3: [k for k, t in enumerate(T) if t < 31]}
        self.skills = [g for g in SKILLS if self.groups[g]]                                          # (a smoke test may lack one)
        if len(self.skills) < 2: raise SystemExit(f"STUDY needs at least two of real questions, fill-in-the-blank and stories: {self.groups}")
        per = {g: max(1, (2 * qn) // len(v)) for g, v in self.groups.items() if v}                     # about 2 * qn quiz items per skill
        self.quiz = {g: [it for k in v for it in (tasks[T[k]].get("val") or tasks[T[k]]["test"])[:per[g]]] for g, v in self.groups.items() if v}
        self.mist = collections.deque(maxlen=int(E("STUDY_MISTAKES", 3000)))
        self.log = dict(stage="130 VEGA chooses its own lessons", policy=policy, block_steps=self.block, actions=ACTIONS,
                        quiz_items={ACTIONS[g]: len(v) for g, v in self.quiz.items()}, decisions=[], restarts=0)
        if os.path.exists(path):                                                                    # a resumed job: keep the log
            old = json.load(open(path)); self.log["decisions"] = old.get("decisions", []); self.log["restarts"] = old.get("restarts", 0) + 1
        self.act = self.log["decisions"][-1]["next"] if self.log["decisions"] else 1
        self.prev = None; self.dz = collections.deque(maxlen=50); self.L = None; self.t0 = time.time()
        if policy not in ("cortex", "fixed", "random", "rule"): raise SystemExit(f"STUDY={policy}: cortex, fixed, random or rule")
        if policy == "cortex": self.L = self._cortex(seed, len(ACTIONS)); self.n_cue = int(self.L.cue_cells_all.size)
        self.K = int(E("STUDY_READ", 0)); self.shelf = None; self.RL = None
        if self.K: self._shelves(T, tasks, vec, seed)

    def _cortex(self, seed, n_actions):
        repo = E("REPO_SC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        if repo not in sys.path: sys.path.insert(0, repo)
        try: import brian2  # noqa: F401
        except ImportError:
            import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "brian2", "scipy", "matplotlib"], check=True)
        cwd = os.getcwd(); os.chdir(repo)
        try:
            from synth.learner import build_learner_network, LearnerColumn, QUICK_SETTINGS, WTA_REF_POOL
            scale = float(E("STUDY_SCALE", 0.015))
            col = build_learner_network(n_scale=scale, seed=seed + 1, preset="human_h01_dendritic_v2", areas=None)   # two columns: the small brain
            L = LearnerColumn(col, genome=dict(eta=QUICK_SETTINGS["eta"], wta_ref_pool=WTA_REF_POOL), seed=seed + 1, structural=True,
                              surprise_gain=3.0, uncert_gain=2.0, fast=True, lean=True, selection="bg", da_kw={}, n_actions=n_actions, pattern_cues=True)
        finally: os.chdir(cwd)
        n_cue = int(L.cue_cells_all.size); self.log.setdefault("cortex", []).append(dict(n_scale=scale, columns=2, cue_cells=n_cue, choices=n_actions))
        print(f"study planner: 2-column spiking cortex, {n_cue} cue cells, {n_actions} choices", flush=True)
        return L

    # -- shelves (Stage 132) --------------------------------------------------------------------------------------------------------
    def _shelves(self, T, tasks, vec, seed):
        if vec is None: raise SystemExit("STUDY_READ needs the reader's page vectors")
        t0 = time.time(); K = self.K; rng = np.random.default_rng(1320 + seed)
        self.read_tasks = [k for g in (1, 2) for k in self.groups.get(g, [])]
        if not self.read_tasks: raise SystemExit("STUDY_READ: no reading lessons (kinds 61-64) to shelve")
        V = {k: vec(tasks[T[k]]["train"]) for k in self.read_tasks}
        X = np.concatenate(list(V.values())); mu = X.mean(0)
        unit = lambda A: (A - mu) / np.maximum(np.linalg.norm(A - mu, axis=1, keepdims=True), 1e-6)
        S = unit(X[rng.choice(len(X), min(len(X), 20000), replace=False)])
        C = S[[int(rng.integers(len(S)))]]                                                           # k-means++ start, then k-means (cosine)
        while len(C) < K:
            d = 1 - (S @ C.T).max(1); C = np.vstack([C, S[int(rng.choice(len(S), p=np.maximum(d, 0) / max(1e-9, np.maximum(d, 0).sum())))]])
        for _ in range(30):
            a = (S @ C.T).argmax(1)
            C = np.stack([S[a == j].mean(0) if (a == j).any() else C[j] for j in range(K)]); C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-6)
        self.cent, self.mu = C, mu; place = lambda A: (unit(A) @ C.T).argmax(1)
        self.on = {k: [np.nonzero(place(V[k]) == j)[0] for j in range(K)] for k in self.read_tasks}
        qn = int(E("STUDY_SHELF_QUIZ", 48)); self.squiz = {j: [] for j in range(K)}
        for k in self.read_tasks:
            its = tasks[T[k]].get("val") or tasks[T[k]]["test"]; pl = place(vec(its))
            for it, j in zip(its, pl): self.squiz[int(j)].append(it)
        for j in range(K): self.squiz[j] = [self.squiz[j][i] for i in rng.permutation(len(self.squiz[j]))[:qn]]
        self.sdz = collections.deque(maxlen=50); self.sprev = None; self.svisit = None
        if self.policy == "cortex": self.RL = self._cortex(seed + 7, K)
        self.log["reading"] = dict(shelves=K, pages_per_shelf=[int(sum(len(self.on[k][j]) for k in self.read_tasks)) for j in range(K)],
                                   quiz_per_shelf=[len(self.squiz[j]) for j in range(K)], decisions=[], build_s=round(time.time() - t0, 1))
        if E("STUDY_SHELF_WORDS", "1") == "1" and getattr(vec, "words", None):                     # the reader's own words nearest each shelf
            Wv, Wn = vec.words(); U = unit(Wv); self.log["reading"]["shelf_words"] = [[Wn[i] for i in np.argsort(-(U @ c))[:8]] for c in C]
        print("study: reading shelves", self.log["reading"]["pages_per_shelf"], "pages; quiz", self.log["reading"]["quiz_per_shelf"],
              self.log["reading"].get("shelf_words", ""), flush=True)

    def draw(self, k, n_items):
        """a training item of task index k: from the chosen shelf in a reading block, else any"""
        if self.shelf is not None and self.act in (1, 2) and k in getattr(self, "on", {}):
            ix = self.on[k][self.shelf]
            if len(ix): return int(ix[int(self.rng.integers(len(ix)))])
        return int(self.rng.integers(n_items))

    def _choose_shelf(self, frac, nxt):
        ss = {j: float(np.mean(self.judge(v))) if v else 0.0 for j, v in self.squiz.items()}; rw = prog = None
        if self.svisit is not None:                                                                  # progress on the shelf it chose last
            j0, s0 = self.svisit; prog = ss[j0] - s0; self.sdz.append(prog); sd = float(np.std(self.sdz)) if len(self.sdz) > 5 else 0.02
            rw = float(np.clip((prog - float(np.mean(self.sdz))) / max(sd, 1e-4) / 2, -1, 1))
            if self.RL is not None and self.RL.pending: self.RL.reward(rw)
            self.svisit = None
        d_ = {j: (ss[j] - self.sprev[j]) if self.sprev else 0.0 for j in ss}; self.sprev = ss; ch = None
        if nxt in (1, 2):
            if self.policy == "cortex":
                x = [ss[j] for j in range(self.K)] + [0.5 + 10 * d_[j] for j in range(self.K)] + [frac]
                ch = int(self.RL.trial(code(np.array(x), int(self.RL.cue_cells_all.size))).get("choice", 0))
            elif self.policy == "fixed": ch = 0 if self.shelf is None else (self.shelf + 1) % self.K
            elif self.policy == "random": ch = int(self.rng.integers(self.K))
            else: ch = min(range(self.K), key=lambda j: ss[j])
            ch = ch if 0 <= ch < self.K else 0; self.svisit = (ch, ss[ch])
        self.shelf = ch
        self.log["reading"]["decisions"].append(dict(quiz=[round(ss[j], 3) for j in range(self.K)], progress=None if prog is None else round(prog, 4),
                                                     reward=None if rw is None else round(rw, 3), shelf=ch))

    # -- lessons --------------------------------------------------------------------------------------------------------------------
    def tasks_now(self):
        """task indices to draw this block's lessons from, or None: review mistakes"""
        if self.act == 4 and len(self.mist) >= 64: return None
        return self.groups.get(self.act) or sum(self.groups.values(), [])                              # (a missing skill: all lessons)

    def review(self, n):
        return [self.mist[int(self.rng.integers(len(self.mist)))] for _ in range(n)]

    def saw(self, items, right):
        for it, r in zip(items, right):
            if not r: self.mist.append(it)

    # -- choosing -------------------------------------------------------------------------------------------------------------------
    def decide(self, step, frac):
        if step % self.block: return
        t1 = time.time(); sc = {g: float(np.mean(self.judge(v))) for g, v in self.quiz.items()}; tq = time.time() - t1
        mean = float(np.mean([sc[g] for g in self.skills]))
        prog = None if self.prev is None else mean - self.prev["mean"]
        rw = None
        if prog is not None:                                                                        # learning progress, standardised
            self.dz.append(prog); sd = float(np.std(self.dz)) if len(self.dz) > 5 else 0.01
            rw = float(np.clip((prog - float(np.mean(self.dz))) / max(sd, 1e-4) / 2, -1, 1))
            if self.L is not None and self.L.pending: self.L.reward(rw)
        d_ = {g: (sc[g] - self.prev["sc"][g]) if self.prev else 0.0 for g in self.skills}
        t2 = time.time()
        if self.policy == "cortex":
            x = [sc.get(g, 0.0) for g in SKILLS] + [0.5 + 10 * d_.get(g, 0.0) for g in SKILLS] + [frac]
            nxt = int(self.L.trial(code(np.array(x), self.n_cue)).get("choice", 1))
        elif self.policy == "fixed": nxt = self.skills[(self.skills.index(self.act) + 1) % len(self.skills)] if self.act in self.skills else self.skills[0]
        elif self.policy == "random": nxt = int(self.rng.integers(1, 5))
        else: nxt = min(self.skills, key=lambda g: sc[g])
        nxt = nxt if nxt in ACTIONS else self.skills[0]
        self.log["decisions"].append(dict(step=step, did=self.act, quiz={ACTIONS[g]: round(sc[g], 4) for g in self.skills}, mean=round(mean, 4),
                                          progress=None if prog is None else round(prog, 5), reward=None if rw is None else round(rw, 3),
                                          next=nxt, quiz_s=round(tq, 1), choose_s=round(time.time() - t2, 1), mistakes=len(self.mist)))
        if self.K: t3 = time.time(); self._choose_shelf(frac, nxt); self.log["decisions"][-1].update(shelf=self.shelf, shelf_s=round(time.time() - t3, 1))
        self.prev = dict(sc=sc, mean=mean); self.act = nxt
        D = self.log["decisions"]; n = len(D)
        if n % 10 == 0 or n < 3:
            last = D[-50:]
            self.log.update(minutes=round((time.time() - self.t0) / 60, 1),
                            recent_shares={ACTIONS[a]: round(float(np.mean([d["next"] == a for d in last])), 3) for a in ACTIONS},
                            shares={ACTIONS[a]: round(float(np.mean([d["next"] == a for d in D])), 3) for a in ACTIONS})
            if self.K:
                R = [d["shelf"] for d in self.log["reading"]["decisions"] if d["shelf"] is not None]
                self.log["reading"]["shares"] = [round(float(np.mean([r == j for r in R])), 3) if R else 0.0 for j in range(self.K)]
            json.dump(self.log, open(self.path, "w"), indent=0)
            print("study", n, "decisions; quiz", {ACTIONS[g][:9]: round(sc[g], 3) for g in self.skills}, "recent choices", self.log["recent_shares"], flush=True)

    def finish(self):
        D = self.log["decisions"]
        if D: self.log.update(shares={ACTIONS[a]: round(float(np.mean([d["next"] == a for d in D])), 3) for a in ACTIONS}, last_quiz=D[-1]["quiz"],
                              mean_progress_per_block=round(float(np.mean([d["progress"] for d in D if d["progress"] is not None] or [0])), 5))
        if self.K:
            R = [d["shelf"] for d in self.log["reading"]["decisions"] if d["shelf"] is not None]
            self.log["reading"].update(shares=[round(float(np.mean([r == j for r in R])), 3) if R else 0.0 for j in range(self.K)],
                                       last_quiz=self.log["reading"]["decisions"][-1]["quiz"] if self.log["reading"]["decisions"] else None)
        self.log["done"] = True; json.dump(self.log, open(self.path, "w"), indent=0)
