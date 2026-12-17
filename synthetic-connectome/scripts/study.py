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
    def __init__(self, policy, T, tasks, judge, rng, path, seed=0):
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
        if policy == "cortex": self._cortex(seed)
        elif policy not in ("fixed", "random", "rule"): raise SystemExit(f"STUDY={policy}: cortex, fixed, random or rule")

    def _cortex(self, seed):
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
            self.L = LearnerColumn(col, genome=dict(eta=QUICK_SETTINGS["eta"], wta_ref_pool=WTA_REF_POOL), seed=seed + 1, structural=True,
                                   surprise_gain=3.0, uncert_gain=2.0, fast=True, lean=True, selection="bg", da_kw={}, n_actions=len(ACTIONS), pattern_cues=True)
        finally: os.chdir(cwd)
        self.n_cue = int(self.L.cue_cells_all.size); self.log.update(cortex=dict(n_scale=scale, columns=2, cue_cells=self.n_cue))
        print("study planner: 2-column spiking cortex,", self.n_cue, "cue cells", flush=True)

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
        self.prev = dict(sc=sc, mean=mean); self.act = nxt
        D = self.log["decisions"]; n = len(D)
        if n % 10 == 0 or n < 3:
            last = D[-50:]
            self.log.update(minutes=round((time.time() - self.t0) / 60, 1),
                            recent_shares={ACTIONS[a]: round(float(np.mean([d["next"] == a for d in last])), 3) for a in ACTIONS},
                            shares={ACTIONS[a]: round(float(np.mean([d["next"] == a for d in D])), 3) for a in ACTIONS})
            json.dump(self.log, open(self.path, "w"), indent=0)
            print("study", n, "decisions; quiz", {ACTIONS[g][:9]: round(sc[g], 3) for g in self.skills}, "recent choices", self.log["recent_shares"], flush=True)

    def finish(self):
        D = self.log["decisions"]
        if D: self.log.update(shares={ACTIONS[a]: round(float(np.mean([d["next"] == a for d in D])), 3) for a in ACTIONS}, last_quiz=D[-1]["quiz"],
                              mean_progress_per_block=round(float(np.mean([d["progress"] for d in D if d["progress"] is not None] or [0])), 5))
        self.log["done"] = True; json.dump(self.log, open(self.path, "w"), indent=0)
