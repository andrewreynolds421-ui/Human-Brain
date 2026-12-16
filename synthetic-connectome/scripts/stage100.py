"""Stage 100: VEGA's life as training and test data for the hippocampus (scripts/hippo_events.py).

Each simulated life (scripts/life.py) is 30 days of short episodes with questions at the end of each day.
This module turns every question into an item in hippo_events' format, so the whole Stage 99 training
recipe (cosine schedule, prioritise weak kinds, mixed batches, validation split) runs on it unchanged.

What VEGA is allowed to see when it answers decides the condition (env LIFE):

  floor   today's VEGA: no lasting store, only its working window - the last MAX_SENT sentences it read.
          Anything said before that is gone.
  store   a lasting episode store with no forgetting (the upper bound): every sentence from the start of
          the life up to the question is kept as an event and the hippocampus recalls over all of them.

Forgetting, recall strengthening and sleep consolidation are later conditions and change what the store
keeps; they are not in this file yet.

Question kinds become hippo_events "tasks" (so accuracy, step hits and --prio work per kind):
  1 now, 2 long_ago, 3 told_once, 4 changed, 5 never ("unknown" is the right answer).
"""
import os

import numpy as np

import life

KINDS = ["now", "long_ago", "told_once", "changed", "never"]
FLOOR_SENT = int(os.environ.get("LIFE_WINDOW", 50))       # working window of the floor condition (= hippo_events MAX_SENT)
N_TRAIN = int(os.environ.get("LIFE_TRAIN", 300))          # lives to train on (about 330 questions each)
N_TEST = int(os.environ.get("LIFE_TEST", 20))             # lives held out for testing (seeds never trained on)
TEST_BASE = 100_000                                       # test lives use seeds from here up


def items_of(L, mode):
    """Every question of one life as hippo_events items for one condition."""
    sents, where, sday = [], {}, []                       # sday: the day each sentence was heard (Stage 100b day stamp)                                 # all sentences in reading order; (day, episode, i) -> position
    by_day = {}                                           # day -> number of sentences read by the end of that day
    for ep in L["episodes"]:
        for i, s in enumerate(ep["sents"]):
            where[(ep["day"], ep["episode"], i)] = len(sents); sents.append([str(w) for w in s]); sday.append(int(ep["day"]))
        by_day[ep["day"]] = len(sents)
    out = []
    for q in L["questions"]:
        upto = by_day[q["day"]]                           # questions come at the end of their day
        lo = max(0, upto - FLOOR_SENT) if mode == "floor" else 0
        seen = sents[lo:upto]
        supp = [where[tuple(s)] - lo for s in q["supp"]]
        if any(p < 0 for p in supp): supp = None          # a supporting sentence is outside what VEGA can see
        it = dict(sents=seen, q=[str(w) for w in q["q"]], ans=tuple(str(w) for w in q["ans"]), supp=supp,
                  kind=q["kind"], delay=q["delay"], day=q["day"], age=q["day"] - np.asarray(sday[lo:upto], np.int8),   # days ago, per sentence
                  days_back=q.get("days_back"))                   # Stage 118: the age a long_ago question asks for (else None)
        it["say"] = say(it["q"], it["ans"], it["kind"])
        if mode == "store": it.update(lref=L["seed"], life=sents)   # the whole life, so the reader can read it once (hippo_events read_fast)
        out.append(it)
    return out


def load(mode):
    """hippo_events-style (tasks, allc): one task per question kind, train lives and held-out test lives."""
    if mode not in ("floor", "store"): raise ValueError(f"LIFE must be floor or store, not {mode!r}")
    tasks = {k + 1: dict(name=f"life{k + 1}_{n}", train=[], test=[]) for k, n in enumerate(KINDS)}
    for split, seeds in (("train", range(N_TRAIN)), ("test", range(TEST_BASE, TEST_BASE + N_TEST))):
        for seed in seeds:
            for it in items_of(life.live(seed), mode):
                tasks[KINDS.index(it["kind"]) + 1][split].append(it)
    allc = sorted({it["ans"] for t in tasks.values() for it in t["train"] + t["test"]})
    for t in tasks.values():
        for it in t["train"] + t["test"]: it["cands"] = allc; it["y"] = allc.index(it["ans"])
    return tasks, allc


def say(q, ans, kind):
    """Stage 105: the full-sentence answer VEGA should say (built from the question and the answer word)."""
    q, a = list(q), ans[0]
    if kind == "never" or a == "unknown": return ["i", "do", "not", "know"]
    if q[:2] == ["where", "is"]:                                   # where is the cup now -> the cup is in the garden now
        return q[2:4] + ["is", "in", "the", a] + q[4:]
    if q[:2] == ["where", "was"]:                                  # where was the cup two days ago -> the cup was in the garden two days ago
        return q[2:4] + ["was", "in", "the", a] + q[4:]
    if q[:2] == ["where", "does"]:                                 # where does alice live -> alice lives in the hall
        return [q[2], "lives", "in", "the", a]
    if q[:2] == ["what", "is"] and q[-1] == "called":              # what is tom s dog called -> tom s dog is called rex
        return q[2:-1] + ["is", "called", a]
    return ["it", "is", a]


DELAYS = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 14), (15, 29)]


def by_delay(items):
    """Test items grouped by how many days before the question their answer was decided."""
    groups = {}
    for lo, hi in DELAYS:
        g = [it for it in items if it["delay"] is not None and lo <= it["delay"] <= hi]
        if g: groups[f"{lo}" if lo == hi else f"{lo}-{hi}"] = g
    return groups


def stats(mode, n=5):
    """How much each condition has to search, and how often the answer is still in view."""
    S, inview, kinds = [], [], {}
    for seed in range(n):
        for it in items_of(life.live(seed), mode):
            S.append(len(it["sents"])); ok = it["supp"] is not None or it["kind"] == "never"
            inview.append(ok); kinds.setdefault(it["kind"], []).append(ok)
    return dict(mode=mode, sentences_mean=round(float(np.mean(S)), 1), sentences_max=int(max(S)),
                answer_in_view=round(float(np.mean(inview)), 3), by_kind={k: round(float(np.mean(v)), 3) for k, v in kinds.items()})


if __name__ == "__main__":
    for m in ("floor", "store"): print(stats(m))
