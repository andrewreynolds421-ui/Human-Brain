"""Stage 147: small steps from the two-choice lesson up to Pong, all with the dopamine rule of Stage 146.

Every step asks the culture the same kind of question once a second: one of four spots is pulsed, and one of two output
groups should answer. What changes is where the questions come from.

  lessons   two separate two-choice lessons, mixed at random (spots A/B and spots C/D)
  track     a target wanders on a line; the spot says whether it is left or right of the culture's marker, near or far;
            the answer moves the marker, so each answer shapes the next question
  pong      the same, but the target is a bouncing ball and only its height when it arrives counts

Unlike Stage 145's Pong, the culture is told where the ball is RELATIVE to its paddle; there it was never told where
its own paddle was. Dopamine follows each answer: up when it was right, down when wrong, minus the recent average.

Arms: untrained, by_hand (right links strong, wrong ones weak: can this be solved at all?), dopamine, shuffled (fake
dopamine); for `pong` also track_first (taught the moving target, then tested on Pong), track_first_fake (the same
with fake dopamine) and track_then_pong (taught the moving target, then Pong), and long / long_fake (Pong alone for the same total time as track_then_pong); and for `lessons` also in_turn (all of lesson 1, then all of lesson 2: is the first one forgotten?).
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth.organoid import grown

SPOTS = [(-150, -120), (150, -120), (-150, 480), (150, 480)]        # A, B below the outputs; C, D above
GROUPS = [(-150, 180), (150, 180)]
# Stage 149, pickier tags: (pairing window ms, reverse order takes away, credit only unusual tags, dopamine strength)
# The strength is scaled so that a typical tag has the same effect under every rule.
TAGS = dict(w10=(10, 0, False, 0.43), w5=(5, 0, False, 0.7), signed=(20, 1, False, 0.53), signed10=(10, 1, False, 0.79),
            signed5=(5, 1, False, 1.15), unusual=(20, 0, True, 0.21), w40=(40, 0, False, 0.21),
            slow=(20, 0, False, 0.1), same=(20, 0, False, 0.3), perfect=(20, 0, False, 0.3))
# perfect: code wipes every tag except those on links from the pulsed spot into the two groups (a test, not a rule)
GROW = (20, 0.2)            # how often (questions) weak links are replaced, and how weak


class Lessons:
    def __init__(self, rng, only=None):
        self.rng, self.only, self.got = rng, only, [[], []]

    def ask(self):
        pair = int(self.rng.integers(2)) if self.only is None else self.only
        self.s = 2 * pair + int(self.rng.integers(2))
        return self.s

    def answer(self, side):
        good = side == self.s % 2
        self.got[self.s // 2].append(good)
        return good

    def score(self):
        return dict(score=float(np.mean(self.got[0] + self.got[1])),
                    lesson1=float(np.mean(self.got[0] or [np.nan])), lesson2=float(np.mean(self.got[1] or [np.nan])))


class Track:
    """Line from 0 to 1. Score: share of the time the marker is within 0.15 of the target."""
    MOVE, NEAR = 0.08, 0.15

    def __init__(self, rng):
        self.rng, self.me, self.it, self.v, self.on, self.good = rng, .5, rng.random(), .03, [], []

    def ask(self):
        d = self.it - self.me
        self.side = int(d > 0)
        return self.side + 2 * (abs(d) > self.NEAR)

    def answer(self, side):
        good = side == self.side
        self.me = float(np.clip(self.me + self.MOVE * (2 * side - 1), 0, 1))
        self.move()
        self.good.append(good)
        return good

    def move(self):
        if self.rng.random() < .05:
            self.v *= -1
        self.it += self.v
        if not 0 <= self.it <= 1:
            self.v *= -1; self.it = float(np.clip(self.it, 0, 1))
        self.on.append(abs(self.it - self.me) < self.NEAR)

    def score(self):
        return dict(score=float(np.mean(self.on)), right=float(np.mean(self.good)))


class Pong(Track):
    """Ball crosses the court in 12 answers each way; paddle covers a quarter of the height, as in Stage 145.
    Score: share of arriving balls that are hit."""
    NEAR = .125

    def __init__(self, rng):
        super().__init__(rng); self.hits = []; self.serve()

    def serve(self):
        self.x, self.vx = 0.0, 1 / 12
        self.it, self.v = float(self.rng.random()), float(self.rng.choice([-1, 1]) * self.rng.uniform(.02, .05))

    def move(self):
        self.x += self.vx; self.it += self.v
        if not 0 <= self.it <= 1:
            self.v *= -1; self.it = float(np.clip(self.it, 0, 1))
        if self.x <= 1e-9:
            self.vx = 1 / 12
        if self.x >= 1 - 1e-9:
            hit = abs(self.it - self.me) <= self.NEAR
            self.hits.append(hit)
            if hit:
                self.vx = -1 / 12
            else:
                self.serve()

    def score(self):
        return dict(score=float(np.mean(self.hits)), right=float(np.mean(self.good)), balls=len(self.hits))


WORLDS = dict(lessons=Lessons, track=Track, pong=Pong)


def setup(c, seed, world):
    at = lambda x, y: np.hypot(c.pos[:, 0] - x, c.pos[:, 1] - y)
    els = [int(np.argmin(np.hypot(c.el_pos[:, 0] - x, c.el_pos[:, 1] - y))) for x, y in SPOTS]
    # crossed pairs: half of all cultures, and in `lessons` each lesson separately
    cross = [seed % 2, (seed // 2) % 2 if world == "lessons" else seed % 2]
    return els, [np.flatnonzero((at(*g) < 140) & c.is_e) for g in GROUPS], cross


def play(c, lay, w, rng, n, arm=None, eta=.3, grow=None):
    """Ask n questions, one a second. arm=None: synapses fixed. grow=(every, weak): new links sprout (Stage 148)."""
    els, groups, cross = lay
    mode = "dopamine" if arm else False
    c.tau_elig = 500.0
    usual, right, past = np.ones(2), [], []
    for _ in range(n):
        s = w.ask()
        if arm and getattr(c, "elig", None) is not None:
            c.elig[:] = 0
        t, i = c.run(160, [(10 + 50 * k, els[s]) for k in range(3)], mode)
        ok = ((t - 10) % 50 >= 3) & (t > 10)
        m = np.bincount(i[ok], minlength=c.n)
        m = np.array([m[g].mean() for g in groups])
        z = m / np.maximum(usual, .02)
        usual += .03 * (m - usual) if len(right) > 30 else (m - usual) / (len(right) + 1)
        a = int(rng.integers(2)) if z[0] == z[1] else int(z[1] > z[0])
        good = w.answer(a ^ cross[s // 2])
        if arm:
            da = good - (np.mean(right[-20:]) if right else .5)
            past.append(da)
            if getattr(c, "perfect_credit", False):
                near = np.hypot(*(c.pos - c.el_pos[els[s]]).T) < 120
                c.elig *= near[c.pre] & np.isin(c.post, np.concatenate(groups))
            c.dopamine(da if arm != "shuffled" else past[rng.integers(len(past))], eta)
        right.append(bool(good))
        c.run(840, plastic=False)
        if grow and arm and len(right) % grow[0] == 0:
            c.sprouted = getattr(c, "sprouted", 0) + c.turnover(np.random.default_rng(len(right)), grow[1])
    return right


def by_hand(c, lay):
    els, groups, cross = lay
    for s, e in enumerate(els):
        near = np.hypot(*(c.pos - c.el_pos[e]).T) < 120
        for g in (0, 1):
            m = c.ee & near[c.pre] & np.isin(c.post, groups[g])
            c.w[m] = np.minimum(c.w[m] * 4, c.w_max) if g == (s % 2) ^ cross[s // 2] else c.w[m] * .1


def right_share(c, lay):
    """Share of the output groups' excitatory input that comes from the right spots, minus the wrong spots' share."""
    els, G, cross = lay
    into = c.ee & np.isin(c.post, np.concatenate(G))
    v = np.zeros(2)
    for s, e in enumerate(els):
        near = np.hypot(*(c.pos - c.el_pos[e]).T) < 120
        for g in (0, 1):
            v[int(g == (s % 2) ^ cross[s // 2])] += c.w[c.ee & near[c.pre] & np.isin(c.post, G[g])].sum()
    return float((v[1] - v[0]) / c.w[into].sum())


def one(a):
    world, seed, arms, n, n_test = a
    t0, c = time.time(), grown(seed)
    c.run(1000, plastic=False)
    lay = setup(c, seed, world)

    def test(x, glu_off=False):
        x = copy.deepcopy(x); x.block_glu = glu_off
        w = WORLDS[world](np.random.default_rng(50 + seed))
        play(x, lay, w, np.random.default_rng(60 + seed), n_test)
        return w.score()
    out, curve, sprouted = {}, {}, {}
    for arm in arms:
        d = copy.deepcopy(c)
        if "@" in arm:                                              # dopamine@rule, shuffled@rule
            kind, rule, *times = arm.split("@")                     # dopamine@slow@3 = three times the practice
            d.tau_pair, d.tag_minus, d.only_unusual, eta = TAGS[rule]
            d.perfect_credit = rule == "perfect"
            r = play(d, lay, WORLDS[world](np.random.default_rng(7 + seed)), np.random.default_rng(8 + seed),
                     n * int(times[0]) if times else n, kind, eta)
            curve[arm] = [float(np.mean(x)) for x in np.array_split(r, 6)]
        elif "+grow" in arm:                                          # dopamine+grow, shuffled+grow[:every:weak]
            kind, _, opt = arm.partition("+grow")
            every, weak = (float(x) for x in opt.split(":")[1:]) if opt else GROW
            r = play(d, lay, WORLDS[world](np.random.default_rng(7 + seed)), np.random.default_rng(8 + seed), n, kind,
                     grow=(int(every), weak))
            curve[arm] = [float(np.mean(x)) for x in np.array_split(r, 6)]
            sprouted[arm] = d.sprouted / int(c.ee.sum())
        elif arm == "by_hand":
            by_hand(d, lay)
        elif arm == "in_turn":
            for k in (0, 1):
                play(d, lay, Lessons(np.random.default_rng(70 + seed + k), only=k), np.random.default_rng(80 + seed), n // 2, arm)
                if k == 0:
                    out["in_turn_halfway"] = test(d)
        elif arm.startswith("long"):
            play(d, lay, WORLDS[world](np.random.default_rng(7 + seed)), np.random.default_rng(8 + seed), 2 * n,
                 "shuffled" if arm == "long_fake" else "dopamine")
        elif arm.startswith("track_"):
            kind = "shuffled" if arm.endswith("fake") else "dopamine"
            play(d, lay, Track(np.random.default_rng(7 + seed)), np.random.default_rng(8 + seed), n, kind)
            if arm == "track_then_pong":                            # one culture gives both results
                out["track_first"] = test(d)
                play(d, lay, Pong(np.random.default_rng(9 + seed)), np.random.default_rng(10 + seed), n, kind)
        elif arm != "untrained":
            r = play(d, lay, WORLDS[world](np.random.default_rng(7 + seed)), np.random.default_rng(8 + seed), n, arm)
            curve[arm] = [float(np.mean(x)) for x in np.array_split(r, 6)]
        out[arm] = dict(test(d), share=right_share(d, lay))
        if arm == "dopamine":
            out["trained_gluoff"] = test(d, True)
    print(f"{world} culture {seed}: {time.time() - t0:.0f} s", flush=True)
    return dict(seed=seed, cross=lay[2], arms=out, curve=curve, sprouted=sprouted)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("world", choices=list(WORLDS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(16)))
    ap.add_argument("--arms", nargs="+", default=["untrained", "by_hand", "dopamine", "shuffled"])
    ap.add_argument("--train", type=int, default=1800)
    ap.add_argument("--test", type=int, default=400)
    ap.add_argument("--out")
    a = ap.parse_args()
    with Pool(4) as p:
        R = p.map(one, [(a.world, s, a.arms, a.train, a.test) for s in a.seeds], chunksize=1)
    base = np.array([r["arms"]["untrained"]["score"] for r in R])
    for k in R[0]["arms"]:
        d = np.array([r["arms"][k]["score"] for r in R]) - base
        print(f"  {k:16s} " + "  ".join(f"{f} {np.nanmean([r['arms'][k][f] for r in R]):.3f}" for f in R[0]["arms"][k]) +
              f"  minus untrained {d.mean():+.3f} (se {d.std(ddof=1) / len(d) ** .5:.3f})" +
              ("  training " + " ".join("%.2f" % x for x in np.mean([r["curve"][k] for r in R], 0)) if k in R[0]["curve"] else ""))
    for k in R[0]["sprouted"]:
        print(f"  {k}: links replaced, as a share of all: {np.mean([r['sprouted'][k] for r in R]):.2f}")
    for name, pick in (("straight", 0), ("crossed", 1)):           # by pairing; for `lessons`, by lesson
        v = {k: [r["arms"][k][f"lesson{j + 1}"] if a.world == "lessons" else r["arms"][k]["score"]
                 for r in R for j in range(2 if a.world == "lessons" else 1) if r["cross"][j] == pick] for k in R[0]["arms"]}
        print(f"  {name}: " + "  ".join(f"{k} {np.mean(x):.3f}" for k, x in v.items() if x))
    if a.out:
        json.dump(dict(args=vars(a), rows=R), open(a.out, "w"), indent=1)
