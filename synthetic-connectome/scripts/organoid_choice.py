"""Stage 146: the simplest lesson. Pulse spot A -> output group 1 should fire more; spot B -> group 2.

The testbed of learning/rstdp.py, moved into a grown culture, where thousands of other synapses are tagged as well.
In half the cultures the pairing is crossed (A's answer is the farther group), so nearness cannot pass for learning.
Arms train copies of the same culture, then are tested with synapses fixed:

  untrained; dopamine (right = up, wrong = down, minus the recent average); shuffled (dopamine values from the run's
  own past, at random); stdp (every pairing counts, no dopamine); trained_gluoff; by_hand (the right links set strong,
  the wrong ones weak: what a perfect teacher could do)
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth.organoid import grown

ARMS = ["dopamine", "shuffled", "stdp"]
SPOTS = [(-150, -120), (150, -120)]
GROUPS = [(-150, 180), (150, 180)]


def setup(c, seed):
    at = lambda x, y: np.hypot(c.pos[:, 0] - x, c.pos[:, 1] - y)
    els = [int(np.argmin(np.hypot(c.el_pos[:, 0] - x, c.el_pos[:, 1] - y))) for x, y in SPOTS]
    return els, [np.flatnonzero((at(*g) < 140) & c.is_e) for g in GROUPS], seed % 2


def trials(c, els, groups, cross, rng, n, arm=None, eta=0.0, gap=1000):
    """One trial a second. Returns right/wrong per trial. arm=None: fixed synapses."""
    mode = {"stdp": True, None: False}.get(arm, "dopamine")
    c.tau_elig = 500.0
    usual, right, past = np.ones(2), [], []
    for _ in range(n):
        s = int(rng.integers(2))
        if mode == "dopamine" and getattr(c, "elig", None) is not None:
            c.elig[:] = 0                                           # a trial's tags do not carry over (as in rstdp.py)
        t, i = c.run(160, [(10 + 50 * k, els[s]) for k in range(3)], mode)
        ok = ((t - 10) % 50 >= 3) & (t > 10)                        # leave out the pulse itself
        m = np.bincount(i[ok], minlength=c.n)
        m = np.array([m[g].mean() for g in groups])
        z = m / np.maximum(usual, .02)
        usual += .03 * (m - usual) if len(right) > 30 else (m - usual) / (len(right) + 1)
        a = int(rng.integers(2)) if z[0] == z[1] else int(z[1] > z[0])
        good = a == (s ^ cross)
        if arm in ("dopamine", "shuffled"):
            da = good - (np.mean(right[-20:]) if right else .5)
            past.append(da)
            c.dopamine(da if arm == "dopamine" else past[rng.integers(len(past))], eta)
        right.append(bool(good))
        c.run(gap - 160, (), True if arm == "stdp" else False)
    return right


def by_hand(c, els, groups, cross):
    for s in (0, 1):
        near = np.hypot(*(c.pos - c.el_pos[els[s]]).T) < 120
        for g in (0, 1):
            m = c.ee & near[c.pre] & np.isin(c.post, groups[g])
            c.w[m] = np.minimum(c.w[m] * 4, c.w_max) if g == s ^ cross else c.w[m] * .1


def one(a):
    seed, arms, eta, n, n_test = a
    t0, c = time.time(), grown(seed)
    c.run(1000, plastic=False)
    lay = setup(c, seed)
    test = lambda x: float(np.mean(trials(x, *lay, np.random.default_rng(50 + seed), n_test)))

    def glu_off(x):
        x = copy.deepcopy(x); x.block_glu = True
        return test(x)
    out = {"untrained": test(copy.deepcopy(c))}
    h = copy.deepcopy(c); by_hand(h, *lay); out["by_hand"] = test(h)
    curve = {}
    for arm in arms:
        d = copy.deepcopy(c)
        r = trials(d, *lay, np.random.default_rng(7 + seed), n, arm, eta)
        curve[arm] = [float(np.mean(x)) for x in np.array_split(r, 6)]
        curve[arm + "_moved"] = float(np.abs(d.w - c.w)[c.ee].mean() / c.w[c.ee].mean())
        if arm == "dopamine":
            out["trained_gluoff"] = glu_off(d)
        out[arm] = test(d)
    print(f"culture {seed}: {time.time() - t0:.0f} s", flush=True)
    return dict(seed=seed, eta=eta, crossed=bool(lay[2]), right=out, curve=curve)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(16)))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--eta", type=float, nargs="+", default=[.3])
    ap.add_argument("--trials", type=int, default=900)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--out")
    a = ap.parse_args()
    with Pool(4) as p:
        R = p.map(one, [(s, a.arms, e, a.trials, a.test) for e in a.eta for s in a.seeds], chunksize=1)
    for e in a.eta:
        rows = [r for r in R if r["eta"] == e]
        print("eta", e)
        for k in rows[0]["right"]:
            v = np.array([r["right"][k] for r in rows]); d = v - np.array([r["right"]["untrained"] for r in rows])
            cv = rows[0]["curve"].get(k)
            extra = "  training " + " ".join("%.2f" % x for x in np.mean([r["curve"][k] for r in rows], 0)) + \
                "  moved %.2f" % np.mean([r["curve"][k + "_moved"] for r in rows]) if cv else ""
            print(f"  {k:15s} {v.mean():.3f}  minus untrained {d.mean():+.3f} (se {d.std(ddof=1) / len(d) ** .5:.3f}){extra}")
    if a.out:
        json.dump(dict(args=vars(a), rows=R), open(a.out, "w"), indent=1)
