"""Stage 145: can a culture tell letters apart? After Brainoware (Cai et al. 2023, Nature Electronics 6:1032).

A printed letter is turned into pulses on a 10 x 10 patch of electrodes (dark pixels fire, darker = sooner). The
culture does what it does. Only a simple linear read-out of the spikes is trained. Tested on fonts never shown.
Any score is worth something only against the same read-out on the plain pixels, so that is reported beside it.

  culture      the grown culture, STDP off
  practised    first shown letters, without labels, for 10 minutes with STDP on; then as culture
  scrambled    practised on letters whose pixels were shuffled afresh each time: same pulses, no shapes
  idle         left alone for the same 10 minutes with STDP on
  glu_off      glutamate blocked: cells hear the pulses but not each other
  pixels       no culture: the read-out sees the 10 x 10 picture
  pulses       no culture: the read-out sees the pulses (on/off and when)
"""
from __future__ import annotations

import argparse, copy, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synth.organoid import grown

CULTURE = ["culture", "practised", "scrambled", "idle", "glu_off"]


def letters(rng, n_train, n_test):
    z = np.load(ROOT / "data/letters.npz")
    out = []
    for part, n in (("train", n_train), ("test", n_test)):
        k = rng.permutation(len(z["y_" + part]))[:n]
        X = z["X_" + part][k].astype(float) / 255
        X = np.pad(X, ((0, 0), (1, 1), (1, 1))).reshape(n, 10, 3, 10, 3).mean((2, 4))
        out += [X.reshape(n, 100), z["y_" + part][k] % 26]
    return out


def pulses(x, els):
    on = np.flatnonzero(x > 0.25)
    return [(int(5 + 40 * (1 - x[p])), els[p]) for p in on]


def show(c, X, els, plastic):
    """Spikes at each electrode in three 50 ms windows after the letter; 350 ms between letters."""
    F = np.zeros((len(X), 3, c.n), np.float32)
    for k, x in enumerate(X):
        t, i = c.run(350, pulses(x, els), plastic)
        for b in range(3):
            F[k, b] = np.bincount(i[(t >= 5 + 50 * b) & (t < 55 + 50 * b)], minlength=c.n)
    H = np.zeros((c.n, len(c.heard)), np.float32)
    for e, h in enumerate(c.heard):
        H[h, e] = 1
    H = H[:, H.any(0)]
    return (F @ H).reshape(len(X), -1)


def readout(A, ya, B, yb):
    """Ridge regression to one-of-26; the penalty is picked on the last fifth of the training letters."""
    mu, sd = A.mean(0), A.std(0) + 0.1
    A, B = (A - mu) / sd, (B - mu) / sd
    Y, cut = np.eye(26)[ya], int(.8 * len(A))
    def fit(A, Y, lam, Q):
        K = A @ A.T
        return Q @ A.T @ np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Y - 1 / 26)
    lams = [.01, .03, .1, .3, 1, 3, 10]
    v = [(fit(A[:cut], Y[:cut], l, A[cut:]).argmax(1) == ya[cut:]).mean() for l in lams]
    return float((fit(A, Y, lams[int(np.argmax(v))], B).argmax(1) == yb).mean())


def one(a):
    seed, n_train, n_test, arm = a
    Xa, ya, Xb, yb = letters(np.random.default_rng(seed), n_train, n_test)
    if arm == "pixels":
        return dict(seed=seed, arm=arm, acc=readout(Xa, ya, Xb, yb))
    if arm == "pulses":
        f = lambda X: np.c_[X > .25, np.where(X > .25, X, 0)].astype(float)
        return dict(seed=seed, arm=arm, acc=readout(f(Xa), ya, f(Xb), yb))
    c = copy.deepcopy(grown(seed))
    g = np.linspace(-550, 550, 10)
    els = [int(np.argmin(np.hypot(c.el_pos[:, 0] - x, c.el_pos[:, 1] + y))) for y in g for x in g]
    if arm in ("practised", "scrambled", "idle"):
        P = letters(np.random.default_rng(900 + seed), 1700, 1)[0]
        if arm == "scrambled":
            P = np.random.default_rng(seed).permuted(P, axis=1)
        P = P * (arm != "idle")
        show(c, P, els, True)
    c.block_glu = arm == "glu_off"
    return dict(seed=seed, arm=arm, acc=readout(show(c, Xa, els, False), ya, show(c, Xb, els, False), yb))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--train", type=int, default=2600)
    ap.add_argument("--test", type=int, default=780)
    ap.add_argument("--out", default="results/organoid/letters.json")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--arms", nargs="+", default=CULTURE + ["pixels", "pulses"])
    a = ap.parse_args()
    arms = a.arms
    with Pool(a.jobs) as p:
        rows = p.map(one, [(s, a.train, a.test, m) for s in a.seeds for m in arms], chunksize=1)
    for m in arms:
        v = np.array([r["acc"] for r in rows if r["arm"] == m])
        print(f"{m:10s} {v.mean():.3f} (sd {v.std():.3f}, n={len(v)}; chance {1 / 26:.3f})")
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)
