"""Stage 145: does a simulated culture learn Pong from surprise alone, as DishBrain did?

Copies Kagan et al. 2022 (Neuron 110:3952): eight input electrodes say where the ball is (place = height, 4-40 Hz =
how close), two sets of output electrodes move the paddle. There is no reward. What differs is only what follows a hit
or a miss:

  stimulus     hit: all inputs together, 100 Hz for 100 ms (predictable). miss: random pulses, 5 Hz for 4 s (not)
  silent       miss: 4 s of nothing
  no_feedback  miss: the ball just bounces on
  stimulus_noplast   as stimulus, STDP off
  rest         the culture is never told where the ball is
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth.organoid import grown

ARMS = ["stimulus", "silent", "no_feedback", "stimulus_noplast", "rest"]
STEP, PADDLE, GAIN = 50, 0.25, 0.04        # ms per update, paddle height (court = 1), paddle move per update at most


def layout(c, rng):
    """Inputs in a row across one half of the chip; outputs in the other, in alternating up/down bands (their Fig. 5)."""
    ok = np.array([len(h) >= 1 for h in c.heard])
    x, y = c.el_pos.T
    inp = []
    for h in np.linspace(-600, 600, 8):
        d = np.hypot(x + 350, y - h) + 1e6 * ~ok
        inp.append(int(np.argmin(d)))
    band = np.floor((y + 1000) / 500).astype(int)
    out = ok & (x > 200)
    cells = [np.unique(np.concatenate([c.heard[e] for e in np.flatnonzero(out & np.isin(band, b))])) for b in ((0, 2), (1, 3))]
    return inp, cells


def play(c, arm, rng, minutes=20):
    inp, (up, down) = layout(c, rng)
    plastic = arm != "stimulus_noplast"
    ball = lambda: [0.3, rng.random(), 0.02, rng.choice([-1, 1]) * rng.uniform(.008, .02)]
    b, paddle, rally, log, base = ball(), 0.5, 0, [], np.ones(2)
    phase, end = 0.0, c.t + minutes * 60000
    t0 = c.t
    while c.t < end:
        pulses = []
        if arm != "rest":
            per = 1000 / (4 + 36 * b[0])                                # nearer the paddle (x = 1) = faster
            e = inp[min(7, int(b[1] * 8))]
            t = (1 - phase) * per
            while t < STEP:
                pulses.append((int(t), e)); t += per
            phase = (phase + STEP / per) % 1
        _, i = c.run(STEP, pulses, plastic)
        n = np.bincount(i, minlength=c.n)
        n = np.array([n[up].mean(), n[down].mean()])
        base += 0.002 * (n * 100 - base)                                # each side scaled by its own recent average
        d = n * 100 / np.maximum(base, .1)
        paddle = float(np.clip(paddle + GAIN * np.clip(d[0] - d[1], -1, 1), PADDLE / 2, 1 - PADDLE / 2))
        b[0] += b[2]; b[1] += b[3]
        if not 0 < b[1] < 1:
            b[3] *= -1; b[1] = float(np.clip(b[1], 1e-6, 1 - 1e-6))
        if b[0] < 0:
            b[0], b[2] = 0.0, -b[2]
        if b[0] < 1:
            continue
        if abs(b[1] - paddle) <= PADDLE / 2:
            rally += 1; b[0], b[2] = 1.0, -b[2]
            if arm.startswith("stimulus"):
                c.run(100, [(t, e) for t in range(0, 100, 10) for e in inp], plastic)
            continue
        log.append(((c.t - t0) / 60000, rally)); rally = 0
        if arm == "no_feedback":
            b[0], b[2] = 1.0, -b[2]
            continue
        c.run(4000, [(int(t), e) for e in inp for t in np.flatnonzero(rng.random(4000) < .005)]
              if arm.startswith("stimulus") else (), plastic)
        b = ball()
    return log


def summary(log, lo, hi):
    r = np.array([k for t, k in log if lo <= t < hi])
    return dict(rally=float(r.mean()), aces=float((r == 0).mean()), long=float((r >= 3).mean()), n=len(r)) if len(r) else None


def one(a):
    seed, arm, minutes = a
    log = play(copy.deepcopy(grown(seed)), arm, np.random.default_rng(seed), minutes)
    return dict(seed=seed, arm=arm, early=summary(log, 0, 5), late=summary(log, 5, 1e9), log=log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(4)))
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--out", default="results/organoid/pong.json")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.jobs) as p:
        rows = p.map(one, [(s, m, a.minutes) for s in a.seeds for m in a.arms], chunksize=1)
    for m in a.arms:
        R = [r for r in rows if r["arm"] == m and r["early"] and r["late"]]
        e, l = (np.array([r[k]["rally"] for r in R]) for k in ("early", "late"))
        d = l - e
        print(f"{m:18s} n={len(R)} rally first 5 min {e.mean():.2f}, after {l.mean():.2f}, change {d.mean():+.2f} "
              f"(se {d.std(ddof=1) / np.sqrt(len(d)):.2f}); aces {np.mean([r['early']['aces'] for r in R]):.2f} -> "
              f"{np.mean([r['late']['aces'] for r in R]):.2f}", flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"))
