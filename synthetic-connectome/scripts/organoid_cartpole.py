"""Stage 145: does a simulated organoid learn to balance a pole the way the real ones did?

Copies the closed loop of Robbins et al. (bioRxiv 2024.12.07.627350): pole angle -> pulse rate on two electrodes ->
spikes at two other electrodes -> push on the cart. Nothing tells the culture what the task is. When its last 5
episodes are worse than its last 20, it gets a short burst of training pulses. Arms, all from copies of the SAME culture:

  null      never any training pulses
  random    a random pair of training electrodes each time
  adaptive  pairs that were followed by longer balancing are picked more often (value learning outside the culture)
  adaptive_noplast   adaptive, with the culture's STDP switched off
  adaptive_gluoff    adaptive, with glutamate synapses blocked (NBQX + APV in the lab)
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth.organoid import describe, grown

LIM = np.deg2rad(16)
READ_MS = 200
ARMS = ["null", "random", "adaptive", "adaptive_noplast", "adaptive_gluoff"]


class CartPole:
    """Barto, Sutton & Anderson 1983 pole; one 0.02 s physics step per 200 ms of culture time.

    The paper does not print its pole length. Half-length 1.5 m is the value at which random pushing gives about the
    paper's own 20.5 s "proficient" threshold, so it was set from that and not from how any culture did.
    """
    HALF, MP, TAU = 1.5, 0.1, 0.02

    def __init__(self, rng):
        self.rng = rng; self.reset()

    def reset(self):
        self.s = self.rng.uniform(-0.05, 0.05, 4)

    def step(self, force):
        x, xd, th, thd = self.s
        c, s, L, m, dt = np.cos(th), np.sin(th), self.HALF, self.MP, self.TAU
        tmp = (force + m * L * thd ** 2 * s) / (1 + m)
        tha = (9.8 * s - c * tmp) / (L * (4 / 3 - m * c ** 2 / (1 + m)))
        xa = tmp - m * L * tha * c / (1 + m)
        self.s = np.array([x + dt * xd, xd + dt * xa, th + dt * thd, thd + dt * tha])
        return abs(self.s[2]) > LIM


def encode(th):
    """Pulse rates (Hz) for the two angle electrodes: 1.1 upright; 8.9 / 0.8 at the limits (shape is our fit)."""
    z = np.sin(np.pi / 2 * np.clip(th / LIM, -1, 1))
    return 0.8 + 8.1 * ((1 + np.array([-z, z])) / 2) ** 4.75


def probe(c, els, reps=25):
    """Pulse each electrode; spikes per pulse (above chance) at every electrode 3-18 ms later."""
    out = np.zeros((len(els), len(els)))
    order = np.repeat(np.arange(len(els)), reps); c.rng.shuffle(order)
    for k in order:
        t, i = c.run(150, [(50, els[k])], plastic=False)
        ev = np.bincount(i[(t > 52) & (t <= 68)], minlength=c.n) - np.bincount(i[(t > 20) & (t <= 36)], minlength=c.n)
        out[k] += [ev[c.heard[e]].sum() for e in els]
    return out / reps


def screened(c, rng, tries=12, sec=300):
    """The lab's rule: a layout that never balances 10 s before training is dropped and another is picked."""
    for k in range(tries):
        lay = choose(c, rng, reps=15)
        eps, _ = cycle(copy.deepcopy(c), lay, "null", np.random.default_rng(99), sec)
        if max(eps) > 10:
            return lay | dict(tries=k + 1)
    return lay | dict(tries=None)


def choose(c, rng, n_cand=40, n_train=10, pick=20, reps=25):
    """Pick electrodes from the probe: two inputs, two outputs, and a pool for training pulses.

    A layout is drawn from the `pick` best of 20,000
    random ones, ranked by how much more each input drives the output that pushes the helpful way.
    """
    busy = [e for e in range(len(c.heard)) if len(c.heard[e]) >= 2 and c.is_e[c.heard[e]].mean() >= .5]
    els = rng.choice(busy, n_cand, replace=False)
    M = probe(c, els, reps)
    np.fill_diagonal(M, 0)
    q = np.array([rng.choice(n_cand, 4, replace=False) for _ in range(20000)])
    a, b, x, y = q.T
    good = np.minimum(M[a, x] - M[a, y], M[b, y] - M[b, x])
    a, b, x, y = q[np.argsort(-good)[rng.integers(pick)]]
    rest = [k for k in range(n_cand) if k not in (a, b, x, y)]
    tr = rng.choice(rest, n_train, replace=False)
    return dict(enc=els[[a, b]].tolist(), dec=els[[x, y]].tolist(), train=els[tr].tolist(),
                evoked=M[np.ix_([a, b], [x, y])].round(3).tolist())


def cycle(c, lay, arm, rng, sec=900):
    """One 15-minute training cycle. Returns the episode lengths in seconds of culture time."""
    c.block_glu = arm == "adaptive_gluoff"
    plastic = arm != "adaptive_noplast"
    train = lay["train"]
    value, trace = np.full(len(train), 10.0), np.zeros(len(train))
    env, eps, steps, phase, ema, used = CartPole(rng), [], 0, rng.random(2), np.zeros(2), 0
    t_end = c.t + sec * 1000
    while c.t < t_end:
        pulses = []
        for k, f in enumerate(encode(env.s[2])):
            per = 1000 / f
            t = (1 - phase[k]) * per
            while t < READ_MS:
                pulses.append((int(t), lay["enc"][k])); t += per
            phase[k] = (phase[k] + READ_MS / per) % 1
        t, i = c.run(READ_MS, pulses, plastic)
        cnt = np.bincount(i, minlength=c.n)
        ema = 0.8 * ema + 0.2 * np.array([cnt[c.heard[e]].sum() for e in lay["dec"]])
        steps += 1
        if not env.step(10 * np.clip(ema[1] - ema[0], -1, 1)):
            continue
        eps.append(steps * READ_MS / 1000); steps = 0; env.reset()
        value += 0.3 * trace * (eps[-1] - value); value = np.maximum(value, 10.0); trace *= 0.3
        if arm != "null" and len(eps) >= 5 and np.mean(eps[-5:]) < np.mean(eps[-20:]):
            pr = np.ones(len(train)) / len(train)
            if arm.startswith("adaptive"):
                pr = value ** 2 / (value ** 2).sum()
            a, b = rng.choice(len(train), 2, replace=False, p=pr)
            trace[[a, b]] = 1
            c.run(300, [(100 * k + d, train[e]) for k in range(3) for d, e in ((5, a), (10, b))], plastic)
            used += 1
    c.block_glu = False
    return eps, used


def score(eps):
    """A cycle's performance: its 90th-percentile episode."""
    return float(np.percentile(eps, 90)) if eps else float("nan")


def random_floor(n=300, seed=0):
    """Threshold for 'proficient': 99th percentile of the same score for random pushing (the paper's definition)."""
    rng = np.random.default_rng(seed); s, mean = [], []
    for _ in range(n):
        env, eps, k, ema = CartPole(rng), [], 0, np.zeros(2)
        lam = rng.uniform(0.05, 2)
        for _ in range(4500):
            ema = .8 * ema + .2 * rng.poisson(lam, 2); k += 1
            if env.step(10 * np.clip(ema[1] - ema[0], -1, 1)):
                eps.append(k * .2); k = 0; env.reset()
        s.append(score(eps)); mean.append(np.mean(eps))
    return float(np.percentile(s, 99)), float(np.median(s)), float(np.mean(mean))


def one(args):
    seed, layouts, sec, arms, screen = args
    t0, rows = time.time(), []
    c = grown(seed)
    base = describe(*c.run(60000), c.n, 60000)
    for l in range(layouts):
        rng = np.random.default_rng(1000 * seed + l)
        lay = screened(c, rng) if screen else choose(c, rng)
        for arm in arms:
            d = copy.deepcopy(c)
            eps, used = cycle(d, lay, arm, np.random.default_rng(7 + 1000 * seed + l), sec)
            dw = float(np.abs(d.w - c.w)[c.ee].mean() / c.w[c.ee].mean())
            rows.append(dict(seed=seed, layout=l, arm=arm, score=score(eps), mean=float(np.mean(eps)),
                             first=float(np.mean(eps[:20])), last=float(np.mean(eps[-20:])), best=max(eps),
                             episodes=len(eps), trained=used, weight_change=dw, evoked=lay["evoked"], tries=lay.get("tries"), eps=eps))
    print(f"culture {seed}: {time.time() - t0:.0f} s", flush=True)
    return dict(seed=seed, culture=base, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(4)))
    ap.add_argument("--layouts", type=int, default=2)
    ap.add_argument("--sec", type=int, default=900)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--out", default="results/organoid/cartpole.json")
    ap.add_argument("--no-screen", action="store_true", help="round 1: keep every layout")
    a = ap.parse_args()
    th = random_floor()
    print("random pushing: threshold %.1f s, median score %.1f s, mean episode %.1f s" % th, flush=True)
    with Pool(4) as p:
        res = p.map(one, [(s, a.layouts, a.sec, a.arms, not a.no_screen) for s in a.seeds], chunksize=1)
    rows = [r for x in res for r in x["rows"]]
    for arm in a.arms:
        R = [r for r in rows if r["arm"] == arm]
        print(f"{arm:18s} n={len(R)} proficient {np.mean([r['score'] > th[0] for r in R]):.2f}  score "
              f"{np.mean([r['score'] for r in R]):.1f}  mean {np.mean([r['mean'] for r in R]):.1f}  first "
              f"{np.mean([r['first'] for r in R]):.1f} last {np.mean([r['last'] for r in R]):.1f}  best "
              f"{max(r['best'] for r in R):.0f}  bursts {np.mean([r['trained'] for r in R]):.0f}  dw {np.mean([r['weight_change'] for r in R]):.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(threshold=th, args=vars(a), cultures=res), open(a.out, "w"))
