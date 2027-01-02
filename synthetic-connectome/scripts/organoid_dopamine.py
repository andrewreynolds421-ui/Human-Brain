"""Stage 146: does dopamine let the simulated culture learn the pole and Pong tasks that plain STDP could not?

Spike pairings only leave a fading tag on a synapse; dopamine makes tagged changes last (learning/rstdp.py's rule).
Every arm trains a copy of the SAME culture on the SAME electrodes, then is tested with its synapses fixed:

  untrained   no training
  dopamine    dopamine follows each moment: up when things just got better, down when they got worse
  shuffled    the same rule, but each dopamine value is drawn from that run's own past, so it says nothing about now
  outcome     dopamine only at the end of a try (pole: how long it lasted; Pong: hit or miss)
  trained_gluoff   the `dopamine` culture tested with glutamate blocked: is the skill in the synapses?

Scaffold, stated: the moment-to-moment reward is worked out from the game by code, not by a learned critic.
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import organoid_cartpole as pole
import organoid_pong as pong
from synth.organoid import grown

ARMS = ["dopamine", "shuffled", "outcome"]


class Critic:
    """Learns online how much reward the state alone predicts (the striosome critic's job), so that dopamine reports
    what the culture's own push added."""
    def __init__(self, n, rate=.05):
        self.v, self.rate = np.zeros(n), rate

    def surprise(self, x, r):
        d = r - self.v @ x
        self.v += self.rate * d * x / (1 + x @ x)
        return d


class Dopamine:
    """Reward minus its recent average, in units of its recent spread, clipped to +-1 (x2 would be rare anyway)."""
    def __init__(self, c, arm, eta, rng, rate=.02):
        self.c, self.arm, self.eta, self.rng, self.rate = c, arm, eta, rng, rate
        self.mean, self.var, self.past = 0.0, 1e-4, []

    def give(self, r):
        d = r - self.mean
        self.mean += self.rate * d
        self.var += self.rate * (d * d - self.var)
        da = float(np.clip(d / (2 * self.var ** .5 + 1e-9), -1, 1))
        self.past.append(da)
        if self.arm == "shuffled":
            da = self.past[self.rng.integers(len(self.past))]
        self.c.dopamine(da, self.eta)


def pole_run(c, lay, rng, sec, arm=None, eta=0.0):
    """Play the pole for `sec` s. arm=None: fixed synapses. Returns episode lengths in s."""
    mode = "dopamine" if arm else False
    c.tau_elig = 5000.0 if arm == "outcome" else 1000.0
    D = Dopamine(c, arm, eta, np.random.default_rng(5), .1 if arm == "outcome" else .02)
    env, eps, steps, phase, ema = pole.CartPole(rng), [], 0, rng.random(2), np.zeros(2)
    lean = lambda: abs(env.s[2] + 0.3 * env.s[3]) / pole.LIM        # where the pole is heading
    critic, leans, pushes = Critic(4), [], []
    t_end = c.t + sec * 1000
    while c.t < t_end:
        pulses = []
        for k, f in enumerate(pole.encode(env.s[2])):
            per = 1000 / f
            t = (1 - phase[k]) * per
            while t < pole.READ_MS:
                pulses.append((int(t), lay["enc"][k])); t += per
            phase[k] = (phase[k] + pole.READ_MS / per) % 1
        _, i = c.run(pole.READ_MS, pulses, mode)
        cnt = np.bincount(i, minlength=c.n)
        ema = .8 * ema + .2 * np.array([cnt[c.heard[e]].sum() for e in lay["dec"]])
        before = lean(); steps += 1
        push = np.clip(ema[1] - ema[0], -1, 1)
        side = np.sign(env.s[2] + 0.3 * env.s[3])
        state = np.array([1, before, side * env.s[2] / pole.LIM, side * env.s[3]])
        leans.append(side * before); pushes.append(push)
        fell = env.step(10 * push)
        if arm in ("dopamine", "shuffled"):
            D.give(critic.surprise(state, before - lean()))
        if fell:
            eps.append(steps * pole.READ_MS / 1000); steps = 0; env.reset()
            if arm == "outcome":
                D.give(eps[-1])
    # does the culture push the way the pole is leaning? 1 = always in step, 0 = no relation
    c.follow = float(np.corrcoef(leans, pushes)[0, 1]) if np.std(pushes) > 0 else 0.0
    return eps


def pong_run(c, rng, minutes, arm=None, eta=0.0):
    """Play Pong; a miss just restarts the ball. Returns rallies."""
    inp, (up, down) = pong.layout(c, rng)
    mode = "dopamine" if arm else False
    c.tau_elig = 2000.0 if arm == "outcome" else 300.0
    D = Dopamine(c, arm, eta, np.random.default_rng(5), .05 if arm == "outcome" else .005)
    ball = lambda: [0.3, rng.random(), 0.02, rng.choice([-1, 1]) * rng.uniform(.008, .02)]
    b, paddle, rally, log, base, phase = ball(), .5, 0, [], np.ones(2), 0.0
    end = c.t + minutes * 60000
    while c.t < end:
        per, e, pulses = 1000 / (4 + 36 * b[0]), inp[min(7, int(b[1] * 8))], []
        t = (1 - phase) * per
        while t < pong.STEP:
            pulses.append((int(t), e)); t += per
        phase = (phase + pong.STEP / per) % 1
        _, i = c.run(pong.STEP, pulses, mode)
        n = np.bincount(i, minlength=c.n)
        n = np.array([n[up].mean(), n[down].mean()])
        base += .002 * (n * 100 - base)
        d = n * 100 / np.maximum(base, .1)
        want = np.sign(b[1] - paddle)
        move = np.clip(d[0] - d[1], -1, 1)
        paddle = float(np.clip(paddle + pong.GAIN * move, pong.PADDLE / 2, 1 - pong.PADDLE / 2))
        if arm in ("dopamine", "shuffled"):
            D.give(float(move * want))
        b[0] += b[2]; b[1] += b[3]
        if not 0 < b[1] < 1:
            b[3] *= -1; b[1] = float(np.clip(b[1], 1e-6, 1 - 1e-6))
        if b[0] < 0:
            b[0], b[2] = 0.0, -b[2]
        if b[0] < 1:
            continue
        hit = abs(b[1] - paddle) <= pong.PADDLE / 2
        if arm == "outcome":
            D.give(float(hit))
        if hit:
            rally += 1; b[0], b[2] = 1.0, -b[2]
        else:
            log.append(rally); rally = 0; b = ball()
    return log


def one(a):
    task, seed, arms, eta, train, test = a
    t0, c = time.time(), grown(seed)
    c.run(1000, plastic=False)
    lay = pole.screened(c, np.random.default_rng(1000 * seed)) if task == "pole" else None

    def play(x, rng_seed, length, arm=None):
        r = np.random.default_rng(rng_seed)
        return pole_run(x, lay, r, length * 60, arm, eta) if task == "pole" else pong_run(x, r, length, arm, eta)

    def measure(x, glu=False):
        x = copy.deepcopy(x); x.block_glu = glu
        log = play(x, 50 + seed, test)
        if task == "pole":
            return dict(score=pole.score(log), follow=x.follow, mean=float(np.mean(log)), n=len(log))
        return dict(score=float(np.mean(log)), hit=float(np.sum(log) / (np.sum(log) + len(log))), n=len(log))

    out = {"untrained": measure(c)}
    for arm in arms:
        d = copy.deepcopy(c)
        log = play(d, 7 + seed, train, arm)
        q = max(1, len(log) // 4)
        out[arm] = dict(measure(d), during=[float(np.mean(log[k * q:(k + 1) * q])) for k in range(4)],
                        weight_change=float(np.abs(d.w - c.w)[c.ee].mean() / c.w[c.ee].mean()))
        if arm == "dopamine":
            out["trained_gluoff"] = measure(d, True)
    print(f"{task} culture {seed}: {time.time() - t0:.0f} s", flush=True)
    return dict(seed=seed, eta=eta, arms=out)


def report(rows):
    for arm in rows[0]["arms"]:
        v = np.array([r["arms"][arm]["score"] for r in rows])
        d = v - np.array([r["arms"]["untrained"]["score"] for r in rows])
        se = d.std(ddof=1) / len(d) ** .5 if len(d) > 1 else 0
        x = rows[0]["arms"][arm]
        fo = f"  follows lean {np.mean([r['arms'][arm]['follow'] for r in rows]):+.2f}" if "follow" in x else ""
        extra = ("  during " + " ".join("%.2f" % np.mean([r["arms"][arm]["during"][k] for r in rows]) for k in range(4)) +
                 "  moved %.2f" % np.mean([r["arms"][arm]["weight_change"] for r in rows])) if "during" in x else ""
        print(f"  {arm:15s} {v.mean():6.2f}  minus untrained {d.mean():+.2f} (se {se:.2f}){fo}{extra}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["pole", "pong"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(16)))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--eta", type=float, nargs="+", default=[.3])
    ap.add_argument("--train", type=float, default=15, help="minutes")
    ap.add_argument("--test", type=float, default=10, help="minutes")
    ap.add_argument("--out")
    a = ap.parse_args()
    with Pool(4) as p:
        res = p.map(one, [(a.task, s, a.arms, e, a.train, a.test) for e in a.eta for s in a.seeds], chunksize=1)
    for e in a.eta:
        print("eta", e); report([r for r in res if r["eta"] == e])
    if a.out:
        json.dump(dict(args=vars(a), rows=res), open(a.out, "w"), indent=1)
