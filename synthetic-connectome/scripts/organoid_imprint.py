"""Stage 145: do the training pulses leave a mark? Pulse electrode A then B (5 ms apart, 3 pairs per burst) 54 times in
15 minutes, the dose the pole task gives, always on one pair; compare the A->B synapses with an untrained copy."""
import copy, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth.organoid import grown


def one(seed):
    c, rng = grown(seed), np.random.default_rng(seed)
    near = lambda e: [x for x in c.el_cell[c.el_ptr[e]:c.el_ptr[e + 1]]]
    best = 0
    for _ in range(1000):                                   # the best-joined of 1,000 pairs 150-300 um apart
        a_, b_ = rng.choice(len(c.heard), 2, replace=False)
        if not 150 < np.hypot(*(c.el_pos[a_] - c.el_pos[b_])) < 300:
            continue
        m_ = c.ee & np.isin(c.pre, near(a_)) & np.isin(c.post, near(b_))
        if m_.sum() > best:
            best, a, b, m = m_.sum(), a_, b_, m_
    out = dict(seed=seed, synapses=int(m.sum()))
    for name, on in (("untrained", False), ("trained", True)):
        d, track = copy.deepcopy(c), [1.0]
        for k in range(54):
            d.run(16667, [(100 * j + s, e) for j in range(3) for s, e in ((5, a), (10, b))] if on else ())
            track.append(float(d.w[m].sum() / c.w[m].sum()))
        for _ in range(5):
            d.run(60000)
        out[name] = dict(during=track, after5min=float(d.w[m].sum() / c.w[m].sum()),
                         all_change=float(np.abs(d.w - c.w)[c.ee].mean() / c.w[c.ee].mean()))
    return out


if __name__ == "__main__":
    with Pool(4) as p:
        R = p.map(one, range(8), chunksize=1)
    for n in ("untrained", "trained"):
        print(n, "A->B strength after 15 min x%.2f, 5 min later x%.2f; average synapse moved %.0f %%" % (
            np.mean([r[n]["during"][-1] for r in R]), np.mean([r[n]["after5min"] for r in R]), 100 * np.mean([r[n]["all_change"] for r in R])))
    d = np.array([r["trained"]["during"][-1] - r["untrained"]["during"][-1] for r in R])
    print("trained minus untrained %.3f (se %.3f)" % (d.mean(), d.std(ddof=1) / 8 ** .5))
    json.dump(R, open("results/organoid/imprint.json", "w"))
