"""Stage 145: how the simulated cultures mature, and what blocking their synapses does (as labs check with drugs)."""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth.organoid import describe, grown


def one(seed):
    c, out = grown(seed), {}
    for name, g, a in (("control", 0, 0), ("glutamate_blocked", 1, 0), ("gaba_blocked", 0, 1), ("both_blocked", 1, 1)):
        c.block_glu, c.block_gaba = bool(g), bool(a)
        c.run(5000, plastic=False)
        t, i = c.run(60000, plastic=False)
        out[name] = describe(t, i, c.n, 60000)
        if name == "control":
            r = np.bincount(i, minlength=c.n) / 60
            l = np.log10(r[r > 0])
            out["log_rate_sd"] = float(l.std())
            if seed == 0:
                out["raster"] = [t[t < 30000].tolist(), i[t < 30000].tolist()]
    w = c.w[c.ee]
    return dict(seed=seed, growth=c.log, top10_weight_share=float(np.sort(w)[-len(w) // 10:].sum() / w.sum()), **out)


if __name__ == "__main__":
    with Pool(4) as p:
        R = p.map(one, range(16), chunksize=1)
    for k in ("control", "glutamate_blocked", "gaba_blocked", "both_blocked"):
        m = lambda f: np.mean([r[k][f] for r in R if r[k][f] is not None] or [np.nan])
        print(f"{k:18s} rate {m('rate'):.2f} Hz  bursts/min {m('bursts_per_min'):.1f}  burst {m('burst_ms'):.0f} ms  gap {m('ibi_s'):.1f} s")
    d = [1 - r["both_blocked"]["rate"] / r["control"]["rate"] for r in R]
    print(f"both blocked: spiking down {np.mean(d):.0%} (sd {np.std(d):.0%}); real organoids 72 % (sd 29 %)")
    print("top tenth of synapses hold", np.mean([r["top10_weight_share"] for r in R]).round(2), "of the weight")
    json.dump(R, open("results/organoid/growth.json", "w"))
