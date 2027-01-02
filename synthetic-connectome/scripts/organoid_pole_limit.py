"""Stage 146: could ANY wiring solve the pole task as set up? Make the right input->output links as strong as allowed
and cut the wrong ones, by hand, then play with synapses fixed. If this fails, a failed learner proves nothing."""
import copy, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import organoid_cartpole as pole
from organoid_dopamine import grown, pole_run


def one(seed):
    c0 = grown(seed); c0.run(1000, plastic=False)
    lay = pole.screened(c0, np.random.default_rng(1000 * seed))

    def near(e):
        k = slice(c0.el_ptr[e], c0.el_ptr[e + 1])
        return c0.el_cell[k][c0.el_p[k] > .2]
    out = dict(seed=seed)
    for name in ("as_grown", "by_hand", "by_hand_rest_weak"):
        c = copy.deepcopy(c0)
        for k in (0, 1):
            into = c.ee & np.isin(c.post, c.heard[lay["dec"][k]])
            right = into & np.isin(c.pre, near(lay["enc"][k]))
            wrong = into & np.isin(c.pre, near(lay["enc"][1 - k]))
            if name != "as_grown":
                c.w[right], c.w[wrong] = c.w_max, 0
            if name == "by_hand_rest_weak":
                c.w[into & ~right] *= .3
        eps = pole_run(c, lay, np.random.default_rng(50), 300)
        out[name] = dict(score=pole.score(eps), follow=c.follow)
    return out


if __name__ == "__main__":
    with Pool(4) as p:
        R = p.map(one, range(16), chunksize=1)
    for k in ("as_grown", "by_hand", "by_hand_rest_weak"):
        print(f"{k:18s} score {np.mean([r[k]['score'] for r in R]):.1f} s  follows lean {np.mean([r[k]['follow'] for r in R]):+.2f}")
    json.dump(R, open(Path(__file__).resolve().parents[1] / "results/organoid/pole_limit.json", "w"), indent=1)
