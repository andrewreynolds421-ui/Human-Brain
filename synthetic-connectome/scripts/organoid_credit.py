"""Stage 149: where does the credit go? Plays the two-lesson task with the old rule and adds up the tags present each
time dopamine arrives, by what the link does:

  part      from cells at the spot just pulsed, into the group that answered (the links that made the answer)
  other     from any other cell into the group that answered
  loser     into the group that did not answer
  rest      everywhere else in the culture
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import organoid_steps as S


def one(a):
    seed, n = a
    c = S.grown(seed); c.run(1000, plastic=False)
    lay = S.setup(c, seed, "lessons"); els, G, cross = lay
    near = [np.hypot(*(c.pos - c.el_pos[e]).T) < 120 for e in els]
    into = [c.ee & np.isin(c.post, g) for g in G]
    from_ = [near[s][c.pre] for s in range(4)]
    w = S.Lessons(np.random.default_rng(7 + seed))
    tags, moved, w0 = np.zeros(4), np.zeros(4), c.w.copy()
    ask, answer, dop = w.ask, w.answer, c.dopamine
    now = {}

    def spy_ask():
        now["s"] = ask(); return now["s"]

    def spy_answer(side):
        now["a"] = side ^ cross[now["s"] // 2]; return answer(side)

    def spy_dop(da, eta):
        win, lose, f = into[now["a"]], into[1 - now["a"]], from_[now["s"]]
        before = c.w.copy(); dop(da, eta); d = np.abs(c.w - before)
        for k, m in enumerate((win & f, win & ~f, lose, c.ee & ~win & ~lose)):
            tags[k] += c.elig[m].sum(); moved[k] += d[m].sum()
    w.ask, w.answer, c.dopamine = spy_ask, spy_answer, spy_dop
    S.play(c, lay, w, np.random.default_rng(8 + seed), n, "dopamine")
    size = np.array([np.mean([(into[g] & from_[s]).sum() for g in (0, 1) for s in range(4)]), 0, np.mean([m.sum() for m in into]), 0])
    size[1], size[3] = size[2] - size[0], c.ee.sum() - 2 * size[2]
    return dict(seed=seed, tags=(tags / tags.sum()).tolist(), moved=(moved / moved.sum()).tolist(), links=(size / size.sum()).tolist())


if __name__ == "__main__":
    with Pool(4) as p:
        R = p.map(one, [(s, 600) for s in range(100, 108)], chunksize=1)
    print("share of            part  other  loser  rest")
    for k in ("links", "tags", "moved"):
        v = np.mean([r[k] for r in R], 0)
        print(f"{k:14s}", " ".join(f"{100 * x:6.2f}" for x in v), "  part, within the answering group: %.1f %%" % (100 * v[0] / (v[0] + v[1])))
    json.dump(R, open(Path(__file__).resolve().parents[1] / "results/organoid/credit.json", "w"), indent=1)
