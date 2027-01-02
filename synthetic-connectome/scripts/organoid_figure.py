"""Stage 145 figure: growth, one culture's spikes, and the three lab tasks (reads results/organoid/*.json)."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[1] / "results/organoid"
BLUE, GREY, INK, SOFT = "#257de0", "#b9b9b9", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
                     "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
def dots(a, groups, title, ylab, ref=None, label=""):
    for k, (name, v) in enumerate(groups):
        v = np.asarray(v, float)
        a.plot(k + np.linspace(-.18, .18, len(v)), np.sort(v), "o", ms=4, color=GREY, mec="white", mew=.4)
        a.plot([k - .28, k + .28], [v.mean()] * 2, color=BLUE, lw=2.5)
    a.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=7.5)
    a.set(title=title, ylabel=ylab)
    if ref is not None:
        a.axhline(ref, color=SOFT, lw=1, ls="--"); a.text(-.45, ref, label, ha="left", va="bottom", fontsize=8, color=SOFT)


if __name__ == "__main__":
    load = lambda f: json.load(open(D / f))
    G, C, P, L = load("growth.json"), load("cartpole.json"), load("pong.json"), load("letters.json")
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))

    def line(a, key, title, ylab):
        Y = np.array([[s[key] for s in r["growth"]] for r in G], float)
        a.plot(Y.T, color=GREY, lw=.6); a.plot(Y.mean(0), color=BLUE, lw=2)
        a.set(title=title, xlabel="growth step", ylabel=ylab)

    line(ax[0, 0], "synapses", "Cells wire themselves", "synapses per culture")
    line(ax[0, 1], "bursts_per_min", "Bursting appears once wired up", "network bursts per minute")
    t, i = G[0]["raster"]
    ax[0, 2].plot(np.array(t) / 1000, i, ",", color=INK, alpha=.6)
    ax[0, 2].set(title="One mature culture, left alone", xlabel="seconds", ylabel="cell")

    R = [r for c in C["cultures"] for r in c["rows"]]
    names = [("null", "no\ntraining"), ("random", "random\npulses"), ("adaptive", "chosen\npulses"), ("adaptive_noplast", "chosen, no\nplasticity"), ("adaptive_gluoff", "glutamate\noff")]
    dots(ax[1, 0], [(n, [r["score"] for r in R if r["arm"] == a]) for a, n in names], "Pole balancing", "90th-percentile balance (s)", C["threshold"][0], "counted as skilled")
    names = [("stimulus", "surprise\non a miss"), ("silent", "silence\non a miss"), ("no_feedback", "no\nfeedback"), ("stimulus_noplast", "surprise, no\nplasticity"), ("rest", "ball not\nshown")]
    dots(ax[1, 1], [(n, [r["late"]["rally"] - r["early"]["rally"] for r in P["rows"] if r["arm"] == a and r["early"] and r["late"]]) for a, n in names],
         "Pong: change after first 5 minutes", "hits per rally, later minus early", 0, "no change")
    names = [("pixels", "plain\npixels"), ("glu_off", "glutamate\noff"), ("culture", "culture"), ("practised", "practised\nletters"), ("scrambled", "practised\nscrambled"), ("idle", "left\nalone")]
    dots(ax[1, 2], [(n, [100 * r["acc"] for r in L["rows"] if r["arm"] == a]) for a, n in names], "Letters in unseen fonts", "% right", 100 / 26, "chance")
    ax[1, 2].set_ylim(0, 100)
    fig.text(.01, .005, "Each grey line or dot is one simulated culture; blue is the mean.", fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, .02, 1, 1), h_pad=2)
    fig.savefig(D / "stage145.png", dpi=170, facecolor="white")
