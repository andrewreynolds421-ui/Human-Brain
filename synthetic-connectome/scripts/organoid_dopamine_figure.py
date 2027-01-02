"""Stage 146 figure (reads results/organoid/choice.json, dopamine_pole.json, dopamine_pong.json)."""
import json
import matplotlib.pyplot as plt
import numpy as np
from organoid_figure import BLUE, D, GREY, INK, SOFT, dots

load = lambda f: json.load(open(D / f))["rows"]
C, P, G = load("choice.json"), load("dopamine_pole.json"), load("dopamine_pong.json")
fig, ax = plt.subplots(2, 2, figsize=(11, 7.4))
a = ax[0, 0]
x = (np.arange(6) + .5) * 2.5
for arm, col, name in (("dopamine", BLUE, "dopamine"), ("stdp", "#00b894", "every pairing counts"), ("shuffled", "#f47230", "fake dopamine")):
    a.plot(x, 100 * np.mean([r["curve"][arm] for r in C], 0), color=col, lw=2, marker="o", ms=5, label=name)
a.axhline(50, color=SOFT, lw=1, ls="--"); a.set_ylim(40, 80)
a.legend(frameon=False, loc="upper left"); a.set(title="Two-choice lesson: during training", xlabel="minutes", ylabel="% right")
n = [("untrained", "untrained"), ("shuffled", "fake\ndopamine"), ("stdp", "every pairing\ncounts"), ("dopamine", "dopamine"), ("trained_gluoff", "dopamine, then\nglutamate off"), ("by_hand", "wired\nby hand")]
dots(ax[0, 1], [(b, [100 * r["right"][k] for r in C]) for k, b in n], "Two-choice lesson: test afterwards", "% right", 50, "chance")
n = [("untrained", "untrained"), ("shuffled", "fake\ndopamine"), ("outcome", "dopamine at\nthe end only"), ("dopamine", "dopamine"), ("trained_gluoff", "dopamine, then\nglutamate off")]
dots(ax[1, 0], [(b, [r["arms"][k]["score"] for r in P]) for k, b in n], "Pole balancing: test afterwards", "90th-percentile balance (s)", 20.2, "counted as skilled")
dots(ax[1, 1], [(b, [r["arms"][k]["score"] for r in G]) for k, b in n], "Pong: test afterwards", "hits per rally")
fig.text(.01, .005, "Each grey dot is one of 16 simulated cultures; blue bars are means. Synapses were fixed during tests.", fontsize=8, color=SOFT)
fig.tight_layout(rect=(0, .02, 1, 1), h_pad=2)
fig.savefig(D / "stage146.png", dpi=170, facecolor="white")
