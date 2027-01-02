"""Stage 147 figure (reads results/organoid/steps_*.json)."""
import json
import matplotlib.pyplot as plt
import numpy as np
from organoid_figure import BLUE, D, SOFT, dots

load = lambda f: json.load(open(D / f"steps_{f}.json"))["rows"]
L, T, P = load("lessons"), load("track"), load("pong")
fig, ax = plt.subplots(2, 2, figsize=(11, 7.4))
n = [("untrained", "untrained"), ("shuffled", "fake\ndopamine"), ("dopamine", "dopamine"), ("trained_gluoff", "dopamine, then\nglutamate off"), ("by_hand", "wired\nby hand")]
g = lambda R: [(b, [100 * r["arms"][k]["score"] for r in R]) for k, b in n]
dots(ax[0, 0], g(L), "Step 1: two lessons mixed together", "% right", 50, "chance")
v = lambda k, f: [100 * r["arms"][k][f] for r in L]
dots(ax[0, 1], [("lesson 1,\nafter lesson 1", v("in_turn_halfway", "lesson1")), ("lesson 1,\nafter lesson 2", v("in_turn", "lesson1")),
                ("lesson 2,\nafter lesson 2", v("in_turn", "lesson2"))], "Step 1: one lesson after the other", "% right", 50, "chance")
dots(ax[1, 0], g(T), "Step 2: following a moving target", "% of time on target", 25, "coin flips")
X, O = load("transfer"), load("long")
h = lambda R, k: [100 * r["arms"][k]["score"] for r in R]
dots(ax[1, 1], [("untrained", h(P, "untrained")), ("fake dopamine\n60 min", h(O, "long_fake")), ("Pong\n30 min", h(P, "dopamine")), ("Pong\n60 min", h(O, "long")),
                ("target, then\nPong, 60 min", h(X, "track_then_pong")), ("wired\nby hand", h(P, "by_hand"))],
     "Step 3: Pong, told where the ball is from the paddle", "% of balls hit", 21, "coin flips")
fig.text(.01, .005, "Each grey dot is one of 16 simulated cultures; blue bars are means. Synapses were fixed during tests.", fontsize=8, color=SOFT)
fig.tight_layout(rect=(0, .02, 1, 1), h_pad=2)
fig.savefig(D / "stage147.png", dpi=170, facecolor="white")
