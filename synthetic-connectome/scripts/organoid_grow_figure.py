"""Stage 148 figure (reads results/organoid/grow_*.json and steps_*.json)."""
import json
import matplotlib.pyplot as plt
import numpy as np
from organoid_figure import D, SOFT, dots

load = lambda f: json.load(open(D / f"{f}.json"))["rows"]
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, (new, old, arm, title, ylab, ref) in zip(ax, (
        ("grow_lessons", "steps_lessons", "dopamine", "Two lessons at once", "% right", 50),
        ("grow_track", "steps_track", "dopamine", "Following a moving target", "% of time on target", 25),
        ("grow_pong", "steps_long", "long", "An hour of Pong", "% of balls hit", 21))):
    g = lambda R, k: [100 * r["arms"][k]["score"] for r in R]
    N, O = load(new), load(old)
    dots(a, [("untrained", g(N, "untrained")), ("fake dopamine\n+ new links", g(N, "shuffled+grow")), ("dopamine", g(O, arm)),
             ("dopamine\n+ new links", g(N, "dopamine+grow"))], title, ylab, ref, "chance")
fig.text(.01, .01, "Each grey dot is one of 16 simulated cultures; blue bars are means. Synapses were fixed during tests.", fontsize=8, color=SOFT)
fig.tight_layout(rect=(0, .05, 1, 1))
fig.savefig(D / "stage148.png", dpi=170, facecolor="white")
