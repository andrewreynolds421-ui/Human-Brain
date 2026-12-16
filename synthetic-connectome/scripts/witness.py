#!/usr/bin/env python3
"""Stage 120 (PERSPECTIVE=1 in hippo_events.py): who saw each sentence of a story.

People are tracked room by room through "X entered the R" / "X exited the R" (the ToMi verbs; bAbI never uses them,
so a bAbI story has no rooms and every sentence counts as seen). A sentence is seen by everyone in the room where it
happens: an entry or exit in its own room, a move in the mover's room, "the O is in the C" in the room where the O is
next moved (else the room last named). Walking into a room, one sees where things in it are now: the sentence that
last placed each thing there counts as seen. Sentences that happen nowhere (likes, hates) count as seen.

witness(sents, q) -> (kind, w1, w2): w1[j] = 1 if the first person the question names saw sentence j, w2[j] the same
for the second (= w1 if it names one). "Both saw it" (w1 * w2) is the second-order view: A can only know that B saw
what A saw B see. kind = how many people the question names (0, 1, 2) if it asks what someone thinks or where someone
will look, else 0: the label that teaches the network's own "is this about what someone saw?" head.

    python scripts/witness.py data/tomi_names      # agreement of the rule with ToMi's answers, by question type
"""
import os, sys

BELIEF = {"think", "thinks", "look", "looks", "search", "searches", "believe", "believes", "know", "knows"}


def _event(s):                                   # (kind, person, room or thing) of one sentence (a word list)
    if len(s) >= 4 and s[1] in ("entered", "exited") and s[2] == "the": return s[1], s[0], " ".join(s[3:])
    if len(s) >= 6 and s[1] == "moved" and s[2] == "the" and "to" in s[3:]: return "move", s[0], " ".join(s[3:s.index("to", 3)])
    if len(s) >= 6 and s[0] == "the" and "is" in s and s[s.index("is") + 1:s.index("is") + 2] == ["in"]: return "is_in", None, " ".join(s[1:s.index("is")])
    return None, None, None


def witness(sents, q):
    n = len(sents); ev = [_event(list(s)) for s in sents]; people = {p for _, p, _ in ev if p}
    named = [w for w in dict.fromkeys(q) if w in people][:2]
    if not named: return 0, [1.0] * n, [1.0] * n
    loc, room, last = [None] * n, {}, None
    for j, (k, p, x) in enumerate(ev):           # where each sentence happens
        if k in ("entered", "exited"): loc[j] = last = x
        elif k == "move": loc[j] = room.get(p) or last
        elif k == "is_in": loc[j] = last
        if k == "entered": room[p] = x
        elif k == "exited": room[p] = None
    nxt = {}
    for j in range(n - 1, -1, -1):               # "the O is in the C" happens where the O is next moved
        k, p, x = ev[j]
        if k == "move": nxt[x] = loc[j]
        elif k == "is_in" and nxt.get(x): loc[j] = nxt[x]
    seen = {m: [] for m in named}; room, now = {}, {}
    for j, (k, p, x) in enumerate(ev):
        if k == "entered": room[p] = x
        for m in named: seen[m].append(1.0 if loc[j] is None or p == m or room.get(m) == loc[j] else 0.0)
        if k in ("move", "is_in"): now[x] = j     # the sentence that last placed the O
        if k == "entered" and p in seen:          # walking in: where things in this room are now
            for i in now.values():
                if loc[i] == x: seen[p][i] = 1.0
        if k == "exited": room[p] = None
    return (len(named) if BELIEF & set(q) else 0), seen[named[0]], seen[named[-1]]


def belief(sents, q, w):
    """the container the O was last seen in, through the sentences marked seen (w): the rule's own answer"""
    ev = [_event(list(s)) for s in sents]; ans = obj = None
    for k, p, x in ev:
        if k in ("move", "is_in") and " " + x + " " in " " + " ".join(q) + " ": obj = x
    for j, (s, (k, p, x)) in enumerate(zip(sents, ev)):
        if k in ("move", "is_in") and x == obj and w[j]: s = list(s); ans = tuple(s[s.index("to", 3) + 2:] if k == "move" else s[s.index("in", 1) + 2:])
    return ans


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hippo_events as HE
    td = sys.argv[1] if len(sys.argv) > 1 else "data/tomi_names"
    for part, f in (("en-10k", "qa22_tomi_train"), ("en", "qa22_tomi_test")):
        its = HE.load_task(os.path.join(td, part, f + ".txt")); kinds = [l.strip().split(",")[-2:] for l in open(os.path.join(td, part, f + ".trace")) if l.strip()]
        res = {}
        for it, (qk, sk) in zip(its, kinds):
            kind, w1, w2 = witness(it["sents"], it["q"]); want = 1 if qk.startswith("first") else 2 if qk.startswith("second") else 0
            fb = qk.endswith("_tom") and not qk.endswith("no_tom")
            g = qk if qk in ("reality", "memory") else ("first order" if qk.startswith("first") else "second order") + (", false belief" if fb else ", true belief")
            r = res.setdefault(g, [0, 0, 0, 0]); r[0] += 1; r[1] += kind == want
            r[2] += belief(it["sents"], it["q"], [a * b for a, b in zip(w1, w2)]) == it["ans"]             # what the people asked about saw
            r[3] += belief(it["sents"], it["q"], [1.0] * len(it["sents"])) == it["ans"]                     # everything counted as seen
        print(part, {g: dict(n=r[0], kind_right=round(r[1] / r[0], 4), seen_answer=round(r[2] / r[0], 4), all_answer=round(r[3] / r[0], 4)) for g, r in sorted(res.items())})
