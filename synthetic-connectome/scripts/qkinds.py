"""Stage 120: more kinds of question about VEGA's life (env QKINDS=more, with LIFE=store; WORLD=big gives them the most to ask).

Asked like the practice conversations of scripts/dialog.py (Stage 118): short question sessions at the end of a random day
of a life (scripts/life.py), and fresh chats where the user first tells VEGA a few things. Every question is one
hippo_events item (the life so far + the session so far, the question, its answer, speech target `say`, supporting
sentences `supp`). The facts and the deciding sentences come from dialog.World's replay of the sentences themselves.

KINDS (task numbers 51-57, so they never collide with bAbI 1-22, life 1-5 / 31-35 or the conversation kinds 41-50):
  51 when      "when did emma go to the barn"      -> today / yesterday / three (days ago)   say: emma went to the barn three days ago
               (the newest time; the age of the recalled sentence reaches the answer through hippo_events' AGE_READ hook)
  52 did       "what did emma do last"             -> the verb (took, ate, ...)              say: the sentence itself
  53 toldyou   "what did i tell you about the cup" -> the told sentence's last word          say: you told me the cup is in the barn
  54 gave      "who gave the cup to emma"          -> the giver (any day of the life)        say: tom gave the cup to emma
  55 got       "where did emma get the cup"        -> where she was when she got it          say: emma got the cup in the kitchen
               (two steps: the getting, then where she was: took, was given, found, bought)
  56 property  "what colour is the cup" / "how big is the cup" / "is the cup broken"           (WORLD=big)
  57 kept      "where is the cup kept"                                                         (WORLD=big)
Answers that need several words are said by the speech network (`say`); the answer word is one entry of the one answer
list (two words for 21-29 days: "twenty three"). Not asked: "what is X for" (world knowledge, not something VEGA was told).
A kind with too few questions in this world (56, 57 without WORLD=big) is left out of the run, with a message.

    WORLD=big QKINDS=more python scripts/qkinds.py --stats
    WORLD=big QKINDS=more python scripts/qkinds.py --samples 15 --out /home/claude/world_samples.txt
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import life                                                                 # noqa: E402
import dialog as D                                                          # noqa: E402
import stage100 as S100                                                     # noqa: E402

KINDS = {51: "when", 52: "did", 53: "toldyou", 54: "gave", 55: "got", 56: "property", 57: "kept"}
QKINDS = os.environ.get("QKINDS", "")
N_SESS = int(os.environ.get("QK_SESSIONS", 6))             # question sessions about each life (at the end of a random day)
N_CHAT = int(os.environ.get("QK_CHATS", 2))                # fresh chats per life seed
P_UNKNOWN = 0.15                                           # share of questions about something never told ("i do not know")
UNKNOWN, IDK = life.UNKNOWN, D.IDK


def when_words(k):
    return ["today"] if k == 0 else ["yesterday"] if k == 1 else life.number(k) + ["days", "ago"]


def when_ans(k):
    return ("today",) if k == 0 else ("yesterday",) if k == 1 else tuple(life.number(k))


def NP(e):
    return ["the", e] if e in D.OBJECTS else [e]


class QConv(D.Conv):
    """a dialog.Conv whose turns may be kinds 51-57 (and answers of two words); it keeps what the user told"""

    def __init__(s, *a):
        super().__init__(*a); s.told = []; s.asked = set()

    def turn(s, kind, q, ans, supp, say, form, statement=False):
        if kind < 51: return D.Conv.turn(s, kind, q, ans, supp, say, form, statement)
        S = s.sents(); ans = tuple(ans) if isinstance(ans, tuple) else (ans,)
        it = dict(sents=S, q=list(q), ans=ans, supp=sorted(set(supp), key=supp.index) if supp else None, kind="q_" + KINDS[kind], task=kind,
                  form=form, delay=None, day=s.day, age=np.asarray(list(s.base_age) + [0] * (len(S) - len(s.base_age)), np.int8), say=list(say),
                  lref=s.lref, life=s.life, lsents=len(s.base))
        assert not it["supp"] or max(it["supp"]) < len(S), (it["supp"], len(S))
        s.items.append(it); s.conv.append(list(q)); s.conv.append(list(say))

    def tell(s, w):
        s.told.append((list(w), len(s.base) + len(s.conv))); super().tell(w)

    def age_of(s, i):
        return int(s.base_age[i]) if i < len(s.base_age) else 0

    def named(s):
        return {x for w in s.conv for x in w}

    def replied(s):
        """everyone VEGA's own replies in this session named (its replies are memories too: "emma went to the barn today")"""
        return {x for w in s.conv[1::2] for x in w if x in D.PEOPLE}


# -- one question of each kind: (q, ans, supp, say) or None ------------------------------------------------------------
def q_when(c):
    r, W = c.rng, c.W
    if not W.moves: return None
    if r.random() < P_UNKNOWN:                                              # somewhere she was never said to be
        p = str(r.choice(sorted(W.ploc))) if W.ploc else None
        if p is None: return None
        been = {x for (q_, x, _) in W.moves if q_ == p} | {x for w in c.sents() if len(w) == 5 and w[0] == p and w[1] == "was" for x in w[4:]}
        xs = [x for x in D.PLACES if x not in been]
        if not xs: return None
        x = str(r.choice(xs)); return ["when", "did", p, "go", "to", "the", x], UNKNOWN, None, IDK
    p, x, _ = W.moves[int(r.integers(len(W.moves)))]
    i = [j for (q_, y, j) in W.moves if q_ == p and y == x][-1]; k = c.age_of(i)   # the newest time
    return ["when", "did", p, "go", "to", "the", x], when_ans(k), [i], [p, "went", "to", "the", x] + when_words(k)


def q_did(c):
    r, W = c.rng, c.W; seen = c.replied()
    ps = sorted({p for (p, _, _) in W.acts if p not in seen})               # not someone VEGA's replies already named
    if not ps: return None
    p = str(r.choice(ps)); _, i, w = [x for x in W.acts if x[0] == p][-1]
    return ["what", "did", p, "do", "last"], w[1], [i], list(w)


def q_toldyou(c):
    r = c.rng
    if not c.told: return None
    ents = lambda w: [x for x in w if x in D.PEOPLE or x in D.OBJECTS]     # noqa: E731
    about = sorted({x for w, _ in c.told for x in ents(w)})
    if r.random() < P_UNKNOWN:                                              # never told anything about it
        pool = [x for x in list(getattr(c, "cast", [])) + list(getattr(c, "things", [])) + sorted(c.named() & (set(D.PEOPLE) | set(D.OBJECTS)))
                if x not in about]
        if pool:
            x = str(r.choice(pool)); return ["what", "did", "i", "tell", "you", "about"] + NP(x), UNKNOWN, None, IDK
    x = str(r.choice(about)); w, i = [t for t in c.told if x in t[0]][-1]
    w = w[1:] if w[0] in ("no", "actually") else w
    return ["what", "did", "i", "tell", "you", "about"] + NP(x), w[-1], [i], ["you", "told", "me"] + w


def q_gave(c):
    r, W = c.rng, c.W
    if not W.gives: return None
    _, o, q_, _ = W.gives[int(r.integers(len(W.gives)))]
    g, _, _, i = [x for x in W.gives if x[1] == o and x[2] == q_][-1]
    return ["who", "gave", "the", o, "to", q_], g, [i], [g, "gave", "the", o, "to", q_]


def q_got(c):
    r, W = c.rng, c.W
    if not W.gets: return None
    p, o, _, _, _ = W.gets[int(r.integers(len(W.gets)))]
    _, _, i, x, src = [g for g in W.gets if g[0] == p and g[1] == o][-1]
    return ["where", "did", p, "get", "the", o], x, [i] + src, [p, "got", "the", o, "in", "the", x]


def q_property(c):
    r, W = c.rng, c.W
    forms = [f for f, d in (("colour", W.colour), ("size", W.size), ("broken", W.broken)) if d]
    if not forms: return None
    f = str(r.choice(forms)); d = getattr(W, f)
    if f == "broken":
        o = str(r.choice(sorted(d))); b, sp = d[o]
        return ["is", "the", o, "broken"], ("yes" if b else "no"), sp, (["yes", "the", o, "is", "broken"] if b else ["no", "the", o, "is", "not", "broken"])
    q = (lambda o: ["what", "colour", "is", "the", o]) if f == "colour" else (lambda o: ["how", "big", "is", "the", o])
    if r.random() < P_UNKNOWN:
        pool = [o for o in D.OBJECTS if o not in d and life.KIND_OF.get(o) != "food"]
        if pool: return q(str(r.choice(pool))), UNKNOWN, None, IDK
    o = str(r.choice(sorted(d))); v, sp = d[o]
    return q(o), v, sp, ["the", o, "is", v]


def q_kept(c):
    r, W = c.rng, c.W
    if not W.kept: return None
    q = lambda o: ["where", "is", "the", o, "kept"]                         # noqa: E731
    if r.random() < P_UNKNOWN:
        pool = [o for o in D.OBJECTS if o not in W.kept]
        if pool: return q(str(r.choice(pool))), UNKNOWN, None, IDK
    o = str(r.choice(sorted(W.kept))); x, sp = W.kept[o]
    return q(o), x, sp, ["the", o, "is", "kept", "in", "the", x]


ASK = {51: q_when, 52: q_did, 53: q_toldyou, 54: q_gave, 55: q_got, 56: q_property, 57: q_kept}


def ask_one(c, kinds):
    """one question of a kind drawn evenly from those that have something to ask here"""
    order = [int(k) for k in c.rng.permutation(kinds)]
    for k in order:
        for _ in range(3):
            got = ASK[k](c)
            if got is None: break
            q, ans, supp, say = got
            if tuple(q) in c.asked: continue                                # never the same question twice in a session
            c.asked.add(tuple(q)); c.turn(k, q, ans, supp, say, KINDS[k]); return True
    return False


def told_in_session(c):
    """a correction in a session about a life, as dialog.py's (the place of a loose thing / who has a thing), or (WORLD=big) a colour"""
    r, W = c.rng, c.W; lead = str(r.choice(["no", "actually"]))
    u = r.random()
    if life.BIG and u < 0.3:
        o = str(r.choice([o for o in D.OBJECTS if life.KIND_OF[o] != "food"])); old = W.colour.get(o, (None,))[0]
        c.tell([lead, "the", o, "is", str(r.choice([x for x in life.COLOURS if x != old]))]); return
    loose = [o for o in D.OBJECTS if o in W.oloc and W.hold.get(o, (None,))[0] is None]
    if loose and u < 0.65:
        o = str(r.choice(loose)); old = W.oloc[o][0]; c.tell([lead, "the", o, "is", "in", "the", str(r.choice([x for x in D.PLACES if x != old]))]); return
    o = str(r.choice(sorted(W.hold))) if W.hold else None
    ps = [x for x in D.PEOPLE if x in W.ploc and x != W.hold.get(o, (None,))[0]]
    if o and ps: c.tell([lead, str(r.choice(ps)), "has", "the", o])


def sessions(seed, L=None, n_sess=None, n_chat=None):
    """All question sessions for one life seed: a list of sessions, each a list of items (kinds 51-57 only)."""
    L = L or life.live(seed); sents, sday, by_day = D.life_sentences(L)
    n_sess = N_SESS if n_sess is None else n_sess; n_chat = N_CHAT if n_chat is None else n_chat
    out = []
    for k in range(n_sess + n_chat):
        rng = np.random.default_rng([seed, 120, k]); chat = k >= n_sess
        if chat:                                                             # a fresh chat: told first, then asked (never "when": all today)
            W = D.World(); c = QConv([], [], W, rng, 0, "chat", [], True)
            c.cast = [str(x) for x in rng.choice(D.PEOPLE, int(rng.integers(2, 4)), replace=False)]
            c.things = [str(x) for x in rng.choice(D.OBJECTS, int(rng.integers(1, 3)), replace=False)]
            if rng.random() < 0.4: c.hello()
            for _ in range(int(rng.integers(2, 4))):
                for _ in range(int(rng.integers(1, 4))): c.tell(D.chat_fact(c))
                for _ in range(int(rng.integers(1, 3))): ask_one(c, [52, 53, 54, 55, 56, 57])
        else:
            d = int(rng.integers(0, L["days"])); upto = by_day[d]; W = D.World()
            for i, w in enumerate(sents[:upto]): W.hear(w, i)
            c = QConv(sents[:upto], [d - x for x in sday[:upto]], W, rng, d, L["seed"], sents, False)
            if rng.random() < 0.3: c.hello()
            for _ in range(int(rng.integers(3, 7))):
                if rng.random() < 0.3: told_in_session(c)
                ask_one(c, list(KINDS))
        if rng.random() < 0.3: c.thanks()
        out.append([it for it in c.items if it["task"] >= 51])
    return out


def items_of(seed):
    return [it for s in sessions(seed) for it in s]


def add(tasks, allc, mode):
    """hippo_events hook (QKINDS=more): kinds 51-57 for the same train / test life seeds as stage100; the one answer list grows"""
    if QKINDS != "more": raise ValueError(f"QKINDS must be more, not {QKINDS!r}")
    if mode != "store": raise ValueError("QKINDS needs LIFE=store (the questions are read on after the whole life)")
    new = {k: dict(name=f"qk{k}_{n}", train=[], test=[]) for k, n in KINDS.items()}
    for split, seeds in (("train", range(S100.N_TRAIN)), ("test", range(S100.TEST_BASE, S100.TEST_BASE + S100.N_TEST))):
        for seed in seeds:
            for it in items_of(seed): new[it["task"]][split].append(it)
    few = {k: (len(t["train"]), len(t["test"])) for k, t in new.items() if len(t["train"]) < 20 or len(t["test"]) < 8}
    if few: print("question kinds left out (too few questions in this world: train, test):", {new[k]["name"]: v for k, v in few.items()}, flush=True)
    new = {k: t for k, t in new.items() if k not in few}
    clash = set(new) & set(tasks)
    if clash: raise ValueError(f"question kinds {sorted(clash)} are already used")
    tasks.update(new)
    old = set(allc); allc = sorted(old | {it["ans"] for t in new.values() for it in t["train"] + t["test"]}); ix = {c: i for i, c in enumerate(allc)}
    for k, t in tasks.items():
        for it in t["train"] + t["test"]:
            seen = k in new or it["ans"] in old
            it["cands"] = allc; it["y"] = ix[it["ans"]] if seen and it.get("y", 0) >= 0 else -1
    n_tr = sum(len(t["train"]) for t in new.values())
    print(f"question kinds 51-57: {n_tr} training questions from {S100.N_TRAIN} lives ({n_tr / max(1, S100.N_TRAIN):.1f} per life), "
          f"{sum(len(t['test']) for t in new.values())} test questions; answer list {len(old)} -> {len(allc)}", flush=True)
    print("questions per kind (train/test):", {new[k]["name"]: (len(new[k]["train"]), len(new[k]["test"])) for k in new}, flush=True)
    return tasks, allc


# -- checks and samples ------------------------------------------------------------------------------------------------
def stats(seeds):
    from collections import Counter
    c, ans, sup = Counter(), Counter(), Counter()
    for seed in seeds:
        its = items_of(seed); c.update(it["task"] for it in its); ans.update((it["task"], " ".join(it["ans"])) for it in its)
        sup.update((it["task"], len(it["supp"] or [])) for it in its)
    n = len(seeds); tot = sum(c.values())
    print(f"{n} lives ({'WORLD=big' if life.BIG else 'the small world'}): {tot} questions of kinds 51-57 ({tot / n:.1f} per life)")
    for k in sorted(c):
        top = sorted(((v, a) for (t, a), v in ans.items() if t == k), reverse=True)[:6]
        print(f"  {k} {KINDS[k]:<9} {c[k] / n:5.1f} per life  supporting sentences {dict(sorted((s_, v) for (t, s_), v in sup.items() if t == k))}"
              f"  answers: " + ", ".join(f"{a} {v / c[k]:.0%}" for v, a in top))


def samples(n, out, vocab):
    """n samples: a stretch of a big life, life questions, conversations (dialog.py) and question sessions (this file)"""
    from collections import Counter
    lines = []; seed = S100.TEST_BASE
    L = life.live(seed); sents, sday, by_day = D.life_sentences(L)

    def show_items(title, its, base):
        lines.append("=" * 110); lines.append(title)
        if its and its[0]["lref"] != "chat":
            for j in range(max(0, base - 3), base): lines.append(f"    [{j}] (age {its[0]['age'][j]}) " + " ".join(its[0]["sents"][j]))
        last = base
        for t, it in enumerate(its):
            S = it["sents"]
            for j in range(max(last, it["lsents"]), len(S)):                    # what was said in between (told sentences, other turns)
                if S[j] != ["nothing"]: lines.append(f"      ...  [{j}] " + " ".join(S[j]))
            last = len(S) + 2
            sup = "; ".join(f"[{j}] {' '.join(S[j])} (age {it['age'][j]})" for j in it["supp"]) if it["supp"] else "-"
            name = KINDS.get(it["task"]) or D.KINDS.get(it["task"]) or it["kind"]
            lines.append(f"  q{t + 1}: kind {it.get('task', '-')} {name}" + (f" ({it['form']})" if it.get("form") else ""))
            lines.append(f"      user : {' '.join(it['q'])}")
            lines.append(f"      vega : {' '.join(it['say'])}      [answer: {' '.join(it['ans'])}; know: {0 if it['ans'] == (UNKNOWN,) else 1}]")
            lines.append(f"      supp : {sup}")

    lines.append("=" * 110)
    lines.append(f"SAMPLE 1. A BIG LIFE (test seed {seed}, WORLD={life.WORLD or 'small'}): {len(sents)} sentences over {L['days']} days. "
                 f"Day 0 opening ({len(L['episodes'][0]['sents'])} sentences), first 8:")
    for s_ in L["episodes"][0]["sents"][:8]: lines.append("    " + " ".join(s_))
    for e in [x for x in L["episodes"] if x["day"] == 12][:4]:
        lines.append(f"  day {e['day']} episode {e['episode']} ({e['place']}): " + " | ".join(" ".join(s_) for s_ in e["sents"]))
    its = S100.items_of(L, "store"); shown = 0
    show_items(f"SAMPLE 2. LIFE QUESTIONS (kinds 1-5, stage100.py) on day 20 of the same life", [dict(it, lsents=len(it["sents"]), task=S100.KINDS.index(it["kind"]) + 1, form=None)
               for it in [next(x for x in its if x["kind"] == k and x["day"] == 20) for k in S100.KINDS if any(x["kind"] == k and x["day"] == 20 for x in its)]], 0)
    k_s = 3
    convs = [cv for cv in D.conversations(seed) if cv]
    for cv in sorted(convs, key=lambda cv: -len({it["task"] for it in cv}))[:3]:
        show_items(f"SAMPLE {k_s}. CONVERSATION (dialog.py, kinds 41-50) " + ("in a fresh chat" if cv[0]["lref"] == "chat" else f"at the end of day {cv[0]['day']}"),
                   cv, cv[0]["lsents"]); k_s += 1
    pool = [(sd, s_) for sd in (seed, seed + 1, seed + 2) for s_ in sessions(sd) if s_]
    shown_k = Counter()
    while k_s <= n and pool:
        best = max(pool, key=lambda x: (sum(1 for it in x[1] if shown_k[it["task"]] == 0), -min(shown_k[it["task"]] for it in x[1]), len(x[1])))
        pool.remove(best); sd, s_ = best; shown_k.update(it["task"] for it in s_)
        show_items(f"SAMPLE {k_s}. QUESTION SESSION (qkinds.py, kinds 51-57) on test life {sd}, " + ("a fresh chat" if s_[0]["lref"] == "chat" else f"end of day {s_[0]['day']}"),
                   s_, s_[0]["lsents"]); k_s += 1
    lines.append("=" * 110)
    allw, lifew, qw = set(), set(), set()
    for sd in list(range(10)) + [S100.TEST_BASE + i for i in range(10)]:     # vocabulary check on 20 lives
        L_ = life.live(sd); lifew |= {w for e in L_["episodes"] for s_ in e["sents"] for w in s_}
        for it in S100.items_of(L_, "store"): allw |= set(it["q"]) | set(it["say"]) | set(it["ans"])
        for it in D.items_of(sd): allw |= {w for s_ in it["sents"][it["lsents"]:] for w in s_} | set(it["q"]) | set(it["say"]) | set(it["ans"])
        for it in items_of(sd): qw |= {w for s_ in it["sents"][it["lsents"]:] for w in s_} | set(it["q"]) | set(it["say"]) | set(it["ans"])
    unk = sorted(w for w in lifew | allw | qw if w not in vocab and w != UNKNOWN)
    lines.append(f"VOCABULARY CHECK (WORLD={life.WORLD or 'small'}, 20 lives: train seeds 0-9, test seeds {S100.TEST_BASE}-{S100.TEST_BASE + 9}): life sentences use "
                 f"{len(lifew)} words, life questions + conversations {len(allw)}, kinds 51-57 {len(qw)}; {len(lifew | allw | qw)} in all. "
                 f"Not in the reader's list ({len(vocab)} words): {unk or 'none'} (the answer word 'unknown' is said as 'i do not know').")
    open(out, "w").write("\n".join(lines) + "\n"); print("wrote", out, k_s - 1, "samples")
    return unk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lives", type=int, default=10)
    ap.add_argument("--stats", action="store_true"); ap.add_argument("--samples", type=int, default=0); ap.add_argument("--out", default="world_samples.txt")
    ap.add_argument("--vocab", default="/home/claude/warmind-backend/vega/memory.json")
    a = ap.parse_args()
    if a.stats: stats(list(range(a.seed, a.seed + a.lives)))
    if a.samples: print("not in vocabulary:", samples(a.samples, a.out, set(json.load(open(a.vocab))["itos"])))
