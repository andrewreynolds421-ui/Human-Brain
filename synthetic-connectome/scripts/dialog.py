"""Stage 118: practice conversations - VEGA learns to talk about its life (env DIALOG=1, with LIFE=store).

Up to Stage 117 every life question stood alone: VEGA read its life and answered one question. Here the questions
come in CONVERSATIONS held at the end of a day of a life (scripts/life.py). Everything said in the conversation is
kept like any other event: the user's questions and statements AND VEGA's own replies, with today's day stamp. Every
user turn is one hippo_events item: `sents` = the life so far + the conversation so far, `q` = the turn, with its
candidates, answer word, speech target (`say`) and know target (answer "unknown" = "i do not know", as Stage 105).

A quarter of the conversations are fresh chats with nothing before them, as in RASPUTIN's memory chat: the user tells
VEGA a few things, then asks (memory that is still empty reads as one sentence "nothing", as the live chat does).

SKILLS (task kinds 41-50, so they never collide with bAbI 1-22 or life 1-5 / 31-35):
  41 pronoun     a follow-up with it / she / he / her / his: "where is it now", "who has it now", "what does she have"
  42 correction  "no the cup is in the barn", "actually emma has the cup"; a later question about it must follow
  43 yesno       "is the cup in the barn" / "does emma have the cup" / "is her dog called rex" -> yes / no / unknown
  44 who         "who has the cup now", "who gave the cup to emma", "who is in the kitchen", "who lives in the barn"
  45 what        "what does emma have", "what is in the barn", "what did tom give to emma" (asked only with one answer)
  46 howmany     "how many things does emma have", "how many things are in the barn" -> none, one, two ...
  47 askback     a pronoun with nothing to refer to, or two that fit -> "which" ("which one do you mean")
  48 smalltalk   hello -> hello, thank you -> you are welcome, bye -> goodbye
  49 where       plain "where is the cup now" / "where is emma now" inside a conversation (the set-up turns)
  50 told        a statement (a correction, or a fact told in a fresh chat) -> "i will remember that"
Kinds 49 and 50 exist because every turn is an item: they are the turns that set up the skills above.

THE PRONOUN RULE (one rule, the same for the life and the conversation, as in the live chat where everything stored
was typed): it / she / he refers to the newest sentence that names any thing / woman / man. If that sentence names
two that fit ("mary gave the cup to emma" -> she?) or no sentence names one, the right answer is "which".
A turn's kind is, in this order: 47 if its pronoun does not resolve, 41 if it does, 42 if a correction decides it,
else its form. The facts are replayed from the sentences themselves (World), so a correction changes what is true
for every later question, and supporting sentences (`supp`, for --sup) are known for every answer.

    python scripts/dialog.py --seed 0 --stats            # how many items per life, per kind
    python scripts/dialog.py --samples 12 --out FILE     # sample conversations + vocabulary check
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import life                                                                 # noqa: E402
import stage100 as S100                                                     # noqa: E402

KINDS = {41: "pronoun", 42: "correction", 43: "yesno", 44: "who", 45: "what", 46: "howmany", 47: "askback",
         48: "smalltalk", 49: "where", 50: "told"}
N_CONV = int(os.environ.get("DIALOG_CONVS", 6))            # conversations about each life (at the end of a random day)
N_CHAT = int(os.environ.get("DIALOG_CHATS", 2))            # fresh chats per life seed (nothing before them)
PEOPLE, OBJECTS, PLACES, PETS, PET_NAMES = life.PEOPLE, life.OBJECTS, life.PLACES, life.PETS, life.PET_NAMES
FEMALE = {"mary", "anna", "emma", "jane", "sarah", "alice"}
if life.BIG: FEMALE = set(life.FEMALE_BIG)                                 # Stage 120 (WORLD=big): the bigger cast
MALE = set(PEOPLE) - FEMALE
MOVES, TAKES, DROPS = [m.split() for m in life.W.MOVE], [m.split() for m in life.W.TAKE], [m.split() for m in life.W.DROP]
COUNT = ["none", "one", "two", "three", "four", "five"]
UNKNOWN = life.UNKNOWN
IDK = ["i", "do", "not", "know"]
WHICH = ["which", "one", "do", "you", "mean"]
NOTED = ["i", "will", "remember", "that"]
PRON = {"she": FEMALE, "he": MALE, "it": set(OBJECTS)}
NOT_READ = {"max", "rex"}                                  # life.py pet names the reader never learned (read as <unk>): no turn says them
POSS = {"she": "her", "he": "his"}
BIG_VERBS = {"ate", "cooked", "washed", "bought", "read", "broke", "fixed", "lost", "found"}   # Stage 120: "emma ate the apple" (+ "played with the")


class World:
    """What VEGA has been told, replayed sentence by sentence; every fact keeps the sentences that decide it."""

    def __init__(s):
        s.ploc, s.oloc, s.hold, s.home, s.pets, s.gives, s.corr = {}, {}, {}, {}, {}, [], set()
        s.colour, s.size, s.kept, s.broken, s.acts, s.moves, s.gets = {}, {}, {}, {}, [], [], []   # Stage 120 (scripts/qkinds.py): read only there

    def hear(s, w, i):
        w = list(w)
        if w[0] in ("no", "actually"): s.corr.add(i); w = w[1:]                       # a correction: from now on this is true
        p, n = w[0], len(w)
        if n == 5 and p in PEOPLE and w[1] in ("was", "is") and w[2:4] == ["in", "the"] and w[4] in PLACES: s.move(p, w[4], i)
        elif n == 6 and p == "the" and w[1] in OBJECTS and w[2] in ("was", "is") and w[3:5] == ["in", "the"] and w[5] in PLACES:
            s.oloc[w[1]] = (w[5], [i]); s.hold[w[1]] = (None, [i])
        elif p in PEOPLE and w[-1] in PLACES and w[1:-1] in MOVES:
            s.acts.append((p, i, w)); s.moves.append((p, w[-1], i)); s.move(p, w[-1], i)
        elif p in PEOPLE and w[-1] in OBJECTS and w[1:-1] in TAKES:
            s.acts.append((p, i, w)); s.got(p, w[-1], i)
            s.hold[w[-1]] = (p, [i])
            if p in s.ploc: s.oloc[w[-1]] = (s.ploc[p][0], [i])
        elif p in PEOPLE and w[-1] in OBJECTS and w[1:-1] in DROPS:
            s.acts.append((p, i, w))
            s.hold[w[-1]] = (None, [i])
            if p in s.ploc: s.oloc[w[-1]] = (s.ploc[p][0], [i])
        elif n == 6 and w[1:3] == ["gave", "the"] and w[4] == "to":
            s.acts.append((p, i, w)); s.got(w[5], w[3], i)
            s.hold[w[3]] = (w[5], [i]); s.gives.append((p, w[3], w[5], i))
            if w[3] in s.oloc: s.oloc[w[3]] = (s.oloc[w[3]][0], [i])
        elif n == 6 and w[1:3] == ["has", "a"] and w[4] == "called": s.pets.setdefault(p, {})[w[3]] = (w[5], [i])
        elif w[-4:-1] == ["lives", "in", "the"] and w[-1] in PLACES: s.home[p] = (w[-1], [i])
        elif n == 4 and p in PEOPLE and w[1:3] == ["has", "the"] and w[3] in OBJECTS:   # "actually emma has the cup"
            s.hold[w[3]] = (p, [i])
            if p in s.ploc: s.oloc[w[3]] = (s.ploc[p][0], [i] + s.ploc[p][1])          # where it is: where she is (two steps)
            else: s.oloc.pop(w[3], None)
        elif s.hear_big(w, i): pass                                                   # Stage 120 (WORLD=big): the bigger world's sentences
        else: raise ValueError("not a statement VEGA's world knows: " + " ".join(w))

    def got(s, p, o, i):
        """Stage 120: p came to have o (took, was given, found, bought) at sentence i, where p was then (if known)"""
        if p in s.ploc: s.gets.append((p, o, i, s.ploc[p][0], list(s.ploc[p][1])))

    def hear_big(s, w, i):
        """Stage 120: the sentences only WORLD=big says (colours, sizes, where things are kept, the new actions)"""
        p, n = w[0], len(w)
        if n == 4 and p == "the" and w[1] in OBJECTS and w[2] == "is" and w[3] in life.COLOURS: s.colour[w[1]] = (w[3], [i])
        elif n == 4 and p == "the" and w[1] in OBJECTS and w[2] == "is" and w[3] in life.SIZES: s.size[w[1]] = (w[3], [i])
        elif n == 7 and p == "the" and w[1] in OBJECTS and w[2:6] == ["is", "kept", "in", "the"] and w[6] in PLACES: s.kept[w[1]] = (w[6], [i])
        elif n == 5 and p in PEOPLE and w[1:4] == ["played", "with", "the"] and w[4] in OBJECTS: s.acts.append((p, i, w))
        elif n == 4 and p in PEOPLE and w[1] in BIG_VERBS and w[2] == "the" and w[3] in OBJECTS:
            o = w[3]; s.acts.append((p, i, w))
            if w[1] == "broke": s.broken[o] = (True, [i])
            elif w[1] == "fixed": s.broken[o] = (False, [i])
            elif w[1] in ("ate", "lost"): s.hold.pop(o, None); s.oloc.pop(o, None)         # nowhere anyone knows
            elif w[1] in ("found", "bought"):                                          # p has it, where p is
                s.got(p, o, i); s.hold[o] = (p, [i])
                if p in s.ploc: s.oloc[o] = (s.ploc[p][0], [i])
                else: s.oloc.pop(o, None)
        else: return False
        return True

    def move(s, p, x, i):
        s.ploc[p] = (x, [i])
        for o, (h, _) in s.hold.items():
            if h == p: s.oloc[o] = (x, [i])                                        # carried along (life.py: decided by the move)

    def has(s, p):
        return sorted((o for o, (h, _) in s.hold.items() if h == p), key=lambda o: s.hold[o][1][-1])

    def objects_in(s, x):
        return sorted((o for o, (pl, _) in s.oloc.items() if pl == x), key=lambda o: s.oloc[o][1][-1])

    def people_in(s, x):
        return [p for p, (pl, _) in s.ploc.items() if pl == x]


def mentions(w, kind):
    out = []
    for x in w:
        if x in PRON[kind] and x not in out: out.append(x)
    return out


class Conv:
    """One conversation: the turns as hippo_events items."""

    def __init__(s, base, base_age, world, rng, day, lref, life_sents, chat):
        s.base, s.base_age, s.W, s.rng, s.day, s.lref, s.life, s.chat = base, base_age, world, rng, day, lref, life_sents, chat
        s.conv, s.items = [], []

    def sents(s):
        return (s.base + s.conv) or [["nothing"]]                                     # empty memory reads as "nothing" (live chat)

    def turn(s, kind, q, ans, supp, say, form, statement=False):
        S = s.sents(); off = len(s.base)
        it = dict(sents=S, q=list(q), ans=(ans,), supp=sorted(set(supp), key=supp.index) if supp else None, kind="d_" + KINDS[kind], task=kind,
                  form=form, delay=None, day=s.day, age=np.asarray(list(s.base_age) + [0] * (len(S) - len(s.base_age)), np.int8), say=list(say),
                  lref=s.lref, life=s.life, lsents=len(s.base))
        assert not it["supp"] or max(it["supp"]) < len(S), (it["supp"], len(S))
        s.items.append(it)
        if statement: s.W.hear(q, off + len(s.conv))
        s.conv.append(list(q)); s.conv.append(list(say))

    # -- the pronoun rule ------------------------------------------------------------------------------
    def resolve(s, pron):
        kind = "it" if pron == "it" else ("she" if pron in ("she", "her") else "he")
        S = s.sents()
        for j in range(len(S) - 1, -1, -1):
            m = mentions(S[j], kind)
            if m: return (m[0], j) if len(m) == 1 else (None, j)
        return None, None

    # -- asking ----------------------------------------------------------------------------------------
    def ask(s, form, ent, pron=None, extra=None):
        """form on entity ent (a person, thing or place); pron = the pronoun used for it (then ent is ignored and
        resolved). Returns False if the question has no single answer here (then it is not asked)."""
        lead = []
        if pron:
            ref, j = s.resolve(pron)
            if ref is None:                                                        # nothing to refer to, or two that fit
                q = s.words(form, None, pron, extra)
                if q is None or s.repeat(q): return False
                s.turn(47, q, "which", [j] if j is not None else None, WHICH, form); return True
            ent, lead = ref, [j]
        r = s.answer(form, ent, pron, extra)
        if r is None or s.repeat(r[0]): return False
        q, ans, supp, say = r
        supp = lead + (supp or [])
        if pron: kind = 41
        elif any(x in s.W.corr for x in supp): kind = 42
        else: kind = {"yn": 43, "who": 44, "what": 45, "howmany": 46, "where": 49}[form.split("_")[0]]
        s.turn(kind, q, ans, supp, say, form); return True

    def repeat(s, q):
        return len(s.conv) >= 2 and s.conv[-2] == list(q)                           # the user's last turn, asked again

    def words(s, form, ent, pron, extra):
        """just the question's words (for a pronoun that does not resolve)"""
        r = s.answer(form, ent, pron, extra, words_only=True)
        return r[0] if r else None

    def answer(s, form, e, pron, extra, words_only=False):
        W = s.W
        NP = [pron] if pron else (["the", e] if e in OBJECTS else [e])                # the cup / it / emma / she
        PS = [POSS.get(pron, pron)] if pron else [e, "s"]                             # her / emma s
        idk = lambda q: (q, UNKNOWN, None, IDK)                                       # noqa: E731
        if form == "where_obj":
            q = ["where", "is"] + NP + ["now"]
            if words_only: return (q,)
            if e not in W.oloc: return idk(q)
            x, sp = W.oloc[e]; return q, x, sp, NP + ["is", "in", "the", x, "now"]
        if form == "where_person":
            q = ["where", "is"] + NP + ["now"]
            if words_only: return (q,)
            if e not in W.ploc: return idk(q)
            x, sp = W.ploc[e]; return q, x, sp, NP + ["is", "in", "the", x, "now"]
        if form == "where_live":                                                     # asked with a pronoun only (life asks it by name)
            q = ["where", "does"] + NP + ["live"]
            if words_only: return (q,)
            if e not in W.home: return idk(q)
            x, sp = W.home[e]; return q, x, sp, NP + ["lives", "in", "the", x]
        if form == "what_pet":                                                       # asked with a pronoun only (life asks it by name)
            q = ["what", "is"] + PS + [extra, "called"]
            if words_only: return (q,)
            if extra not in W.pets.get(e, {}): return idk(q)
            nm, sp = W.pets[e][extra]
            return None if nm in NOT_READ else (q, nm, sp, PS + [extra, "is", "called", nm])
        if form == "who_has":
            q = ["who", "has"] + NP + ["now"]
            if words_only: return (q,)
            if e not in W.hold: return idk(q)
            h, sp = W.hold[e]; return q, h or "nobody", sp, [h or "nobody", "has"] + NP + ["now"]
        if form == "who_gave":                                                       # extra = the receiver
            q = ["who", "gave"] + NP + ["to", extra]
            if words_only: return (q,)
            g = [x for x in W.gives if x[1] == e and x[2] == extra]
            if not g: return None
            return q, g[-1][0], [g[-1][3]], [g[-1][0], "gave"] + NP + ["to", extra]
        if form == "what_has":
            q = ["what", "does"] + NP + ["have"]
            if words_only: return (q,)
            hs = W.has(e)
            if len(hs) > 1: return None
            if not hs:
                if e not in W.ploc: return None
                return q, "nothing", s.lost(e), NP + ["has", "nothing"]
            return q, hs[0], W.hold[hs[0]][1], NP + ["has", "the", hs[0]]
        if form == "howmany_has":
            q = ["how", "many", "things", "does"] + NP + ["have"]
            if words_only: return (q,)
            hs = W.has(e)
            if len(hs) >= len(COUNT) or (not hs and e not in W.ploc): return None
            sp = [W.hold[o][1][-1] for o in hs] or s.lost(e); n = len(hs)
            return q, COUNT[n], sp, NP + (["has", "nothing"] if n == 0 else ["has", "one", "thing"] if n == 1 else ["has", COUNT[n], "things"])
        if form == "who_in":
            q = ["who", "is", "in", "the", e]; ps = W.people_in(e)
            if len(ps) != 1: return None
            return q, ps[0], W.ploc[ps[0]][1], [ps[0], "is", "in", "the", e]
        if form == "who_lives":
            q = ["who", "lives", "in", "the", e]; ps = [p for p, (x, _) in W.home.items() if x == e]
            if len(ps) != 1: return None
            return q, ps[0], W.home[ps[0]][1], [ps[0], "lives", "in", "the", e]
        if form == "what_in":
            q = ["what", "is", "in", "the", e]; os_ = W.objects_in(e)
            if len(os_) != 1: return None
            return q, os_[0], W.oloc[os_[0]][1], ["the", os_[0], "is", "in", "the", e]
        if form == "howmany_in":
            q = ["how", "many", "things", "are", "in", "the", e]; os_ = W.objects_in(e); n = len(os_)
            if n >= len(COUNT): return None
            sp = [W.oloc[o][1][-1] for o in os_]
            say = ["there", "is", "nothing", "in", "the", e] if n == 0 else ["there", "is", "one", "thing", "in", "the", e] if n == 1 else ["there", "are", COUNT[n], "things", "in", "the", e]
            return q, COUNT[n], sp or None, say
        if form == "what_gave":                                                      # extra = the receiver; e = the giver
            q = ["what", "did", e, "give", "to", extra]
            g = [x for x in W.gives if x[0] == e and x[2] == extra]
            if not g: return None
            return q, g[-1][1], [g[-1][3]], [e, "gave", "the", g[-1][1], "to", extra]
        if form.startswith("yn_"):
            return s.yesno(form, e, NP, PS, extra, words_only)
        raise ValueError(form)

    def yesno(s, form, e, NP, PS, x, words_only):
        W = s.W
        if form == "yn_obj_in":
            q = ["is"] + NP + ["in", "the", x]
            if words_only: return (q,)
            if e not in W.oloc: return q, UNKNOWN, None, IDK
            pl, sp = W.oloc[e]
            return (q, "yes", sp, ["yes"] + NP + ["is", "in", "the", x]) if pl == x else (q, "no", sp, ["no"] + NP + ["is", "not", "in", "the", x])
        if form == "yn_person_in":
            q = ["is"] + NP + ["in", "the", x]
            if words_only: return (q,)
            if e not in W.ploc: return q, UNKNOWN, None, IDK
            pl, sp = W.ploc[e]
            return (q, "yes", sp, ["yes"] + NP + ["is", "in", "the", x]) if pl == x else (q, "no", sp, ["no"] + NP + ["is", "not", "in", "the", x])
        if form == "yn_has":                                                         # x = a thing
            q = ["does"] + NP + ["have", "the", x]
            if words_only: return (q,)
            if x not in W.hold: return q, UNKNOWN, None, IDK
            h, sp = W.hold[x]
            return (q, "yes", sp, ["yes"] + NP + ["has", "the", x]) if h == e else (q, "no", sp, ["no"] + NP + ["does", "not", "have", "the", x])
        if form == "yn_live":                                                        # x = a place
            q = ["does"] + NP + ["live", "in", "the", x]
            if words_only: return (q,)
            if e not in W.home: return q, UNKNOWN, None, IDK                           # never told where she lives
            pl, sp = W.home[e]
            return (q, "yes", sp, ["yes"] + NP + ["lives", "in", "the", x]) if pl == x else (q, "no", sp, ["no"] + NP + ["does", "not", "live", "in", "the", x])
        if form == "yn_pet":                                                         # x = (kind, name)
            q = ["is"] + PS + [x[0], "called", x[1]]
            if x[1] in NOT_READ: return None
            if words_only: return (q,)
            if x[0] not in W.pets.get(e, {}): return q, UNKNOWN, None, IDK           # never told she has one
            nm, sp = W.pets[e][x[0]]
            return (q, "yes", sp, ["yes"] + PS + [x[0], "is", "called", x[1]]) if nm == x[1] else (q, "no", sp, ["no"] + PS + [x[0], "is", "not", "called", x[1]])
        raise ValueError(form)

    def lost(s, p):
        """the newest sentence in which p gave away or put down something (decides "nothing"), if any"""
        S = s.sents()
        for j in range(len(S) - 1, -1, -1):
            w = S[j]
            if w and w[0] == p and (w[1:3] == ["gave", "the"] or (w[-1] in OBJECTS and w[1:-1] in DROPS)): return [j]
            if life.BIG and w and w[0] == p and len(w) == 4 and w[1] in ("ate", "lost") and w[3] in OBJECTS: return [j]   # Stage 120
        return None

    # -- small talk and statements ---------------------------------------------------------------------
    def hello(s):
        q = [["hello"], ["hi"], ["good", "morning"], ["hello", "there"]][int(s.rng.integers(4))]
        s.turn(48, q, "hello", None, ["hello"], "hello")

    def thanks(s):
        if s.rng.random() < 0.7:
            q = [["thank", "you"], ["thanks"], ["thank", "you", "very", "much"]][int(s.rng.integers(3))]
            s.turn(48, q, "welcome", None, ["you", "are", "welcome"], "thanks")
        else:
            s.turn(48, [["bye"], ["goodbye"]][int(s.rng.integers(2))], "goodbye", None, ["goodbye"], "bye")

    def tell(s, w):
        s.turn(50, w, "remember", None, NOTED, "told", statement=True)


# -- what a conversation asks ------------------------------------------------------------------------------
OBJ_FORMS = ["where_obj", "who_has", "yn_obj_in"]
PERSON_FORMS = ["where_person", "what_has", "howmany_has", "yn_person_in", "yn_has", "yn_live", "yn_pet"]
PRON_ONLY = ["where_live", "what_pet"]                                             # named, these are life's own questions
PLACE_FORMS = ["who_in", "what_in", "howmany_in", "who_lives"]


def extra_for(c, form, e):
    r = c.rng
    if form == "yn_obj_in":
        pl = c.W.oloc.get(e, (None,))[0]
        return pl if pl and r.random() < 0.5 else str(r.choice([x for x in PLACES if x != pl]))
    if form == "yn_person_in":
        pl = c.W.ploc.get(e, (None,))[0]
        return pl if pl and r.random() < 0.5 else str(r.choice([x for x in PLACES if x != pl]))
    if form == "yn_has":
        hs = c.W.has(e)
        return str(r.choice(hs)) if hs and r.random() < 0.5 else str(r.choice([o for o in OBJECTS if o not in hs]))
    if form == "yn_live":
        h = c.W.home.get(e, (None,))[0]
        return h if h and r.random() < 0.5 else str(r.choice([x for x in PLACES if x != h]))
    if form == "yn_pet":
        pets = c.W.pets.get(e, {})
        if pets and r.random() < 0.6:
            k = str(r.choice(sorted(pets))); nm = pets[k][0]
            return (k, nm if r.random() < 0.5 else str(r.choice([n for n in PET_NAMES if n != nm])))
        return (str(r.choice(PETS)), str(r.choice([n for n in PET_NAMES if n not in NOT_READ])))
    if form == "what_pet":
        pets = c.W.pets.get(e, {})
        return str(r.choice(sorted(pets))) if pets and r.random() < 0.7 else str(r.choice(PETS))
    return None


def pron_of(e):
    return "it" if e in OBJECTS else ("she" if e in FEMALE else "he")


def ask_about(c, e, pron=False, tries=6):
    """one question about entity e (by name, or by its pronoun)"""
    forms = OBJ_FORMS if e in OBJECTS else PERSON_FORMS + (PRON_ONLY if pron else [])
    p = pron_of(e) if pron else None
    tgt = (c.resolve(p)[0] or e) if pron else e                                    # yes / no options are drawn for whoever "she" is
    for _ in range(tries):
        f = str(c.rng.choice(forms))
        if c.ask(f, e, p, extra_for(c, f, tgt)): return True
    return False


def follow_ups(c, e, n):
    """pronoun follow-ups on e; after an answer that names a new person ("emma has the cup"), the follow-up may
    turn to that person (she / he), as in "who has it now?" ... "where is she now?" """
    for _ in range(n):
        last = c.conv[-1] if c.conv else []
        named = [x for x in last if x in PEOPLE]
        if named and c.rng.random() < 0.5: e = named[0]
        ask_about(c, e, pron=True)


def segment(c, chat):
    r, W = c.rng, c.W
    known_o = [o for o in OBJECTS if o in W.oloc or o in W.hold]; known_p = [p for p in PEOPLE if p in W.ploc]
    u = r.random()
    holders = [p for p in known_p if W.has(p)]
    if u < 0.32 and (known_o or known_p):                                          # a question, then follow-ups with pronouns
        e = str(r.choice(holders if holders and r.random() < 0.5 else known_o + known_p)); ok = ask_about(c, e)
        if ok: follow_ups(c, e, int(r.integers(1, 3)))
    elif u < 0.48 and not chat:                                                    # a correction, then questions that must follow it
        correct(c)
    elif u < 0.58:                                                                 # about a place (in a chat: only one it was told about)
        told = sorted({w for s_ in c.conv for w in s_ if w in PLACES})
        for _ in range(4):
            f = str(r.choice(PLACE_FORMS))
            busy = sorted({x for x, _ in (W.ploc if f == "who_in" else W.home if f == "who_lives" else W.oloc).values()})
            x = str(r.choice(told)) if chat and told else None if chat else str(r.choice(busy if busy and r.random() < 0.7 else PLACES))
            if x and c.ask(f, x): break
    elif u < 0.74 and W.gives:                                                     # about a giving (two people: "she" may not resolve)
        same = [x for x in W.gives[-12:] if (x[0] in FEMALE) == (x[2] in FEMALE) and x[0] != x[2]]
        g, o, q_, _ = same[-1] if same and r.random() < 0.6 else W.gives[-int(r.integers(1, min(6, len(W.gives)) + 1))]
        if r.random() < 0.6: c.ask("who_gave", o, None, q_)
        else: c.ask("what_gave", g, None, q_)
        if r.random() < 0.8: follow_ups(c, str(r.choice([g, q_, g, q_, o])), 1)
    elif u < 0.84:                                                                 # a pronoun out of the blue
        e = str(r.choice(PEOPLE + OBJECTS)); ask_about(c, e, pron=True)
    else:                                                                          # a plain yes / no
        if known_o or known_p: ask_about(c, str(r.choice(known_o + known_p)), tries=8)


def correct(c):
    r, W = c.rng, c.W
    if r.random() < 0.55:                                                          # the place of a thing nobody holds
        loose = [o for o in OBJECTS if o in W.oloc and W.hold.get(o, (None,))[0] is None]
        if not loose: return
        o = str(r.choice(loose)); old = W.oloc[o][0]; new = str(r.choice([x for x in PLACES if x != old]))
        if r.random() < 0.5: c.ask("where_obj", o); lead = "no"
        else: lead = "actually"
        c.tell([lead, "the", o, "is", "in", "the", new])
        checks = [("where_obj", o, None), ("yn_obj_in", o, new), ("yn_obj_in", o, old), ("where_obj", o, "it"), ("what_in", new, None)]
    else:                                                                          # who holds a thing
        o = str(r.choice(OBJECTS)); h = W.hold.get(o, (None,))[0]
        p = str(r.choice([x for x in PEOPLE if x != h and x in W.ploc]))
        if r.random() < 0.5: c.ask("who_has", o); lead = "no"
        else: lead = "actually"
        c.tell([lead, p, "has", "the", o])
        checks = [("who_has", o, None), ("where_obj", o, None), ("yn_has", p, o), ("who_has", o, "it"), ("what_has", p, None)]
    if r.random() < 0.3: ask_about(c, str(r.choice(PEOPLE)))                       # sometimes something else first
    for k in r.permutation(len(checks))[:int(r.integers(1, 3))]:
        f, e, x = checks[int(k)]
        if x == "it": c.ask(f, e, "it")
        else: c.ask(f, e, None, x)


def chat_fact(c):
    """a fact told in a fresh chat, true in the world told so far"""
    r, W = c.rng, c.W; cast, things = c.cast, c.things
    if life.BIG and r.random() < 0.35: return big_fact(c)                        # Stage 120 (WORLD=big): the bigger world's facts too
    for _ in range(20):
        u = r.random(); p = str(r.choice(cast))
        if u < 0.3:
            x = str(r.choice([y for y in PLACES if y != W.ploc.get(p, (None,))[0]]))
            return [p] + MOVES[int(r.integers(len(MOVES)))] + [x]
        if u < 0.45:
            o = [o for o in things if o not in W.oloc and o not in W.hold]
            if o: return ["the", o[0], "is", "in", "the", str(r.choice(PLACES))]
        if u < 0.65 and p in W.ploc:
            o = [o for o in things if W.hold.get(o, (None,))[0] is None and W.oloc.get(o, (W.ploc[p][0],))[0] == W.ploc[p][0]]
            if o: return [p] + TAKES[int(r.integers(len(TAKES)))] + [str(r.choice(o))]
        if u < 0.75 and W.has(p):
            return [p] + DROPS[int(r.integers(len(DROPS)))] + [str(r.choice(W.has(p)))]
        if u < 0.87 and W.has(p) and p in W.ploc:
            q = [y for y in cast if y != p and W.ploc.get(y, (None,))[0] == W.ploc[p][0]]
            if q: return [p, "gave", "the", str(r.choice(W.has(p))), "to", str(r.choice(q))]
        if u < 0.94:
            return [p] + (["now"] if p in W.home else []) + ["lives", "in", "the", str(r.choice([y for y in PLACES if y != W.home.get(p, (None,))[0]]))]
        k = str(r.choice(PETS))
        if k not in W.pets.get(p, {}): return [p, "has", "a", k, "called", str(r.choice([n for n in PET_NAMES if n not in NOT_READ]))]
    return [str(r.choice(cast))] + MOVES[0] + [str(r.choice(PLACES))]


def big_fact(c):
    """Stage 120 (WORLD=big): a colour, a size, where a thing is kept, or one of the new actions, about this chat's things"""
    r = c.rng; o = str(r.choice(c.things)); p = str(r.choice(c.cast)); k = life.KIND_OF[o]; u = r.random()
    if u < 0.2 and k != "food": return ["the", o, "is", str(r.choice(life.COLOURS))]
    if u < 0.3 and k != "food": return ["the", o, "is", str(r.choice(life.SIZES))]
    if u < 0.45: return ["the", o, "is", "kept", "in", "the", str(r.choice(life.KEPT_IN[k]))]
    verbs = dict(food=["ate", "cooked", "bought"], kitchen=["washed"], clothes=["washed", "lost", "found"], toy=["played", "lost", "found"],
                 tool=["lost", "found"], thing=["lost", "found"])[k] + (["read"] if o in ("book", "letter") else []) + (["broke", "fixed"] if o in life.BREAKABLE else [])
    v = str(r.choice(verbs))
    return [p, "played", "with", "the", o] if v == "played" else [p, v, "the", o]


def life_sentences(L):
    sents, sday, by_day = [], [], {}
    for ep in L["episodes"]:
        for s in ep["sents"]: sents.append([str(w) for w in s]); sday.append(int(ep["day"]))
        by_day[ep["day"]] = len(sents)
    return sents, sday, by_day


def conversations(seed, L=None, n_conv=None, n_chat=None):
    """All practice conversations for one life seed: a list of conversations, each a list of items."""
    L = L or life.live(seed); sents, sday, by_day = life_sentences(L)
    n_conv = N_CONV if n_conv is None else n_conv; n_chat = N_CHAT if n_chat is None else n_chat
    out = []
    for k in range(n_conv + n_chat):
        rng = np.random.default_rng([seed, 118, k]); chat = k >= n_conv
        if chat:
            W = World(); c = Conv([], [], W, rng, 0, "chat", [], True)
            c.cast = [str(x) for x in rng.choice(PEOPLE, int(rng.integers(2, 4)), replace=False)]
            c.things = [str(x) for x in rng.choice(OBJECTS, int(rng.integers(1, 3)), replace=False)]
            if rng.random() < 0.4: c.hello()
            if rng.random() < 0.5: ask_about(c, str(rng.choice(c.cast + c.things)), pron=True)   # nothing to refer to yet
            for _ in range(int(rng.integers(2, 4))):
                for _ in range(int(rng.integers(1, 3))): c.tell(chat_fact(c))
                segment(c, True)
        else:
            d = int(rng.integers(0, L["days"])); upto = by_day[d]; W = World()
            for i, w in enumerate(sents[:upto]): W.hear(w, i)
            c = Conv(sents[:upto], [d - x for x in sday[:upto]], W, rng, d, L["seed"], sents, False)
            if rng.random() < 0.4: c.hello()
            target = int(rng.integers(4, 9))
            while len(c.items) < target: segment(c, False)
        if rng.random() < 0.5: c.thanks()
        out.append(c.items)
    return out


def items_of(seed):
    return [it for conv in conversations(seed) for it in conv]


def add(tasks, allc, mode):
    """hippo_events hook (DIALOG=1): add kinds 41-50 for the same train / test life seeds as stage100, and grow the
    one answer list by the conversation answers (yes, no, which, people, things, counts, ...)."""
    if mode != "store": raise ValueError("DIALOG needs LIFE=store (the conversation is read on after the whole life)")
    new = {k: dict(name=f"dlg{k}_{n}", train=[], test=[]) for k, n in KINDS.items()}
    for split, seeds in (("train", range(S100.N_TRAIN)), ("test", range(S100.TEST_BASE, S100.TEST_BASE + S100.N_TEST))):
        for seed in seeds:
            for it in items_of(seed): new[it["task"]][split].append(it)
    clash = set(new) & set(tasks)
    if clash: raise ValueError(f"dialog kinds {sorted(clash)} are already used")
    tasks.update(new)
    old = set(allc); allc = sorted(old | {it["ans"] for t in new.values() for it in t["train"] + t["test"]}); ix = {c: i for i, c in enumerate(allc)}
    for k, t in tasks.items():
        for it in t["train"] + t["test"]:
            seen = k in new or it["ans"] in old                                        # an answer outside the old list stays unseen (y = -1)
            it["cands"] = allc; it["y"] = ix[it["ans"]] if seen and it.get("y", 0) >= 0 else -1
    n_tr = sum(len(t["train"]) for t in new.values())
    print(f"dialog: {n_tr} training turns from {S100.N_TRAIN} lives ({n_tr / max(1, S100.N_TRAIN):.1f} per life), "
          f"{sum(len(t['test']) for t in new.values())} test turns; answer list {len(old)} -> {len(allc)}", flush=True)
    print("dialog turns per kind (train/test):", {new[k]["name"]: (len(new[k]["train"]), len(new[k]["test"])) for k in new}, flush=True)
    return tasks, allc


# -- checks and samples ------------------------------------------------------------------------------------
def check_world(seed):
    """the replay must agree with life.py's own answers to its "now" and "changed" questions"""
    L = life.live(seed); sents, sday, by_day = life_sentences(L); bad = 0; n = 0
    pos = {}
    k = 0
    for ep in L["episodes"]:
        for i in range(len(ep["sents"])): pos[(ep["day"], ep["episode"], i)] = k; k += 1
    for d in range(L["days"]):
        W = World()
        for i, w in enumerate(sents[:by_day[d]]): W.hear(w, i)
        for q in L["questions"]:
            if q["day"] != d: continue
            if q["kind"] == "now":
                n += 1; o = q["q"][3]; bad += (W.oloc[o][0], W.oloc[o][1]) != (q["ans"][0], [pos[tuple(q["supp"][0])]])
            elif q["kind"] == "changed":
                n += 1; bad += W.home[q["q"][2]][0] != q["ans"][0]
            elif q["kind"] == "told_once":
                n += 1; bad += W.pets[q["q"][2]][q["q"][4]][0] != q["ans"][0]
    return n, bad


def stats(seeds):
    from collections import Counter
    c, forms, ans, n_life = Counter(), Counter(), Counter(), 0
    for seed in seeds:
        its = items_of(seed); c.update(it["task"] for it in its); forms.update((it["task"], it["form"]) for it in its)
        ans.update((it["task"], it["ans"][0]) for it in its)
        n_life += len(life.live(seed)["questions"])
    n = len(seeds); tot = sum(c.values())
    print(f"{n} lives: {tot} dialog turns ({tot / n:.1f} per life) next to {n_life / n:.1f} life questions per life")
    for k in sorted(c):
        top = sorted(((v, a) for (t, a), v in ans.items() if t == k), reverse=True)[:6]
        print(f"  {k} {KINDS[k]:<10} {c[k] / n:5.1f} per life   answers: " + ", ".join(f"{a} {v / c[k]:.0%}" for v, a in top))


def samples(n, out, vocab=None):
    lines, allw, lifew, unk = [], set(), set(), []
    convs = [(seed, k, cv) for seed in (S100.TEST_BASE + i for i in range(3)) for k, cv in enumerate(conversations(seed))]
    picked, shown = [], set()                                                      # n // 4 fresh chats, the rest about a life; each pick shows
    for want_chat, m in ((True, n // 4), (False, n - n // 4)):                     # the kinds not shown yet, then the longest
        pool = [x for x in convs if (x[2][0]["lref"] == "chat") == want_chat]
        for _ in range(m):
            best = max(pool, key=lambda x: (len({it["task"] for it in x[2]} - shown), len(x[2])))
            pool.remove(best); picked.append(best); shown |= {it["task"] for it in best[2]}
    for seed, k, cv in picked:
        first = cv[0]; base = first["lsents"]
        lines.append("=" * 100)
        if first["lref"] == "chat": lines.append(f"FRESH CHAT (seed {seed}, conversation {k}): nothing said before it")
        else:
            lines.append(f"LIFE seed {seed} (test), conversation {k} at the end of day {first['day']}: {base} life sentences before it; the last three:")
            for j in range(max(0, base - 3), base): lines.append(f"    [{j}] (age {first['age'][j]}) " + " ".join(first["sents"][j]))
        for t, it in enumerate(cv):
            S = it["sents"]
            sup = "; ".join(f"[{j}] {' '.join(S[j])}" for j in it["supp"]) if it["supp"] else "-"
            lines.append(f"  turn {t + 1}: kind {it['task']} {KINDS[it['task']]} ({it['form']})")
            lines.append(f"      user : {' '.join(it['q'])}")
            lines.append(f"      vega : {' '.join(it['say'])}      [answer word: {it['ans'][0]}; know target: {0 if it['ans'] == (UNKNOWN,) else 1}; "
                         f"sents: {len(S)} ({len(S) - base if S != [['nothing']] else 0} from this conversation)]")
            lines.append(f"      supp : {sup}")
    lines.append("=" * 100)
    for seed in list(range(20)) + [S100.TEST_BASE + i for i in range(20)]:          # vocabulary check on many lives
        for it in items_of(seed):
            allw |= {w for s in it["sents"][it["lsents"]:] for w in s} | set(it["q"]) | set(it["say"]) | set(it["ans"])
        L = life.live(seed); lifew |= {w for e in L["episodes"] for s in e["sents"] for w in s}
    if vocab is not None:
        unk = sorted(w for w in allw if w not in vocab and w != UNKNOWN); unk_life = sorted(w for w in lifew if w not in vocab)
        lines.append(f"VOCABULARY CHECK on 40 lives (train seeds 0-19, test seeds {S100.TEST_BASE}-{S100.TEST_BASE + 19}): {len(allw)} distinct words "
                     f"in the conversations (every turn, every reply, every answer word); not in the reader's list: {unk or 'none'} "
                     f"(the answer word 'unknown' is life.py's own, said as 'i do not know', as in Stage 100). "
                     f"For comparison, life.py's own sentences use {len(lifew)} words; not in the reader's list: {unk_life or 'none'} "
                     f"(conversation turns never say these).")
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out, len(picked), "conversations")
    return unk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--stats", action="store_true")
    ap.add_argument("--lives", type=int, default=20); ap.add_argument("--samples", type=int, default=0); ap.add_argument("--out", default="")
    ap.add_argument("--vocab", default="/home/claude/warmind-backend/vega/memory.json"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        for sd in range(a.seed, a.seed + a.lives): print("seed", sd, "life answers checked, wrong:", check_world(sd))
    if a.stats: stats(list(range(a.seed, a.seed + a.lives)))
    if a.samples:
        import json
        voc = set(json.load(open(a.vocab))["itos"]) if a.vocab and os.path.exists(a.vocab) else None
        print("not in vocabulary:", samples(a.samples, a.out or "dialog_samples.txt", voc))
