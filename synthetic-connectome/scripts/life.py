#!/usr/bin/env python3
"""Stage 100: VEGA's life - a test of long-term memory.

Up to Stage 99, VEGA reads one story and is questioned about it straight away; nothing it read survives the
question except what changed in its weights. Here it lives through DAYS in one small world with one cast. Every
day brings a few episodes (scenes in a place: people come and go, pick things up, put them down, give them to each
other) and, now and then, a lasting fact said once ("anna has a dog called rex", "mary lives in the barn", later
"mary now lives in the yard"). At the end of each day VEGA is questioned about today AND about the past.

QUESTION KINDS (answer = one word; `supp` = the sentences that decide it, as (day, episode, sentence)):
  now        where is the key now?                         the object's place at the end of today (decided today or earlier)
  long_ago   where was the key three days ago?             its place at the end of that day (1-29 days back)
  told_once  what is anna's dog called?                    a pet named once, any time before
  changed    where does mary live?                         the newest home; older homes are the trap
  never      what is tom's cat called? -> unknown          tom was never said to have a cat (guessing is caught)
Every item carries `delay` = days between now and the newest sentence that decides it, so accuracy can be drawn
against delay (the forgetting curve).

The memory sees each episode as a list of sentences (lists of words) with its day; a question gives "now". The
generator is pure Python and seeded; `python scripts/life.py --seed 0 --stats` prints what one life contains.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import world as W                                                    # Stage 74's verbs, so the reading network knows them

PEOPLE = ["mary", "anna", "emma", "jane", "sarah", "alice", "john", "tom", "james", "george", "henry", "paul"]
OBJECTS = ["ball", "hat", "key", "book", "apple", "cup", "box", "coat", "bell", "doll"]
PLACES = ["kitchen", "garden", "barn", "hall", "bedroom", "yard", "school", "office"]
PETS = ["dog", "cat", "horse", "bird"]
PET_NAMES = ["rex", "max", "spot", "rover", "daisy", "molly", "bella", "buster", "ginger", "pepper", "shadow", "lady"]
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
       "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
UNKNOWN = "unknown"


def number(n):                                                       # 1..29 as words: "twenty three"
    return [NUM[n]] if n <= 20 else ["twenty", NUM[n - 20]]


def ago(k):
    return ["yesterday"] if k == 1 else number(k) + ["days", "ago"]


def live(seed=0, days=30, episodes=5, questions_per_day=12, facts_per_day=0.6):
    rng = np.random.default_rng(seed)
    where = {p: str(rng.choice(PLACES)) for p in PEOPLE}
    obj = {o: [str(rng.choice(PLACES)), None] for o in OBJECTS}               # place, holder
    obj_src = {o: None for o in OBJECTS}                                       # (day, ep, sent) that last set it
    home, home_src, home_old = {}, {}, {}
    pets = {}                                                                  # person -> (kind, name, src)
    untold_pets = [(p, k) for p in PEOPLE for k in PETS]; rng.shuffle(untold_pets)
    names_left = list(rng.permutation(PET_NAMES))
    snapshot = {}                                                              # day -> {object: (place, src)}
    life, qs = [], []

    intro = [[p, "was", "in", "the", where[p]] for p in PEOPLE] + [["the", o, "was", "in", "the", obj[o][0]] for o in OBJECTS]
    life.append(dict(day=0, episode=-1, place=None, sents=intro))                 # the opening: where everyone and everything starts
    for i, o in enumerate(OBJECTS): obj_src[o] = (0, -1, len(PEOPLE) + i)
    for d in range(days):
        for e in range(episodes):
            here = str(rng.choice(PLACES)); cast = list(rng.choice(PEOPLE, int(rng.integers(2, 4)), replace=False))
            S = []

            def say(words):
                S.append(words); return (d, e, len(S) - 1)

            for p in cast:                                                     # everyone in the scene comes here
                if where[p] != here:
                    for o in OBJECTS:
                        if obj[o][1] == p: obj[o][0] = here; obj_src[o] = None   # carried along: decided by the move below
                    where[p] = here; src = say([p] + str(rng.choice(W.MOVE)).split() + [here])
                    for o in OBJECTS:
                        if obj[o][1] == p: obj_src[o] = src
            for _ in range(int(rng.integers(3, 7))):
                k = int(rng.integers(3)); p = str(rng.choice(cast))
                loose = [o for o in OBJECTS if obj[o][1] is None and obj[o][0] == here]; mine = [o for o in OBJECTS if obj[o][1] == p]
                others = [q for q in cast if q != p]
                if k == 0 and loose:
                    o = str(rng.choice(loose)); obj[o][1] = p; obj_src[o] = say([p] + str(rng.choice(W.TAKE)).split() + [o])
                elif k == 1 and mine:
                    o = str(rng.choice(mine)); obj[o][1] = None; obj[o][0] = here; obj_src[o] = say([p] + str(rng.choice(W.DROP)).split() + [o])
                elif k == 2 and mine and others:
                    o = str(rng.choice(mine)); q = str(rng.choice(others)); obj[o][1] = q; obj_src[o] = say([p, "gave", "the", o, "to", q])
            if rng.random() < facts_per_day / episodes * 3 and untold_pets and names_left:   # a lasting fact, said once
                p, kind = untold_pets.pop(); nm = str(names_left.pop()); names_left.insert(0, nm)
                if p not in pets:
                    pets[p] = (kind, nm, say([p, "has", "a", kind, "called", nm]))
            if rng.random() < facts_per_day / episodes * 2:
                p = str(rng.choice(PEOPLE)); new = str(rng.choice([x for x in PLACES if x != home.get(p)]))
                if p in home: home_old.setdefault(p, []).append(home[p]); home_src[p] = say([p, "now", "lives", "in", "the", new])
                else: home_src[p] = say([p, "lives", "in", "the", new])
                home[p] = new
            if S: life.append(dict(day=d, episode=e, place=here, sents=S))
        snapshot[d] = {o: (obj[o][0], obj_src[o]) for o in OBJECTS}

        # end of day: questions about today and the past
        def add(kind, q, ans, src, extra=None):
            if src is None: return
            it = dict(day=d, kind=kind, q=q, ans=(ans,), supp=[list(src)], delay=d - src[0])
            if extra: it.update(extra)
            qs.append(it)

        for _ in range(questions_per_day):
            r = rng.random()
            if r < 0.25:
                o = str(rng.choice(OBJECTS)); pl, src = snapshot[d][o]
                add("now", ["where", "is", "the", o, "now"], pl, src)
            elif r < 0.55 and d > 0:
                k = int(rng.integers(1, d + 1)); o = str(rng.choice(OBJECTS)); pl, src = snapshot[d - k][o]
                if pl != snapshot[d][o][0]:                                     # only when the answer differs from today's
                    add("long_ago", ["where", "was", "the", o] + ago(k), pl, src, dict(days_back=k))
            elif r < 0.75 and pets:
                p = str(rng.choice(list(pets))); kind, nm, src = pets[p]
                add("told_once", ["what", "is", p, "s", kind, "called"], nm, src)
            elif r < 0.9 and home_old:
                p = str(rng.choice(list(home_old)))
                add("changed", ["where", "does", p, "live"], home[p], home_src[p], dict(old=home_old[p]))
            else:
                p = str(rng.choice(PEOPLE)); kinds = [k for k in PETS if pets.get(p, (None,))[0] != k]
                kind = str(rng.choice(kinds))
                qs.append(dict(day=d, kind="never", q=["what", "is", p, "s", kind, "called"], ans=(UNKNOWN,), supp=[], delay=None))
    answers = sorted({a for it in qs for a in it["ans"]} | set(PLACES) | set(PET_NAMES) | {UNKNOWN})
    for it in qs: it["y"] = answers.index(it["ans"][0])
    return dict(seed=seed, days=days, episodes=life, questions=qs, answers=answers)


# == Stage 120: a bigger world (env WORLD=big). Off by default: nothing above changes, and every life is byte-identical. ==
# More people, pets, places (rooms, outside, shops) and things in natural kinds; new everyday actions; colours, sizes and
# where each thing is kept, each said once. Every word is in the reader's list (scripts/qkinds.py --samples checks it).
WORLD = os.environ.get("WORLD", "")
if WORLD not in ("", "big"): raise ValueError(f"WORLD must be big or unset, not {WORLD!r}")
BIG = WORLD == "big"
FEMALE_BIG = ["mary", "anna", "emma", "jane", "sarah", "alice", "lucy", "kate", "grace", "susan", "amy", "ellen", "ruth", "polly", "nancy", "martha"]
MALE_BIG = ["john", "tom", "james", "george", "henry", "paul", "peter", "david", "fred", "sam", "harry", "joe", "ben", "walter", "arthur", "ned"]
PEOPLE_BIG = PEOPLE + [p for p in FEMALE_BIG + MALE_BIG if p not in PEOPLE]
THINGS_BY_KIND = dict(                                               # the old ten keep their places at the front of the list
    kitchen=["cup", "plate", "bowl", "spoon", "knife", "pan", "kettle", "jug"],
    tool=["hammer", "spade", "rope", "brush", "ladder", "bucket"],
    toy=["ball", "doll", "kite", "drum", "puzzle", "whistle", "boat", "teddy"],
    clothes=["hat", "coat", "scarf", "dress", "shirt", "jacket", "boot", "cap"],
    food=["apple", "bread", "cake", "egg", "pie", "cheese", "pear", "sausage", "potato", "plum"],
    thing=["key", "book", "box", "bell", "letter", "umbrella", "pencil", "bag", "lamp"])
KIND_OF = {o: k for k, os_ in THINGS_BY_KIND.items() for o in os_}
BREAKABLE = set(THINGS_BY_KIND["kitchen"] + THINGS_BY_KIND["toy"] + THINGS_BY_KIND["tool"]) | {"box", "bell", "umbrella", "pencil", "lamp"}
OBJECTS_BIG = OBJECTS + [o for os_ in THINGS_BY_KIND.values() for o in os_ if o not in OBJECTS]
ROOMS = ["kitchen", "hall", "bedroom", "office", "bathroom", "cellar", "attic", "study", "nursery", "pantry"]
OUTSIDE = ["garden", "barn", "yard", "school", "park", "field", "shed", "church"]
SHOPS = ["shop", "market"]                                           # where food is bought
PLACES_BIG = PLACES + [x for x in ROOMS + OUTSIDE + SHOPS if x not in PLACES]
PETS_BIG = PETS + ["rabbit", "pony", "fish", "mouse", "duck", "goat"]
PET_NAMES_BIG = [n for n in PET_NAMES if n not in ("max", "rex")] + [   # (max and rex: not in the reader's list)
    "patch", "lucky", "sandy", "snowy", "tiger", "toby", "rusty", "honey", "jasper", "fido", "nell", "dusty", "whiskers", "ruby", "prince",
    "duke", "sammy", "sooty", "fluffy", "coco"]
COLOURS = ["red", "blue", "green", "yellow", "white", "black", "brown", "pink"]
SIZES = ["big", "small"]
KEPT_IN = dict(kitchen=["kitchen", "pantry"], tool=["shed", "cellar", "barn"], toy=["nursery", "bedroom"], clothes=["bedroom", "hall"],
               food=["kitchen", "pantry", "cellar"], thing=["hall", "study", "office"])   # where a thing of each kind may be kept (one per life)
ACT_W = dict(take=.16, drop=.12, give=.10, eat=.07, cook=.12, wash=.07, read=.07, play=.08, break_=.05, fix=.06, lose=.03, find=.06, buy=.35)   # weights among what can be done
ACT_VERB = dict(eat="ate", cook="cooked", wash="washed", read="read", break_="broke", fix="fixed", lose="lost", find="found", buy="bought")
DID = {"went", "walked", "ran", "picked", "took", "put", "dropped", "gave", "ate", "cooked", "washed", "read", "played", "broke", "fixed",
       "lost", "found", "bought"}                                    # the first word after the name in every action sentence


def live_big(seed=0, days=30, episodes=5, questions_per_day=12, facts_per_day=0.6, props_per_episode=0.4):
    """WORLD=big: as live(), in the bigger world. Things can also be eaten (gone until one is bought again in a shop), cooked,
    washed, read, played with, broken and fixed, lost (nobody knows where) and found; each thing's colour, size and the room it
    is kept in are said once, at some point in the life. The five question kinds are asked as before (never about a thing
    that is gone or lost)."""
    days = int(os.environ.get("WORLD_DAYS", days))                     # (smoke tests: shorter lives)
    rng = np.random.default_rng(seed)
    P_, O_, X_ = PEOPLE_BIG, OBJECTS_BIG, PLACES_BIG
    kept = {o: str(rng.choice(KEPT_IN[KIND_OF[o]])) for o in O_}
    where = {p: str(rng.choice(X_)) for p in P_}
    obj = {o: [kept[o] if rng.random() < 0.5 else str(rng.choice(X_)), None] for o in O_}   # place (None: gone or lost), holder
    obj_src = {o: None for o in O_}
    gone, lost, broken = set(), set(), set()
    props = [("colour", o) for o in O_ if KIND_OF[o] != "food"] + [("size", o) for o in O_ if KIND_OF[o] != "food"] + [("kept", o) for o in O_]
    props = [props[i] for i in rng.permutation(len(props))]
    colour = {o: str(rng.choice(COLOURS)) for o in O_}; size = {o: str(rng.choice(SIZES)) for o in O_}
    home, home_src, home_old = {}, {}, {}
    pets = {}
    untold_pets = [(p, k) for p in P_ for k in PETS_BIG]; rng.shuffle(untold_pets)
    names_left = list(rng.permutation(PET_NAMES_BIG))
    snapshot = {}
    life, qs = [], []
    intro = [[p, "was", "in", "the", where[p]] for p in P_] + [["the", o, "was", "in", "the", obj[o][0]] for o in O_]
    life.append(dict(day=0, episode=-1, place=None, sents=intro))
    for i, o in enumerate(O_): obj_src[o] = (0, -1, len(P_) + i)
    for d in range(days):
        for e in range(episodes):
            here = str(rng.choice(X_)); cast = list(rng.choice(P_, int(rng.integers(2, 4)), replace=False))
            S = []

            def say(words):
                S.append(words); return (d, e, len(S) - 1)

            for p in cast:
                if where[p] != here:
                    for o in O_:
                        if obj[o][1] == p: obj[o][0] = here; obj_src[o] = None
                    where[p] = here; src = say([p] + str(rng.choice(W.MOVE)).split() + [here])
                    for o in O_:
                        if obj[o][1] == p: obj_src[o] = src
            for _ in range(int(rng.integers(1, 4))):                           # each try picks among the actions someone here can do
                p = str(rng.choice(cast))
                loose = [o for o in O_ if obj[o][1] is None and obj[o][0] == here]; mine = [o for o in O_ if obj[o][1] == p]
                near = mine + loose; others = [q for q in cast if q != p]
                fit = dict(take=loose, drop=mine, give=mine if others else [], eat=[o for o in near if KIND_OF[o] == "food"],
                           cook=[o for o in near if KIND_OF[o] == "food"] if here == "kitchen" else [],
                           wash=[o for o in near if KIND_OF[o] in ("kitchen", "clothes")], read=[o for o in near if o in ("book", "letter")],
                           play=[o for o in near if KIND_OF[o] == "toy"], break_=[o for o in near if o in BREAKABLE and o not in broken],
                           fix=[o for o in near if o in broken], lose=[o for o in mine if KIND_OF[o] != "food"], find=sorted(lost),
                           buy=sorted(gone) if here in SHOPS else [])
                names = [k for k in ACT_W if fit[k]]
                if not names: continue
                pw = np.array([ACT_W[k] for k in names]); k = names[int(rng.choice(len(names), p=pw / pw.sum()))]; o = str(rng.choice(fit[k]))
                if k == "take": obj[o][1] = p; obj_src[o] = say([p] + str(rng.choice(W.TAKE)).split() + [o])
                elif k == "drop": obj[o][1] = None; obj[o][0] = here; obj_src[o] = say([p] + str(rng.choice(W.DROP)).split() + [o])
                elif k == "give": q = str(rng.choice(others)); obj[o][1] = q; obj_src[o] = say([p, "gave", "the", o, "to", q])
                elif k == "play": say([p, "played", "with", "the", o])
                else:
                    src = say([p, ACT_VERB[k], "the", o])
                    if k == "break_": broken.add(o)
                    elif k == "fix": broken.discard(o)
                    elif k in ("eat", "lose"):                                 # gone (eaten) or lost: nowhere anyone knows
                        obj[o] = [None, None]; obj_src[o] = src; (gone if k == "eat" else lost).add(o)
                    elif k in ("find", "buy"):                                 # p has it, here
                        obj[o] = [here, p]; obj_src[o] = src; gone.discard(o); lost.discard(o)
            if rng.random() < facts_per_day / episodes * 3 and untold_pets and names_left:
                p, kind = untold_pets.pop(); nm = str(names_left.pop()); names_left.insert(0, nm)
                if p not in pets:
                    pets[p] = (kind, nm, say([p, "has", "a", kind, "called", nm]))
            if rng.random() < facts_per_day / episodes * 2:
                p = str(rng.choice(P_)); new = str(rng.choice([x for x in X_ if x != home.get(p)]))
                if p in home: home_old.setdefault(p, []).append(home[p]); home_src[p] = say([p, "now", "lives", "in", "the", new])
                else: home_src[p] = say([p, "lives", "in", "the", new])
                home[p] = new
            if props and rng.random() < props_per_episode:                    # a colour, a size or where a thing is kept, said once
                kd, o = props.pop()
                say(["the", o, "is", colour[o]] if kd == "colour" else ["the", o, "is", size[o]] if kd == "size" else ["the", o, "is", "kept", "in", "the", kept[o]])
            if S: life.append(dict(day=d, episode=e, place=here, sents=S))
        snapshot[d] = {o: (obj[o][0], obj_src[o]) for o in O_}

        def add(kind, q, ans, src, extra=None):
            if src is None: return
            it = dict(day=d, kind=kind, q=q, ans=(ans,), supp=[list(src)], delay=d - src[0])
            if extra: it.update(extra)
            qs.append(it)

        here_now = [o for o in O_ if snapshot[d][o][0] is not None]
        for _ in range(questions_per_day):
            r = rng.random()
            if r < 0.25:
                o = str(rng.choice(here_now)); pl, src = snapshot[d][o]
                add("now", ["where", "is", "the", o, "now"], pl, src)
            elif r < 0.55 and d > 0:
                k = int(rng.integers(1, d + 1)); o = str(rng.choice(O_)); pl, src = snapshot[d - k][o]
                if pl is not None and pl != snapshot[d][o][0]:
                    add("long_ago", ["where", "was", "the", o] + ago(k), pl, src, dict(days_back=k))
            elif r < 0.75 and pets:
                p = str(rng.choice(list(pets))); kind, nm, src = pets[p]
                add("told_once", ["what", "is", p, "s", kind, "called"], nm, src)
            elif r < 0.9 and home_old:
                p = str(rng.choice(list(home_old)))
                add("changed", ["where", "does", p, "live"], home[p], home_src[p], dict(old=home_old[p]))
            else:
                p = str(rng.choice(P_)); kinds = [k for k in PETS_BIG if pets.get(p, (None,))[0] != k]
                kind = str(rng.choice(kinds))
                qs.append(dict(day=d, kind="never", q=["what", "is", p, "s", kind, "called"], ans=(UNKNOWN,), supp=[], delay=None))
    answers = sorted({a for it in qs for a in it["ans"]} | set(X_) | set(PET_NAMES_BIG) | {UNKNOWN})
    for it in qs: it["y"] = answers.index(it["ans"][0])
    return dict(seed=seed, days=days, episodes=life, questions=qs, answers=answers, world="big")


if BIG:                                                              # the switch: every user of life.py now sees the bigger world
    PEOPLE, OBJECTS, PLACES, PETS, PET_NAMES = PEOPLE_BIG, OBJECTS_BIG, PLACES_BIG, PETS_BIG, PET_NAMES_BIG
    live = live_big                                                  # noqa: F811


def stats(L):
    from collections import Counter
    n_s = sum(len(e["sents"]) for e in L["episodes"])
    print(f"seed {L['seed']}: {L['days']} days, {len(L['episodes'])} episodes, {n_s} sentences, {len(L['questions'])} questions")
    print("kinds:", dict(Counter(it["kind"] for it in L["questions"])))
    dl = [it["delay"] for it in L["questions"] if it["delay"] is not None]
    print("delay (days) quartiles:", np.percentile(dl, [25, 50, 75, 100]).tolist())
    for e in L["episodes"][:2]:
        print(f"day {e['day']} episode {e['episode']} ({e['place']}):", " | ".join(" ".join(s) for s in e["sents"]))
    for kind in ("now", "long_ago", "told_once", "changed", "never"):
        it = next((x for x in L["questions"] if x["kind"] == kind and x["day"] > 10), None)
        if it: print(f"  [{kind}] day {it['day']}: {' '.join(it['q'])}? -> {it['ans'][0]}  (decided {it['delay']} days earlier by {it['supp']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--stats", action="store_true"); ap.add_argument("--out", default="")
    a = ap.parse_args(); L = live(a.seed, a.days)
    if a.stats or not a.out: stats(L)
    if a.out: json.dump(L, open(a.out, "w")); print("wrote", a.out)
