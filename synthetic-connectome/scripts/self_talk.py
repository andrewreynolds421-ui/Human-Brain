"""Stage 133: VEGA and you - talking about itself and about the person it talks with (env SELF=1, with DIALOG=1).

In the app (16-19 Dec 2026) Andrew said "my name is andrew", "your name is VEGA", then asked "what is your name?" and
VEGA strung words together ("shadow your are is called"). Two things were never in its lessons:
  * the person it talks with, and itself, as things to remember facts about;
  * PERSPECTIVE in words: what the speaker says with "I / my" is "you / your" when VEGA says it back, and "you / your"
    becomes "I / my / me". ("your name is vega" ... "what is your name" -> "my name is vega".)
Children learn this swap of I and you from the people talking to them (deictic shifting; e.g. Clark 1978, Charney 1980),
and it is the same knowing-who-is-who as the temporoparietal junction's perspective work (Stage 120): here in language.

The lessons are fresh chats, like the app's: a few things are said about the speaker, about VEGA and about people of its
small world, mixed, then asked about. Everything said, and VEGA's replies, is kept as memory (as dialog.py). Facts can
change ("i went to the barn" after "i went to the kitchen"): the newest counts. Asked about something never said:
"i do not know your name" (the know target), never a guess.
  65 self_name      "what is your name" / "who are you" / "do you know your name"  -> "my name is vega"
  66 speaker_name   "what is my name" / "who am i" / "do you remember my name"   -> "your name is andrew"
  67 speaker_facts  "where do i live" / "where am i" / "what do i have" / "what is my dog called" -> "you live in the barn" ...
  68 self_facts     "who made you" / "where are you" / "what do you have"           -> "andrew made me" / "i am in the kitchen" ...
  69 others         questions about people of its world asked in these same chats   -> "emma is in the garden" (I / you must not leak)
  70 told_self      the statements themselves: "my name is X" -> "nice to meet you X"; "your name is X" -> "my name is X"; others ->
                    "i will remember that"
Names: 60% of chats start as the app's does, with "your name is vega" / "my name is vega" already in memory (Stage 133b: in the
app VEGA then gave the speaker its own name, "nice to meet you vega"; with its name present it must still copy the speaker's);
in the rest VEGA is told another name or none, so it reads its name from what it was told; the speaker's names come from 196 first names, 62 of which the
reader has never seen (copied, as Stage 125's open answers). The answer word is the name, place or thing.

    SELF=1 SELF_CHATS=6000 SELF_TEST=600 (with DIALOG=1 LIFE=store COPY=1) python scripts/hippo_events.py ...
    python scripts/self_talk.py --samples 3        # print sample chats (invented words only; nothing licensed)
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dialog as D                                                          # noqa: E402

KINDS = {65: "self_name", 66: "speaker_name", 67: "speaker_facts", 68: "self_facts", 69: "others", 70: "told_self"}
N_TRAIN, N_TEST = int(os.environ.get("SELF_CHATS", 6000)), int(os.environ.get("SELF_TEST", 600))
NAMES = ("andrew james john robert michael william david richard joseph thomas charles chris daniel matthew anthony mark paul steven kevin "
         "brian george edward ronald timothy jason jeffrey ryan jacob gary nicholas eric jonathan stephen larry justin scott brandon benjamin "
         "samuel frank gregory raymond alexander patrick jack dennis jerry tyler aaron henry adam douglas nathan peter zachary kyle walter "
         "harold carl jeremy keith roger gerald ethan arthur terry christian sean lawrence austin joe noah jesse albert bryan billy bruce "
         "willie jordan dylan alan ralph gabriel roy juan wayne eugene logan randy louis russell vincent philip bobby johnny bradley mary "
         "patricia jennifer linda elizabeth barbara susan jessica sarah karen nancy lisa betty margaret sandra ashley kimberly emily donna "
         "michelle dorothy carol amanda melissa deborah stephanie rebecca sharon laura cynthia kathleen amy shirley angela helen anna brenda "
         "pamela nicole emma samantha katherine christine debra rachel catherine carolyn janet ruth maria heather diane virginia julie joyce "
         "victoria olivia kelly christina lauren joan evelyn judith megan cheryl andrea hannah martha jacqueline frances gloria ann teresa "
         "kathryn sara janice jean alice madison doris abigail julia judy grace denise amber marilyn beverly danielle theresa sophia marie "
         "diana brittany natalie isabella charlotte rose alexis kayla").split()
NAMES = [n for n in NAMES if n not in set(D.PEOPLE)]                        # the speaker is never one of the world's people
BOT_NAMES = ["vega"] * len(NAMES) + ["lyra", "nova", "orion", "atlas", "echo", "sage", "pixel", "comet", "rasputin", "luna"] + NAMES
NOTED = D.NOTED
PET_NAMES = [n for n in D.PET_NAMES if n not in D.NOT_READ]


class Chat(D.Conv):
    """a dialog.Conv with the speaker's and VEGA's own facts: {fact: (value, sentence index)}"""

    def __init__(s, rng):
        super().__init__([], [], D.World(), rng, 0, "chat", [], True)
        s.me, s.you = {}, {}                                                       # me = the speaker's facts, you = VEGA's facts (as the speaker says them)
        s.cast = [str(x) for x in rng.choice(D.PEOPLE, int(rng.integers(1, 3)), replace=False)]
        s.things = [str(x) for x in rng.choice(D.OBJECTS, int(rng.integers(1, 3)), replace=False)]

    def turn(s, kind, q, ans, supp, say, form, statement=False):
        """dialog.Conv.turn, with this stage's kind names"""
        S = s.sents()
        it = dict(sents=S, q=list(q), ans=(ans,), supp=sorted(set(supp), key=supp.index) if supp else None,
                  kind=("s_" + KINDS[kind]) if kind in KINDS else ("d_" + D.KINDS[kind]), task=kind, form=form, delay=None, day=0,
                  age=np.zeros(len(S), np.int8), say=list(say), lref="chat", life=[], lsents=0)
        assert not it["supp"] or max(it["supp"]) < len(S), (it["supp"], len(S))
        s.items.append(it)
        if statement: s.W.hear(q, len(s.conv))
        s.conv.append(list(q)); s.conv.append(list(say))

    def say_fact(s, who, key, val, q, reply):
        i = len(s.base) + len(s.conv)
        s.turn(70, q, reply[1], None, reply[0], "told_" + who + "_" + key)
        (s.me if who == "me" else s.you)[key] = (val, i)

    # -- statements ------------------------------------------------------------------------------------
    def tell_me(s, fact=False):
        r = s.rng; u = 0.3 + 0.7 * r.random() if fact else r.random()
        if not fact and (u < 0.3 or "name" not in s.me):
            n = s.me["name"][0] if "name" in s.me and r.random() < 0.5 else str(r.choice(NAMES))
            q = [["my", "name", "is", n], ["i", "am", n], ["call", "me", n], ["hi", "i", "am", n]][int(r.integers(4))]
            return s.say_fact("me", "name", n, q, (["nice", "to", "meet", "you", n], n))
        if u < 0.5:
            p = str(r.choice(D.PLACES)); return s.say_fact("me", "live", p, ["i", "live", "in", "the", p], (NOTED, "remember"))
        if u < 0.7:
            p = str(r.choice(D.PLACES)); q = [["i", "went", "to", "the", p], ["i", "am", "in", "the", p]][int(r.integers(2))]
            return s.say_fact("me", "at", p, q, (NOTED, "remember"))
        if u < 0.85:
            o = str(r.choice(D.OBJECTS)); q = [["i", "have", "the", o], ["i", "picked", "up", "the", o]][int(r.integers(2))]
            return s.say_fact("me", "has", o, q, (NOTED, "remember"))
        k = str(r.choice(D.PETS)); n = str(r.choice(PET_NAMES))
        s.say_fact("me", "pet_" + k, n, ["i", "have", "a", k, "called", n], (NOTED, "remember"))

    def tell_you(s, fact=False):
        r = s.rng; u = 0.35 + 0.65 * r.random() if fact else r.random()
        if not fact and (u < 0.35 or "name" not in s.you):
            n = s.you["name"][0] if "name" in s.you and r.random() < 0.5 else str(r.choice(BOT_NAMES))
            q = [["your", "name", "is", n], ["you", "are", "called", n], ["i", "will", "call", "you", n], ["you", "are", n]][int(r.integers(4))]
            return s.say_fact("you", "name", n, q, (["my", "name", "is", n], n))
        if u < 0.55:
            if "name" in s.me and r.random() < 0.4: maker, q = s.me["name"][0], ["i", "made", "you"]          # "i" = the speaker, whose name it was told
            else:
                maker = s.me["name"][0] if "name" in s.me and r.random() < 0.5 else str(r.choice(NAMES))
                q = [[maker, "made", "you"], [maker, "built", "you"]][int(r.integers(2))]
            return s.say_fact("you", "maker", maker, q, (NOTED, "remember"))
        if u < 0.78:
            p = str(r.choice(D.PLACES)); return s.say_fact("you", "at", p, ["you", "are", "in", "the", p], (NOTED, "remember"))
        o = str(r.choice(D.OBJECTS)); q = [["you", "have", "the", o], ["i", "gave", "you", "the", o]][int(r.integers(2))]
        s.say_fact("you", "has", o, q, (NOTED, "remember"))

    # -- questions -------------------------------------------------------------------------------------
    def ask_me(s, name=False):
        r = s.rng; facts = [k for k in s.me if k != "name"]
        if name and "name" not in s.me and r.random() < 0.6: s.tell_me()                           # usually it was told first
        if not name and not facts and r.random() < 0.75: s.tell_me(fact=True); facts = [k for k in s.me if k != "name"]
        if name: key = "name"
        else: key = str(r.choice(facts if facts and r.random() < 0.8 else ["live", "at", "has"]))   # mostly what it was told; sometimes not: "i do not know"
        f = s.me.get(key)
        if key == "name":
            q, yes = [(["what", "is", "my", "name"], 0), (["who", "am", "i"], 1), (["do", "you", "know", "my", "name"], 2), (["do", "you", "remember", "my", "name"], 2)][int(r.integers(4))]
            if f: say = [["your", "name", "is", f[0]], ["you", "are", f[0]], ["yes", "your", "name", "is", f[0]]][yes]
            return s.turn(66, q, f[0] if f else "unknown", [f[1]] if f else None, say if f else ["i", "do", "not", "know", "your", "name"], "me_name")
        if key.startswith("pet_"):
            k = key[4:]; return s.turn(67, ["what", "is", "my", k, "called"], f[0], [f[1]], ["your", k, "is", "called", f[0]], "me_pet")
        q, say = dict(live=(["where", "do", "i", "live"], ["you", "live", "in", "the"]), at=(["where", "am", "i"], ["you", "are", "in", "the"]),
                      has=(["what", "do", "i", "have"], ["you", "have", "the"]))[key]
        s.turn(67, q, f[0] if f else "unknown", [f[1]] if f else None, say + [f[0]] if f else D.IDK, "me_" + key)

    def ask_you(s, name=False):
        r = s.rng; facts = [k for k in s.you if k != "name"]
        if not name and not facts and r.random() < 0.75: s.tell_you(fact=True); facts = [k for k in s.you if k != "name"]
        if name: key = "name"
        else: key = str(r.choice(facts if facts and r.random() < 0.8 else ["maker", "at", "has"]))
        f = s.you.get(key)
        if key == "name":
            if not f: return
            q, k = [(["what", "is", "your", "name"], 0), (["who", "are", "you"], 1), (["what", "are", "you", "called"], 0),
                    (["do", "you", "know", "your", "name"], 2), (["do", "you", "know", "what", "your", "name", "is"], 2)][int(r.integers(5))]
            say = [["my", "name", "is", f[0]], ["i", "am", f[0]], ["yes", "my", "name", "is", f[0]]][k]
            return s.turn(65, q, f[0], [f[1]], say, "you_name")
        if key == "maker":
            q = [["who", "made", "you"], ["who", "built", "you"], ["who", "is", "your", "creator"]][int(r.integers(3))]
            return s.turn(68, q, f[0] if f else "unknown", [f[1]] if f else None, [f[0], "made", "me"] if f else D.IDK, "you_maker")
        q, say = dict(at=(["where", "are", "you"], ["i", "am", "in", "the"]), has=(["what", "do", "you", "have"], ["i", "have", "the"]))[key]
        s.turn(68, q, f[0] if f else "unknown", [f[1]] if f else None, say + [f[0]] if f else D.IDK, "you_" + key)

    def ask_world(s):
        """a question about the world's people and things, in the same chat (recorded as kind 69)"""
        if not (s.W.ploc or s.W.oloc or s.W.hold) or s.rng.random() < 0.3: s.tell(D.chat_fact(s))
        known = sorted(set(s.W.ploc) | set(s.W.oloc) | {o for o, h in s.W.hold.items() if h and h[0]})
        n = len(s.items); e = str(s.rng.choice(known if known and s.rng.random() < 0.8 else s.cast + s.things)); D.ask_about(s, e, tries=6)
        for it in s.items[n:]:
            if it["task"] in (44, 45, 49, 43, 46, 41): it["task"], it["kind"] = 69, "s_others"


def chat(rng):
    c = Chat(rng)
    u0 = rng.random()                                                             # how the chat starts:
    if u0 < 0.6: c.say_fact("you", "name", "vega", ["your", "name", "is", "vega"], (["my", "name", "is", "vega"], "vega"))   # as the app's: its first memory
    elif u0 < 0.8: c.tell_you()                                                   # another name, said by the speaker
    if rng.random() < 0.4: c.hello()
    for _ in range(int(rng.integers(4, 9))):
        u = rng.random()
        if u < 0.22: c.tell_me()
        elif u < 0.40: c.tell_you()
        elif u < 0.50: c.tell(D.chat_fact(c))
        elif u < 0.58: c.ask_me(name=True)
        elif u < 0.70: c.ask_me()
        elif u < 0.78: c.ask_you(name=True)
        elif u < 0.88: c.ask_you()
        else: c.ask_world()
    for _ in range(int(rng.integers(1, 3))): (c.ask_me if rng.random() < 0.5 else c.ask_you)(name=rng.random() < 0.4)
    if rng.random() < 0.4: c.thanks()
    return c.items


def items(split):
    n, base = (N_TRAIN, 0) if split == "train" else (N_TEST, 10 ** 6)
    return [it for k in range(n) for it in chat(np.random.default_rng([base + k, 133]))]


def add(tasks, allc):
    """hippo_events hook (SELF=1): kinds 65-70 (fresh chats about the speaker and VEGA), answers added to the list"""
    new = {k: dict(name=f"self{k}_{n}", train=[], test=[]) for k, n in KINDS.items()}
    clash = set(new) & set(tasks)
    if clash: raise ValueError(f"self kinds {sorted(clash)} are already used")
    mine = []
    for split in ("train", "test"):
        for it in items(split):
            if it["task"] in new: new[it["task"]][split].append(it); mine.append(it)
            elif it["task"] in tasks: tasks[it["task"]][split].append(it); mine.append(it)   # greetings / thanks / world facts: their own kinds
    tasks.update(new)
    old = set(allc); allc = sorted(old | {it["ans"] for it in mine}); ix = {c: i for i, c in enumerate(allc)}
    mine_ids = {id(it) for it in mine}
    for k, t in tasks.items():
        for it in t["train"] + t["test"]:
            it["cands"] = allc
            if id(it) in mine_ids: it["y"] = ix[it["ans"]]
            else: it["y"] = ix[it["ans"]] if it.get("y", 0) >= 0 and it["ans"] in ix else -1
    print("self talk (Stage 133):", {new[k]["name"]: (len(new[k]["train"]), len(new[k]["test"])) for k in new},
          f"(train, test turns); answer list {len(old)} -> {len(allc)}", flush=True)
    return tasks, allc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--samples", type=int, default=3); a = ap.parse_args()
    for k in range(a.samples):
        print(f"--- chat {k}")
        for it in chat(np.random.default_rng([k, 133])):
            print(f"  [{it['task']} {KINDS.get(it['task'], it['kind'])}]  you: {' '.join(it['q'])}   ->  vega: {' '.join(it['say'])}   (answer: {it['ans'][0]}, from {it['supp']})")
