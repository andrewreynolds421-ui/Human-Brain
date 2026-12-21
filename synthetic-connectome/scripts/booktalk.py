"""Stage 134: speaking real sentences - VEGA's speech learns from books (env BOOKS=1).

Up to now VEGA's speech network (Broca's role) only ever said sentences built from patterns about its small world
("the cup is in the garden now"). Asked about anything else, it strings words together. People learn to talk from
real language heard around them; the charter's next step is real text, in school order. Here the speech network
learns from 175 public-domain children's books (Project Gutenberg; the same books its reader learned to read from).
Two kinds of lesson, both SPEECH ONLY (no answer word is picked; only the spoken sentence is taught):
  71 next_line   VEGA's memory holds the last 3-8 sentences of a book; asked "what happened next" / "go on", it says
                 the book's next sentence. Its first thought is taught to land on the last sentence (--sup).
  72 reply       book dialogue: the memory holds the narration before a line of speech; the line ("are you hungry?")
                 is the question, and VEGA says the reply the next speaker gave in the book. Real conversation, in
                 real words, by real authors.
Twelve whole books are kept apart for the test (no sentence of them is ever practised).

MEASURE: the share of words VEGA's speech predicts right, one word at a time, given the words before it (teacher
forced, as its training) on the test books' sentences. Yardsticks on the same words: the most common word, and a
bigram model (the word most often after the previous word in the training books; a hand-written count). It succeeds
if VEGA beats the bigram, because then its speech uses what it remembers and what was said, not only the last word.
Sample sentences it says are printed (the books are in the public domain).

    BOOKS=1 BOOKS_DIRS=/home/claude/corpora/books,/home/claude/corpora/books_more python scripts/hippo_events.py ...
    python scripts/booktalk.py --stats          # counts and yardsticks only
"""
import argparse, collections, glob, os, re, sys

import numpy as np

KINDS = {71: "next_line", 72: "reply"}
E = os.environ.get
DIRS = E("BOOKS_DIRS", "/home/claude/corpora/books,/home/claude/corpora/books_more").split(",")
N_TRAIN, N_TEST = int(E("BOOKS_TRAIN", 40000)), int(E("BOOKS_TEST", 1000))    # items per kind
N_HELD = int(E("BOOKS_HELD", 12))
MAXW, MAXQ, MAXS = 14, 20, 40                                                 # said sentence (the speech network's limit), a line heard, a sentence remembered
ASK_NEXT = [["what", "happened", "next"], ["go", "on"], ["and", "then"], ["what", "happens", "next"], ["tell", "me", "more"]]
QUOTE = re.compile(r'[\u201c"]([^\u201d"]{2,400})[\u201d"]')
WORD = re.compile(r"[a-z]+")


def words(t):
    t = t.lower().replace("\u2019", "'").replace("\u2018", "'").replace("'s ", " s ")
    return WORD.findall(t)


def book_text(d):
    fs = sorted(glob.glob(os.path.join(d, "*.txt")), key=lambda f: ("-0" not in f, f))
    if not fs: return ""
    t = open(fs[0], encoding="utf-8", errors="replace").read()
    a = re.search(r"\*\*\* ?START OF.*?\*\*\*", t); b = re.search(r"\*\*\* ?END OF", t)
    return t[a.end() if a else 0: b.start() if b else len(t)]


def parse(text):
    """paragraphs -> (sentences in order [word lists], dialogue pairs [(context end index, line heard, reply)])"""
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    sents, pairs, prev_q = [], [], None
    for p in paras:
        if not p or p.isupper() or len(p) < 3: prev_q = None; continue
        q = QUOTE.findall(p); opens = p[0] in "\u201c\""
        if prev_q is not None and opens and q:
            heard, reply = words(prev_q[1]), words(q[0])
            if 2 <= len(heard) <= MAXQ and 3 <= len(reply) <= MAXW: pairs.append((prev_q[0], heard, reply))
        start = len(sents)
        for s in re.split(r"(?<=[.!?])[\u201d\"']?\s+", p):
            w = words(s)
            if len(w) >= 3: sents.append(w[:MAXS])
        prev_q = (start, q[-1]) if (opens and q) else None
    return sents, pairs


def load():
    books = sorted(d for root in DIRS for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    held = set(books[::max(1, len(books) // N_HELD)][:N_HELD])
    out = {"train": [], "test": []}
    for d in books: out["test" if d in held else "train"].append((os.path.basename(d), *parse(book_text(d))))
    return out


def make(books, n, rng, split):
    nxt, rep = [], []
    per = max(1, n // max(1, len(books)))
    for name, sents, pairs in books:
        ok = [i for i in range(3, len(sents)) if len(sents[i]) <= MAXW]
        for i in rng.permutation(ok)[:per]:
            k = int(rng.integers(3, 9)); ctx = sents[max(0, i - k):i]
            nxt.append(dict(sents=ctx, q=list(ASK_NEXT[int(rng.integers(len(ASK_NEXT)))]), say=list(sents[i]), supp=[len(ctx) - 1], book=name))
        for j in rng.permutation(len(pairs))[:per]:
            end, heard, reply = pairs[j]; k = int(rng.integers(3, 9)); ctx = sents[max(0, end - k):end] or [["nothing"]]
            rep.append(dict(sents=ctx, q=list(heard), say=list(reply), supp=None, book=name))
    out = {}
    for kind, its in ((71, nxt), (72, rep)):
        its = [its[i] for i in rng.permutation(len(its))[:n]]
        for it in its:
            it.update(ans=("next", "line"), task=kind, kind="b_" + KINDS[kind], form=KINDS[kind], delay=None, day=0, speech_only=True,
                      age=np.zeros(len(it["sents"]), np.int8))
        out[kind] = its
    return out


def yardsticks(train, test):
    """next-word accuracy of the most common word and of a bigram count, on the test sentences' words (after <s>)"""
    big, uni = collections.defaultdict(collections.Counter), collections.Counter()
    for _, sents, pairs in train:
        for w in sents + [r for _, _, r in pairs]:
            p = "<s>"
            for x in w + ["</s>"]: big[p][x] += 1; uni[x] += 1; p = x
    top = uni.most_common(1)[0][0]; best = {p: c.most_common(1)[0][0] for p, c in big.items()}
    res = {}
    for k, its in test.items():
        n = u = b = 0
        for it in its:
            p = "<s>"
            for x in it["say"] + ["</s>"]: n += 1; u += x == top; b += best.get(p, top) == x; p = x
        res[KINDS[k]] = dict(words=n, most_common_word=round(u / max(1, n), 4), bigram=round(b / max(1, n), 4))
    return res


def add(tasks, allc):
    """hippo_events hook (BOOKS=1): kinds 71-72, speech only (y = -1: no answer word; the speech loss teaches them)"""
    rng = np.random.default_rng(134); B = load()
    if not B["train"]: raise SystemExit(f"BOOKS: no books found in {DIRS}")
    tr, te = make(B["train"], N_TRAIN, rng, "train"), make(B["test"], N_TEST, rng, "test")
    if int(E("BOOKS_EVAL_TRAIN", 0)): te = {k: tr[k][:N_TEST] for k in tr}                 # (a diagnosis: test on lessons it practised)
    for k in KINDS:
        if k in tasks: raise ValueError(f"book kind {k} is already used")
        for it in tr[k] + te[k]: it["cands"] = allc; it["y"] = -1
        tasks[k] = dict(name=f"book{k}_{KINDS[k]}", train=tr[k], test=te[k])
    ys = yardsticks(B["train"], te)
    print("books (Stage 134):", len(B["train"]), "books to learn from,", len(B["test"]), "kept for the test;",
          {KINDS[k]: (len(tr[k]), len(te[k])) for k in KINDS}, "(train, test); dialogue pairs:", sum(len(p) for _, _, p in B["train"]),
          "; yardsticks (next word right):", ys, flush=True)
    return tasks, allc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stats", action="store_true"); a = ap.parse_args()
    B = load(); rng = np.random.default_rng(134); te = make(B["test"], N_TEST, rng, "test")
    print(len(B["train"]), "train books,", len(B["test"]), "test books:", [b for b, _, _ in B["test"]])
    print("sentences:", sum(len(s) for _, s, _ in B["train"]), "dialogue pairs:", sum(len(p) for _, _, p in B["train"]))
    print("yardsticks:", yardsticks(B["train"], te))
    for k in KINDS:
        for it in te[k][:3]: print(f"[{KINDS[k]}] memory ends: {' '.join(it['sents'][-1])!r}\n   heard: {' '.join(it['q'])!r}\n   says: {' '.join(it['say'])!r}")
