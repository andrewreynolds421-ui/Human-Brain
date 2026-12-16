"""Stage 126 (WIKI_QA=1): VEGA reads real pages it has never seen and answers from them, pointing at the sentence it used.

The first research practice. Kinds (task numbers 61+, so they never collide with bAbI 1-22, life 31-35, talk 41-50, qkinds 51-57):
  61 wiki_cloze      the story is 5-20 real sentences in a row from one Simple English Wikipedia article (at most WIKI_MAXW
                     words); the question is one of those sentences with one content word replaced by "what"; the answer is
                     that word, which must be COPIED from the page (COPY=1: it is not added to the answer list); the source
                     (supp[0], the sentence the first thought is taught to land on) is the sentence that holds it.
  62 wiki_two_pages  the same, but a paragraph of another article (same split) comes before or after the page, as a
                     distractor: VEGA must find the right page first. The answer word never occurs in the distractor.
Only the blanking is generated ("what" in place of the word); everything else is the article's own text.

WHICH WORD IS BLANKED. A content word of 3+ letters: not a function word (STOP), not said twice in its own sentence (it
could be copied from the question itself), not in the distractor page. With chance WIKI_REC (0.8) it is a word that the
page also uses in another sentence (a word the page is about, so the answer rests on the page, not on the grammar of the
blanked sentence alone); otherwise any content word. The blanked sentence stays in the page: the skill is to find the
sentence the question comes from and copy the missing word (find-and-point, the first step of research reading).

SPLIT. By article: article n of the dump is a test page if crc32("wiki<n>") % 100 < WIKI_TEST_PCT (5). Test pages are
never trained on; distractors are drawn from the same split.

WORDS. Every word of the items is registered with the reader at once (the reader's one-word-at-a-time registration is
quadratic). With BIG_VOCAB (Stage 119) the grown words read with their rows; words still unknown that the pages write with a
capital letter (mid-sentence, more often than not) are read through the grown reader's shared <name> row; COPY adds the
spelling code of every word the reader did not learn. Nothing changes for any other text (bAbI words are all known).

LICENCE. Simple English Wikipedia is CC BY-SA 4.0. Pages are downloaded at the start of the job to /tmp and kept in
memory; no article text is printed or written to any output. Only numbers go out (build statistics, scores).

ONE SUBJECT (Stage 127, a small learner brain's reading). WIKI_TOPIC=programming,computer,software,internet keeps only the
articles whose title or own [[Category:...]] tags contain a keyword (WIKI_TOPIC_NOT=game drops those that also match an excluded
word). The same article numbers decide the split, but WIKI_TOPIC_TEST_PCT (20) of the subject's articles are its test pages.
A general test set (WIKI_GTEST items per kind, test only) is cut from the other topics' WIKI_TEST_PCT test pages, to see
whether learning one subject costs general reading. Titles and category names are read, never printed or saved.

    WIKI_QA=1 COPY=1 BIG_VOCAB=<grown_vocab_s0.pt> python scripts/hippo_events.py ...     (off: hippo_events is unchanged)
    WIKI_URL=file:///tmp/x.xml.bz2 ...                                                       local test with a made-up dump
"""
import collections, os, resource, sys, time, urllib.request, zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grow_vocab as GV                                                     # noqa: E402  (wiki_articles, split_sents, register)

KINDS = {61: "wiki_cloze", 62: "wiki_two_pages"}
E = os.environ.get
URL = E("WIKI_URL", GV.URL)
DEST = E("WIKI_DUMP", "/tmp/vg_wiki/simplewiki-pages-articles.xml.bz2")
N_TRAIN, N_TEST = int(E("WIKI_TRAIN", 60000)), int(E("WIKI_NTEST", 1000))   # items per kind
TEST_PCT = int(E("WIKI_TEST_PCT", 5))
S_LO, S_HI = (int(x) for x in E("WIKI_SENTS", "5,20").split(","))
MAXW, MAXS = int(E("WIKI_MAXW", 400)), int(E("WIKI_MAXS", 40))              # words per story, per sentence
REC = float(E("WIKI_REC", 0.8))
Q_PER_PAGE = int(E("WIKI_Q", 2))                                            # kind 61 questions per page (different sentences)
BLANK = "what"
TOPIC = [w.strip().lower() for w in E("WIKI_TOPIC", "").split(",") if w.strip()]   # Stage 127: one subject only (a small learner brain's)
TOPIC_NOT = [w.strip().lower() for w in E("WIKI_TOPIC_NOT", "").split(",") if w.strip()]
TOPIC_PCT = int(E("WIKI_TOPIC_TEST_PCT", 20))                                # the subject's own test pages (the subject is small)
N_GTEST = int(E("WIKI_GTEST", N_TEST))                                       # general test items per kind: other topics' test pages
GENERAL = {}                                                                 # {group name: items} - test only, never trained on
STOP = set("""a an the and or but nor so yet if then than that this these those there here which who whom whose what when where
why how is are was were be been being am do does did done has have had having will would shall should can could may might must
not no yes of in on at to for from by with about into onto over under after before between through during without within
along across against among around behind below above beside upon off out up down as it its it's he him his she her hers they
them their theirs we us our you your i me my mine also very more most much many some any all each every both either neither
other another such own same only just still even too again ever never one two three first second new old called known used
made became become often usually sometimes because while although though since until unless whether""".split())
STATS = {}


def fetch():
    """the dump, downloaded once to /tmp (urllib also reads file:// URLs, for local tests)"""
    if os.path.exists(DEST) and os.path.getsize(DEST) > 0: return DEST, 0.0
    os.makedirs(os.path.dirname(DEST), exist_ok=True); t0 = time.time()
    req = urllib.request.Request(URL, headers={"User-Agent": "VEGA-wiki-reading/1.0 (https://github.com/andrewreynolds421-ui/Human-Brain; research)"})
    with urllib.request.urlopen(req) as r, open(DEST + ".part", "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b)
    os.replace(DEST + ".part", DEST)
    return DEST, time.time() - t0


def window(sents, rng, lo, hi, maxw):
    """a run of lo..hi sentences in a row (each at most MAXS words), at most maxw words: [(words, capitals)] or None"""
    runs, cur = [], []
    for s in sents:
        if len(s[0]) <= MAXS: cur.append(s)
        else: runs.append(cur); cur = []
    runs.append(cur); runs = [r for r in runs if len(r) >= lo]
    if not runs: return None
    r = runs[int(rng.integers(len(runs)))]; n = min(int(rng.integers(lo, hi + 1)), len(r)); a = int(rng.integers(len(r) - n + 1)); w = r[a:a + n]
    while len(w) > lo and sum(len(s[0]) for s in w) > maxw: w = w[:-1]
    return w if sum(len(s[0]) for s in w) <= maxw else None


def cloze(S, C, rng, avoid=frozenset(), skip=()):
    """(sentence j, position p, the word recurs elsewhere on the page?) for one blank, or None"""
    cand = []
    for j, s in enumerate(S):
        if j in skip: continue
        others = {w for k, t in enumerate(S) if k != j for w in t}
        for p, w in enumerate(s):
            if len(w) < 3 or w in STOP or "'" in w or w in avoid or s.count(w) > 1: continue
            cand.append((j, p, w in others))
    if not cand: return None
    rec = [c for c in cand if c[2]]
    pool = rec if rec and rng.random() < REC else cand
    return pool[int(rng.integers(len(pool)))]


def item(S, C, j, p, rec, off=0, page=None):
    w = S[j][p]
    it = dict(sents=S, q=S[j][:p] + [BLANK] + S[j][p + 1:], ans=(w,), supp=[off + j], wrec=bool(rec), wcap=bool(C[j][p] and p > 0))
    if page is not None: it["wpage"] = page                                    # (first, last) sentence of the right page
    return it


def build(seed=126):
    rng = np.random.default_rng(seed); t0 = time.time(); rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path, dl = fetch(); t1 = time.time()
    out = {sp: {k: [] for k in KINDS} for sp in ("train", "test")}; want = {"train": N_TRAIN, "test": N_TEST}
    prev = {"train": None, "test": None}; cap, low = collections.Counter(), collections.Counter(); n_art = n_used = 0
    for n, text in enumerate(GV.wiki_articles(path)):
        n_art += 1; sp = "test" if zlib.crc32(f"wiki{n}".encode()) % 100 < TEST_PCT else "train"; d = out[sp]
        if all(len(d[k]) >= want[sp] for k in KINDS):
            if all(len(out[s][k]) >= want[s] for s in out for k in KINDS): break
            continue
        w = window(list(GV.split_sents(text, True)), rng, S_LO, S_HI, MAXW)
        if w is None: continue
        n_used += 1; S = [[sys.intern(x) for x in s] for s, _ in w]; C = [c for _, c in w]
        for s, c in zip(S, C):
            for k in range(1, len(s)): (cap if c[k] else low)[s[k]] += 1
        if len(d[61]) < want[sp]:
            used = set()
            for _ in range(Q_PER_PAGE):
                z = cloze(S, C, rng, skip=used)
                if z is None: break
                used.add(z[0]); d[61].append(item(S, C, *z))
        if len(d[62]) < want[sp] and prev[sp] is not None:
            A, B = trim(S, C, MAXW // 2), trim(*prev[sp], MAXW // 2)
            if A and B:
                z = cloze(A[0], A[1], rng, avoid=frozenset(x for s in B[0] for x in s))
                if z is not None:
                    first = rng.random() < 0.5; off = 0 if first else len(B[0])
                    sents = A[0] + B[0] if first else B[0] + A[0]
                    it = item(A[0], A[1], *z, off=off, page=(off, off + len(A[0]) - 1)); it["sents"] = sents; d[62].append(it)
        prev[sp] = (S, C)
    t2 = time.time()
    names = {w for w in cap if cap[w] > low[w]}
    st = dict(articles_read=n_art, pages_used=n_used, download_s=round(dl, 1), parse_s=round(t2 - t1, 1),
              rss_mb_before=round(rss0 / 1024), rss_mb_after=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              settings=dict(sents=[S_LO, S_HI], maxw=MAXW, maxs=MAXS, rec=REC, q_per_page=Q_PER_PAGE, test_pct=TEST_PCT, seed=seed))
    for sp in out:
        for k in KINDS:
            its = out[sp][k]
            if not its: continue
            st[f"{KINDS[k]}_{sp}"] = dict(n=len(its), sentences=round(float(np.mean([len(i["sents"]) for i in its])), 1),
                                         words=round(float(np.mean([sum(map(len, i["sents"])) for i in its])), 1),
                                         answer_recurs=round(float(np.mean([i["wrec"] for i in its])), 3), answer_capital=round(float(np.mean([i["wcap"] for i in its])), 3))
    return out, names, st


def on_topic(title, cats):
    """the page is on the subject if a keyword is in its title or in one of its own category names (and no excluded word is)"""
    t = [title.lower()] + [c.lower() for c in cats]
    return any(k in x for k in TOPIC for x in t) and not any(k in x for k in TOPIC_NOT for x in t)


def build_topic(seed=126):
    """WIKI_TOPIC (Stage 127): kinds 61-62 from the subject's pages only. Split by article as before (the same article
    numbers), but WIKI_TOPIC_TEST_PCT of the subject's articles are its test pages. A general test set is made from the
    OTHER topics' test pages (WIKI_TEST_PCT, the same pages a general WIKI_QA run holds out): did learning one subject cost
    general reading? Other topics' training pages are never read. Distractors (kind 62) come from the same subject and split."""
    rng = np.random.default_rng(seed); t0 = time.time(); rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path, dl = fetch(); t1 = time.time()
    out = {sp: {k: [] for k in KINDS} for sp in ("train", "test", "gtest")}; want = {"train": N_TRAIN, "test": N_TEST, "gtest": N_GTEST}
    prev = {sp: None for sp in out}; cap, low = collections.Counter(), collections.Counter(); n_art = n_used = 0; pages = collections.Counter()
    for n, (title, cats, text) in enumerate(GV.wiki_articles(path, meta=True)):
        n_art += 1; on = on_topic(title, cats); h = zlib.crc32(f"wiki{n}".encode()) % 100
        sp = ("test" if h < TOPIC_PCT else "train") if on else ("gtest" if h < TEST_PCT else None)
        if sp is None: continue
        pages[sp] += 1; d = out[sp]
        if all(len(d[k]) >= want[sp] for k in KINDS):
            if all(len(out[s][k]) >= want[s] for s in out for k in KINDS): break
            continue
        w = window(list(GV.split_sents(text, True)), rng, S_LO, S_HI, MAXW)
        if w is None: continue
        n_used += 1; S = [[sys.intern(x) for x in s] for s, _ in w]; C = [c for _, c in w]
        for s, c in zip(S, C):
            for k in range(1, len(s)): (cap if c[k] else low)[s[k]] += 1
        if len(d[61]) < want[sp]:
            used = set()
            for _ in range(Q_PER_PAGE):
                z = cloze(S, C, rng, skip=used)
                if z is None: break
                used.add(z[0]); d[61].append(item(S, C, *z))
        if len(d[62]) < want[sp] and prev[sp] is not None:
            A, B = trim(S, C, MAXW // 2), trim(*prev[sp], MAXW // 2)
            if A and B:
                z = cloze(A[0], A[1], rng, avoid=frozenset(x for s in B[0] for x in s))
                if z is not None:
                    first = rng.random() < 0.5; off = 0 if first else len(B[0])
                    sents = A[0] + B[0] if first else B[0] + A[0]
                    it = item(A[0], A[1], *z, off=off, page=(off, off + len(A[0]) - 1)); it["sents"] = sents; d[62].append(it)
        prev[sp] = (S, C)
    t2 = time.time()
    names = {w for w in cap if cap[w] > low[w]}
    st = dict(articles_read=n_art, pages_used=n_used, download_s=round(dl, 1), parse_s=round(t2 - t1, 1),
              rss_mb_before=round(rss0 / 1024), rss_mb_after=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              topic=dict(n_keywords=len(TOPIC), n_excluded=len(TOPIC_NOT), subject_train_pages=pages["train"], subject_test_pages=pages["test"],
                         general_test_pages_seen=pages["gtest"], subject_test_pct=TOPIC_PCT),
              settings=dict(sents=[S_LO, S_HI], maxw=MAXW, maxs=MAXS, rec=REC, q_per_page=Q_PER_PAGE, test_pct=TEST_PCT, seed=seed))
    for sp in out:
        for k in KINDS:
            its = out[sp][k]
            if not its: continue
            st[f"{KINDS[k]}_{sp}"] = dict(n=len(its), sentences=round(float(np.mean([len(i["sents"]) for i in its])), 1),
                                         words=round(float(np.mean([sum(map(len, i["sents"])) for i in its])), 1),
                                         answer_recurs=round(float(np.mean([i["wrec"] for i in its])), 3), answer_capital=round(float(np.mean([i["wcap"] for i in its])), 3))
    return out, names, st


def trim(S, C, maxw):
    """the page cut to at most maxw words (at least 3 sentences), or None"""
    k = len(S)
    while k > 3 and sum(len(s) for s in S[:k]) > maxw: k -= 1
    return (S[:k], C[:k]) if sum(len(s) for s in S[:k]) <= maxw else None


def baselines(its):
    """hand-written yardsticks (NOT VEGA, never trained): the page's most frequent content word not in the question;
    and a string matcher - the sentence sharing most words with the question, and its word the question lacks"""
    fr = mt = src = 0
    for it in its:
        qs = set(it["q"]); c = collections.Counter(w for s in it["sents"] for w in s if w not in STOP and len(w) >= 3 and w not in qs)
        fr += bool(c) and c.most_common(1)[0][0] == it["ans"][0]
        j = max(range(len(it["sents"])), key=lambda k: len(qs & set(it["sents"][k])) - 0.01 * len(it["sents"][k])); src += j == it["supp"][0]
        miss = [w for w in it["sents"][j] if w not in qs]; mt += bool(miss) and miss[0] == it["ans"][0]
    n = max(1, len(its))
    return dict(page_most_frequent_word=round(fr / n, 4), matcher_answer=round(mt / n, 4), matcher_source=round(src / n, 4))


def add(tasks, allc, M):
    """hippo_events hook (WIKI_QA=1): kinds 61-62 from real pages; the answer list does not grow (answers are copied)"""
    if not int(E("COPY", 0)): raise ValueError("WIKI_QA needs COPY=1 (answers are copied from the page)")
    clash = set(KINDS) & set(tasks)
    if clash: raise ValueError(f"wiki kinds {sorted(clash)} are already used")
    out, names, st = (build_topic if TOPIC else build)(int(E("WIKI_SEED", 126)))
    t0 = time.time(); allw = {w for sp in out for k in out[sp] for it in out[sp][k] for s in it["sents"] + [it["q"]] for w in s}
    V0 = M.V; GV.register(M, sorted(allw))                                      # every word at once
    G = getattr(M, "grown", None); nm = 0
    if G is not None:                                                           # still-unknown names: the grown reader's <name> row
        import torch
        n = len(M.itos)
        if G.lut.shape[0] < n: G.lut = torch.cat([G.lut, G.lut.new_full((n - G.lut.shape[0],), -1)])
        ids = torch.tensor([M.stoi[w] for w in names if w in allw and M.stoi[w] >= V0], dtype=torch.long)
        if len(ids): free = G.lut[ids] < 0; G.lut[ids[free]] = 0; nm = int(free.sum())
    ix = {c: i for i, c in enumerate(allc)}
    for k in KINDS:
        tasks[k] = dict(name=f"wq{k}_{KINDS[k]}", train=out["train"][k], test=out["test"][k])
        for it in tasks[k]["train"] + tasks[k]["test"]: it["cands"] = allc; it["y"] = ix.get(it["ans"], -1)
    GENERAL.clear()
    for k in (KINDS if TOPIC else ()):                                          # Stage 127: other topics' test pages (test only)
        GENERAL[f"wq{k}_general_{KINDS[k][5:]}"] = out["gtest"][k]
        for it in out["gtest"][k]: it["cands"] = allc; it["y"] = ix.get(it["ans"], -1)
    aw = [it["ans"][0] for k in KINDS for it in out["test"][k]]
    lut = G.lut if G is not None else None
    how = collections.Counter("known" if M.stoi[w] < V0 else ("name_row" if lut is not None and int(lut[M.stoi[w]]) == 0 else
                              "grown_row" if lut is not None and int(lut[M.stoi[w]]) > 0 else "unknown") for w in aw)
    st.update(distinct_words=len(allw), new_ids=len(M.itos) - V0, names_to_name_row=nm, register_s=round(time.time() - t0, 1),
              test_answers_read_as={k: round(v / max(1, len(aw)), 3) for k, v in sorted(how.items())},
              baselines={KINDS[k]: baselines(out["test"][k]) for k in KINDS})
    if TOPIC: st["baselines"].update({g: baselines(v) for g, v in GENERAL.items()})
    STATS.clear(); STATS.update(st)
    print("wiki reading kinds 61-62:", {k: (len(out["train"][k]), len(out["test"][k])) for k in KINDS}, "(train, test items);",
          f"{st['articles_read']} articles read, {st['pages_used']} pages used; download {st['download_s']} s, parse {st['parse_s']} s,",
          f"peak memory {st['rss_mb_after']} MB; answers read as {st['test_answers_read_as']}", flush=True)
    print("yardsticks on the test pages (hand-written, not VEGA):", st["baselines"], flush=True)
    return tasks, allc


def evaluate(groups, run, net):
    """per kind: right, source right (first thought on the answer's sentence), right page (kind 62), copied, gate, pointer
    right, and right by answer kind. run(items) -> one record per item. Numbers only."""
    import torch
    res = {}; net.eval()
    with torch.no_grad():
        for name, its in groups.items():
            R = []
            for k0 in range(0, len(its), 32): R += run(its[k0:k0 + 32])
            m = lambda f, sel=None: round(float(np.mean([f(r, i) for r, i in zip(R, its) if sel is None or sel(i, r)])), 4) if any(sel is None or sel(i, r) for r, i in zip(R, its)) else None
            r = dict(n=len(its), acc=m(lambda r, i: r["right"]), source_right=m(lambda r, i: r["first"] == i["supp"][0]),
                     copied=m(lambda r, i: r["copied"]), gate=m(lambda r, i: r["gate"]), pointer_right=m(lambda r, i: r["pointer"]),
                     acc_answer_recurs=m(lambda r, i: r["right"], lambda i, r: i["wrec"]), acc_answer_once=m(lambda r, i: r["right"], lambda i, r: not i["wrec"]),
                     acc_capital=m(lambda r, i: r["right"], lambda i, r: i["wcap"]), acc_reader_unknown=m(lambda r, i: r["right"], lambda i, r: r["oov"]),
                     acc_when_source_right=m(lambda r, i: r["right"], lambda i, r: r["first"] == i["supp"][0]))
            if its and "wpage" in its[0]: r["page_right"] = m(lambda r, i: i["wpage"][0] <= r["first"] <= i["wpage"][1])
            res[name] = r; print("wiki reading:", name, r, flush=True)
    net.train(); return res
