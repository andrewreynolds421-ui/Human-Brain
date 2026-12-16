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

REAL QUESTIONS (Stage 129, SQUAD=1): kinds 63-64 from SQuAD v1.1 (Rajpurkar et al. 2016; CC BY-SA 4.0): Wikipedia paragraphs
with questions people wrote about them ("when was ... built"), so the question is worded differently from the page and the
answer cannot be found by matching the question's words alone. Only answers that are ONE word are kept (VEGA copies one word);
the share kept is reported. Numbers are kept as words here ("1874"): the reader's own spelling drops digits, so VEGA had never
read a number. The source (supp[0]) is the sentence that holds the answer, from the answer's position in the paragraph.
  63 squad_one   one paragraph, one question
  64 squad_two   the paragraph and one from another article (same split), in either order; the answer word is not in the other
SQuAD's training set gives the lessons, its development set (other articles) the test. Downloaded at the start of the job to
/tmp and kept in memory: no text is printed or saved, only numbers. WIKI_CLOZE=0 leaves out kinds 61-62 (no dump download).

    WIKI_QA=1 COPY=1 BIG_VOCAB=<grown_vocab_s0.pt> python scripts/hippo_events.py ...     (off: hippo_events is unchanged)
    WIKI_URL=file:///tmp/x.xml.bz2 ...                                                       local test with a made-up dump
"""
import collections, os, resource, sys, time, urllib.request, zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grow_vocab as GV                                                     # noqa: E402  (wiki_articles, split_sents, register)

E = os.environ.get
CLOZE = int(E("WIKI_CLOZE", 1)); SQUAD = int(E("SQUAD", 0))
KINDS = ({61: "wiki_cloze", 62: "wiki_two_pages"} if CLOZE else {}) | ({63: "squad_one", 64: "squad_two"} if SQUAD else {})
SQ_URL = {"train": E("SQUAD_TRAIN_URL", "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"),
          "test": E("SQUAD_TEST_URL", "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json")}
SQ_TRAIN, SQ_TEST = int(E("SQUAD_TRAIN", 10 ** 9)), int(E("SQUAD_NTEST", 2000))   # items per kind (train: all there are)
SQ_MAXS = int(E("SQUAD_MAXS", 60))                                          # longest sentence kept (words)
TOK = __import__("re").compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+")            # the reader's words, and numbers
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


def fetch(url=None, dest=None):
    """the dump (or another file), downloaded once to /tmp (urllib also reads file:// URLs, for local tests)"""
    url, dest = url or URL, dest or DEST
    if os.path.exists(dest) and os.path.getsize(dest) > 0: return dest, 0.0
    os.makedirs(os.path.dirname(dest), exist_ok=True); t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "VEGA-wiki-reading/1.0 (https://github.com/andrewreynolds421-ui/Human-Brain; research)"})
    with urllib.request.urlopen(req) as r, open(dest + ".part", "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b)
    os.replace(dest + ".part", dest)
    return dest, time.time() - t0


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


def squad_paragraph(ctx):
    """[(sentence words, capitals, (start, end) characters)] of one paragraph, split at . ! ? followed by a space"""
    out, a = [], 0
    for m in __import__("re").finditer(r".+?(?:[.!?](?=\s)|$)", ctx, flags=16):     # 16 = re.DOTALL
        seg = m.group(0); b = m.end()
        raw = TOK.findall(seg)
        if raw: out.append(([sys.intern(w.lower()) for w in raw], [w[0].isupper() for w in raw], (m.start(), b)))
    return out


def build_squad(seed=129):
    """kinds 63-64: (out {train, test} x kinds, capital counts, statistics). One-word answers only; numbers kept."""
    import json
    rng = np.random.default_rng(seed); t0 = time.time(); out = {sp: {k: [] for k in (63, 64)} for sp in ("train", "test")}
    cap, low = collections.Counter(), collections.Counter(); st = {}
    want = {"train": SQ_TRAIN, "test": SQ_TEST}
    for sp in ("train", "test"):
        path, dl = fetch(SQ_URL[sp], f"/tmp/vg_squad/{sp}.json"); data = json.load(open(path, encoding="utf-8"))["data"]
        paras, nq, n1, nlong = [], 0, 0, 0
        for art in data:
            for par in art["paragraphs"]:
                P = squad_paragraph(par["context"])
                if not P or sum(len(x[0]) for x in P) > MAXW or max(len(x[0]) for x in P) > SQ_MAXS: nlong += len(par["qas"]); continue
                for ws, cs, _ in P:
                    for k in range(1, len(ws)): (cap if cs[k] else low)[ws[k]] += 1
                S = [x[0] for x in P]; C = [x[1] for x in P]; qs = []
                for qa in par["qas"]:
                    nq += 1; a = qa["answers"][0]; aw = [w.lower() for w in TOK.findall(a["text"])]
                    if len(aw) != 1: continue
                    j = next((k for k, x in enumerate(P) if x[2][0] <= a["answer_start"] < x[2][1]), None)
                    if j is None or aw[0] not in S[j]: continue
                    q = [w.lower() for w in TOK.findall(qa["question"])]
                    if not q: continue
                    n1 += 1; p = S[j].index(aw[0]); others = {w for k, t in enumerate(S) if k != j for w in t}
                    qs.append(dict(sents=S, q=q, ans=(aw[0],), supp=[j], wrec=aw[0] in others, wcap=bool(C[j][p] and p > 0), art=art["title"]))
                if qs: paras.append((S, C, art["title"], qs))
        order = rng.permutation(len(paras)); d = out[sp]
        for i in order:
            for it in paras[i][3]:
                if len(d[63]) < want[sp]: d[63].append({k: v for k, v in it.items() if k != "art"})
        for i in order:                                                            # kind 64: the paragraph and one of another article
            S, C, title, qs = paras[i]
            if len(d[64]) >= want[sp]: break
            it = qs[int(rng.integers(len(qs)))]
            for _ in range(5):
                S2, _, t2, _ = paras[int(rng.integers(len(paras)))]
                if t2 != title and it["ans"][0] not in {w for x in S2 for w in x} and sum(map(len, S)) + sum(map(len, S2)) <= MAXW: break
            else: continue
            first = rng.random() < 0.5; off = 0 if first else len(S2)
            d[64].append(dict({k: v for k, v in it.items() if k != "art"}, sents=S + S2 if first else S2 + S, supp=[it["supp"][0] + off], wpage=(off, off + len(S) - 1)))
        st[f"squad_{sp}"] = dict(questions=nq, one_word_answers=n1, share_one_word=round(n1 / max(1, nq), 3), paragraphs_used=len(paras),
                                 questions_on_too_long_paragraphs=nlong, download_s=round(dl, 1))
        del data
    for sp in out:
        for k in out[sp]:
            its = out[sp][k]
            if its: st[f"{KINDS[k]}_{sp}"] = dict(n=len(its), sentences=round(float(np.mean([len(i["sents"]) for i in its])), 1),
                                                 words=round(float(np.mean([sum(map(len, i["sents"])) for i in its])), 1),
                                                 answer_is_number=round(float(np.mean([i["ans"][0].isdigit() for i in its])), 3),
                                                 answer_recurs=round(float(np.mean([i["wrec"] for i in its])), 3))
    st["squad_build_s"] = round(time.time() - t0, 1)
    return out, cap, low, st


def trim(S, C, maxw):
    """the page cut to at most maxw words (at least 3 sentences), or None"""
    k = len(S)
    while k > 3 and sum(len(s) for s in S[:k]) > maxw: k -= 1
    return (S[:k], C[:k]) if sum(len(s) for s in S[:k]) <= maxw else None


def baselines(its):
    """hand-written yardsticks (NOT VEGA, never trained): the page's most frequent content word not in the question;
    and a string matcher - the sentence sharing most words with the question, and its word the question lacks"""
    fr = mt = src = nr = 0
    for it in its:
        qs = set(it["q"]); c = collections.Counter(w for s in it["sents"] for w in s if w not in STOP and len(w) >= 3 and w not in qs)
        fr += bool(c) and c.most_common(1)[0][0] == it["ans"][0]
        j = max(range(len(it["sents"])), key=lambda k: len(qs & set(it["sents"][k])) - 0.01 * len(it["sents"][k])); src += j == it["supp"][0]
        miss = [w for w in it["sents"][j] if w not in qs]; mt += bool(miss) and miss[0] == it["ans"][0]
        sj = it["sents"][j]; hit = [k for k, w in enumerate(sj) if w in qs and w not in STOP]   # nearest: the content word of that sentence closest to the
        cand = [(min((abs(k - h) for h in hit), default=99), k) for k, w in enumerate(sj) if w not in qs and w not in STOP]   # question's matched words
        nr += bool(cand) and sj[min(cand)[1]] == it["ans"][0]
    n = max(1, len(its))
    return dict(page_most_frequent_word=round(fr / n, 4), matcher_answer=round(mt / n, 4), matcher_nearest=round(nr / n, 4), matcher_source=round(src / n, 4))


def add(tasks, allc, M):
    """hippo_events hook (WIKI_QA=1): kinds 61-62 from real pages; the answer list does not grow (answers are copied)"""
    if not int(E("COPY", 0)): raise ValueError("WIKI_QA needs COPY=1 (answers are copied from the page)")
    clash = set(KINDS) & set(tasks)
    if clash: raise ValueError(f"wiki kinds {sorted(clash)} are already used")
    if CLOZE: out, names, st = (build_topic if TOPIC else build)(int(E("WIKI_SEED", 126)))
    else: out, names, st = {"train": {}, "test": {}}, set(), {}
    if SQUAD:                                                                     # Stage 129: real questions (kinds 63-64)
        so, cap, low, sst = build_squad(int(E("SQUAD_SEED", 129))); st.update(sst)
        for sp in ("train", "test"): out[sp].update(so[sp])
        names = set(names) | {w for w in cap if cap[w] > low[w] and not w.isdigit()}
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
    print("reading kinds:", {k: (len(out["train"][k]), len(out["test"][k])) for k in KINDS}, "(train, test items);",
          {k: v for k, v in st.items() if k in ("articles_read", "pages_used", "download_s", "parse_s", "rss_mb_after", "squad_train", "squad_test", "squad_build_s")},
          f"answers read as {st['test_answers_read_as']}", flush=True)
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
