#!/usr/bin/env python3
"""Stage 119 (VOCAB_GROW): reader 0 learns new words without reading known text any differently.

Reader 0 (Stage 73, `phenomena.Reader`) knows 21,869 words. A word it knows is read as its own row of the word
table (128 numbers) plus learned pieces for its last 1, 2 and 3 letters; a word it does not know is read as the
shared <unk> row plus the pieces of its endings, and it is predicted as <unk>. Its GRU (192 -> 256) and its output
layer were taught next-word prediction on 173 children's and young-adult books.

HOW A WORD IS LEARNED HERE (the reader's own objective, next-word prediction). Each new word gets a row of its
own, starting AT the <unk> row (so before learning it reads exactly as before), and the row is moved to whatever
makes the frozen reader best predict the words that FOLLOW it in real sentences (Simple English Wikipedia,
public-domain books). Nothing else moves: the GRU, the old rows, the ending pieces and the output layer are frozen,
so any sentence made only of known words gives bit-identical outputs (checked: max |difference| over known
sentences and over the memory networks' own data). A small extra output - `split`, which divides the
probability the frozen layer gives to <unk> among the new words, the name class and "still unknown" - lets the
reader also predict the new words (P(word) = P(<unk>) x P(word | <unk>)); known words' probabilities do not change.

NAMES. Rare words that are written with a capital letter almost everywhere (people, places, bands...) do not get a
row each: they share one learned <name> row (plus their own endings, and each keeps its own word id, so the memory
still tells two names apart). Frequent names (pakistan, korea, disney) are frequent words and get their own row.

PROTECTED WORDS. Words of the memory networks' own data (bAbI, ToMi, nested containers, the life / dialog / world
generators) that reader 0 does not know are never grown, so those networks see exactly the inputs they were
trained on. The real-book passages (passage test, haystack filler) are listed apart: with BIG_VOCAB_STRICT=1 the
grown words found in them are read as unknown, as before.

CHECKS (written to vocab_report.json; word lists and numbers only - no article text):
  parity        max |difference| of the reader's outputs (GRU state + read-out) and word vectors, old vs grown,
                on known-only sentences and on the memory networks' data, for the step-by-step and fused reading
  learning      held-out sentences: loss on the words after the new word, read as <unk> (today) vs its row
  relearn       known words treated as new (a shadow row learned from <unk> the same way): how much of the gap
                between reading them as <unk> and their real row is closed, and whether the real word is the row's
                nearest neighbour - a calibration of what a learned row is worth
  coverage      running words and whole sentences known, before and after (and with names read as names)

    python scripts/grow_vocab.py --new 5000 --seed 0                   # GitHub: downloads Simple English Wikipedia
    python scripts/grow_vocab.py --source books --new 300 --max_books 30 --seed 0     # local dry run
Use it: BIG_VOCAB=<path to grown_vocab_s0.pt> python scripts/hippo_events.py ...   (off = unchanged)

Text: Simple English Wikipedia (CC BY-SA 4.0, Wikimedia Foundation) and Project Gutenberg books (public domain).
Only learned numbers and word lists are saved.
"""
import argparse, ast, bz2, collections, glob, gzip, html, json, os, re, sys, time, urllib.request
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
URL = "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2"
UA = "VEGA-reader-vocab/1.0 (https://github.com/andrewreynolds421-ui/Human-Brain; research)"
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")                       # = the reader's [a-z]+('[a-z]+)? on lower-cased text
MARKUP = set("""ref px utc br nbsp noinclude div nowiki includeonly td dd tr th amp wbr ifeq ifexpr elseif args nil var svg jpg jpeg png
gif https http www html htm url mw align valign colspan rowspan bgcolor ffffff edeaff qf ff abbrev shortname boilerplate interwikis
syntaxhighlight infobox cite wikidata wikipedia templates template module parameter parameters default category categories alt thumb
upright frameless sup sub span ndash mdash lt gt quot isbn doi pmid issn oclc ul li ol tbody thead rgb hex lua redirect defaultsort
reflist wikitable sortable cellpadding cellspacing nbs coord dts nts hlist plainlist flagicon""".split())
LINK = re.compile(r"\[\[([^\[\]|]*)(?:\|([^\[\]]*))?\]\]")
CAT = re.compile(r"\[\[\s*[Cc]ategory\s*:\s*([^\]|\n]+)")                    # Stage 127: a page's own category tags (meta=True)
GEN_SCRIPTS = ("life.py", "dialog.py", "world.py", "stage100.py", "hippo_events.py", "hippo_babi.py", "frames.py", "picture_pages.py", "sleep_grammar.py", "phenomena.py")


# ------------------------------------------------------------------------------------------------ the reader
def load_reader(seed=0, vocab=None, weights=None):
    """reader <seed> (Stage 73 'awake' network) built straight from its word list - no corpus needed. The list is
    M.itos in order (data/reader_vocab_s0.txt); the ending tables are rebuilt from it exactly as at training."""
    import phenomena as PH, picture_pages as PP
    vocab = vocab or os.environ.get("VOCAB") or os.path.join(ROOT, "data", f"reader_vocab_s{seed}.txt")
    weights = weights or os.environ.get("READER_PT") or f"/home/claude/models/day_night/year4_cycle/books/awake_s{seed}.pt"
    itos = [w.rstrip("\n") for w in open(vocab, encoding="utf-8")]
    old = PP.ORDER; PP.ORDER = {w: len(itos) - i for i, w in enumerate(itos)}
    try: M = PH.Reader(itos[4:], seed)
    finally: PP.ORDER = old
    assert M.itos == itos, "word list order not reproduced"
    M.m.load_state_dict({k: v for k, v in torch.load(weights).items() if not k.startswith("e.grown.")}); M.m.eval()   # (a Stage 134 reader file also carries the grown table, attached separately)
    for p in M.m.parameters(): p.requires_grad_(False)
    return M


def register(M, words):
    """give words the reader does not know their own ids, as Reader.enc does one at a time (same ending columns),
    in one step (enc's per-word concatenation is quadratic for 10^5 words)"""
    new = [w for w in dict.fromkeys(words) if w not in M.stoi]
    if not new: return
    plain = [w.lstrip("\x01\x02") for w in new]                                              # test forms ("\x01word", "\x02word") get the word's own endings
    cols = torch.tensor([[M.end_idx[k].get(x[-k - 1:], 0) if len(x) > k + 1 else 0 for x in plain] for k in range(3)])
    for w in new: M.stoi[w] = len(M.itos); M.itos.append(w)
    M.m.e.ids = torch.cat([M.m.e.ids, cols], 1)


def enc(M, words):
    return [1] + [M.stoi[w] for w in words] + [2]


class Grown(torch.nn.Module):
    """the new vocabulary: emb row 0 = <name>, row 1 + j = words[j]; split: 0 = still unknown, 1 = a name, 2 + j = words[j]"""
    def __init__(s, words, names, unk_row, d_out=320, prior=None):
        super().__init__()
        s.words, s.names = list(words), list(names); n = len(s.words)
        s.emb = torch.nn.Embedding(1 + n, unk_row.shape[0], sparse=True)
        s.split = torch.nn.Linear(d_out, 2 + n)
        with torch.no_grad():
            s.emb.weight.copy_(unk_row[None].expand(1 + n, -1)); s.split.weight.zero_()
            s.split.bias.copy_(torch.log(torch.as_tensor(prior, dtype=torch.float32).clamp(min=1)) if prior is not None else torch.zeros(2 + n))
        s.register_buffer("unk", unk_row.clone()); s.lut = torch.full((0,), -1, dtype=torch.long); s.on = True; s.meta = {}

    def state(s, keep=None):
        """what is saved: keep = indices of words to keep (drops the relearn shadows)"""
        keep = list(range(len(s.words))) if keep is None else list(keep); kt = torch.tensor(keep, dtype=torch.long)
        return dict(words=[s.words[j] for j in keep], names=s.names, emb=torch.cat([s.emb.weight[:1], s.emb.weight[1 + kt]]).detach().clone(),
                    split_w=torch.cat([s.split.weight[:2], s.split.weight[2 + kt]]).detach().clone(), split_b=torch.cat([s.split.bias[:2], s.split.bias[2 + kt]]).detach().clone(),
                    unk=s.unk.clone(), meta=s.meta)

    @staticmethod
    def load(path):
        z = torch.load(path) if isinstance(path, str) else path
        G = Grown(z["words"], z["names"], z["unk"], z["split_w"].shape[1])
        with torch.no_grad(): G.emb.weight.copy_(z["emb"]); G.split.weight.copy_(z["split_w"]); G.split.bias.copy_(z["split_b"])
        G.meta = z.get("meta", {}); G.passage_words = set(G.meta.get("in_passages", [])) | set(G.meta.get("names_in_passages", []))
        return G


def attach(M, src, strict=False, verbose=True):
    """read with the grown vocabulary. Known words (ids < M.V) and words outside it take exactly the old path (same
    operations, same order): outputs on such text are bit-identical. strict: grown words that occur in the passage
    data are left unknown (the passage test and haystack filler read exactly as before too)."""
    G = src if isinstance(src, Grown) else Grown.load(src)
    e = M.m.e; V0 = M.V; skip = getattr(G, "passage_words", set()) if strict else set()
    names = [w for w in G.names if w not in skip and M.stoi.get(w, V0) >= V0]
    words = [(j, w) for j, w in enumerate(G.words) if w not in skip and M.stoi.get(w, V0) >= V0]
    register(M, names + [w for _, w in words])
    lut = torch.full((len(M.itos),), -1, dtype=torch.long)
    for w in names: lut[M.stoi[w]] = 0
    for j, w in words: lut[M.stoi[w]] = 1 + j
    G.lut = lut; old_fwd = e.forward if "forward" in e.__dict__ else None

    def fwd(x):
        if not G.on: return old_fwd(x)
        n = e.ids.shape[1]
        if G.lut.shape[0] < n: G.lut = torch.cat([G.lut, G.lut.new_full((n - G.lut.shape[0],), -1)])   # unknown words met later
        base = e.base(torch.where(x >= V0, torch.full_like(x, 3), x))
        g = G.lut[x]; hit = g >= 0
        if bool(hit.any()):
            idx = hit.nonzero(as_tuple=True); base = base.index_put(idx, G.emb(g[idx]))
        return base + sum(t(e.ids[k][x]) for k, t in enumerate(e.tabs))
    e.forward = fwd; e.grown = G; M.grown = G; G.old_forward = old_fwd
    if verbose: print(f"VOCAB_GROW: {len(words)} new words, {len(names)} names read as names" + (f" ({len(G.words) - len(words)} passage words left unknown: strict)" if strict else ""), flush=True)
    return G


def fused(M):
    """the frozen reader as one GRU call (no picture: attention always on the null slot), as hippo_events reads"""
    if getattr(M, "_gru", None) is None:
        m = M.m; g = torch.nn.GRU(m.cell.input_size, m.cell.hidden_size, batch_first=True)
        with torch.no_grad():
            g.weight_ih_l0.copy_(m.cell.weight_ih); g.weight_hh_l0.copy_(m.cell.weight_hh); g.bias_ih_l0.copy_(m.cell.bias_ih); g.bias_hh_l0.copy_(m.cell.bias_hh)
        for p in g.parameters(): p.requires_grad_(False)
        M._gru = g
    return M._gru


def read(M, x, drop=0.0):
    """reader outputs (B, T, 320) and word vectors (B, T, 128) for ids x (B, T), BOS first"""
    m = M.m; F = torch.nn.functional; B, T = x.shape; e = m.e(x)
    ed = F.dropout(e, drop, True) if drop else e
    nl = m.null.reshape(1, 1, -1); r = nl.expand(B, T, -1).clone(); r[:, 0] = 0
    h, _ = fused(M)(torch.cat([ed, r], -1)); o = torch.cat([h, nl.expand(B, T, -1)], -1)
    return (F.dropout(o, drop, True) if drop else o), e


def pad(seqs):
    L = max(map(len, seqs)); x = np.zeros((len(seqs), L), np.int64)
    for k, q in enumerate(seqs): x[k, :len(q)] = q
    return torch.from_numpy(x)


# ------------------------------------------------------------------------------------------------ text
def wiki_clean(t):
    """wiki markup -> plain text (the dump's text is XML-escaped: unescape FIRST, or <ref>, &nbsp; and <br> become words)"""
    t = html.unescape(html.unescape(t))
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S); t = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<(math|gallery|timeline|score|syntaxhighlight|source|code|pre)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I); t = re.sub(r"<[^>]+>", " ", t)
    for _ in range(8):                                                                        # nested templates and tables, innermost first
        t2 = re.sub(r"\{\{[^{}]*\}\}", " ", t); t2 = re.sub(r"\{\|[^{}]*?\|\}", " ", t2, flags=re.S)
        if t2 == t: break
        t = t2
    for _ in range(4):                                                                        # [[target|text]] -> text, innermost first (links in captions);
        t2 = LINK.sub(lambda mm: " " if ":" in mm.group(1) else (mm.group(1) if mm.group(2) is None else mm.group(2)), t)   # File:, Category:, en: ... dropped
        if t2 == t: break
        t = t2
    t = re.sub(r"\[\[[^\]]*\]\]", " ", t); t = re.sub(r"\[https?://\S+ ?([^\]]*)\]", r"\1", t); t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"'{2,}", "", t); t = re.sub(r"^[{|!*#:;=].*$", " ", t, flags=re.M)              # leftover table rows, lists, headings
    return t


def split_sents(text, by_line=False):
    """(tokens, capitalised flags) per sentence, as grammar.sentences splits them (paragraphs, then . ! ?); a wiki
    paragraph is one line, a book's paragraphs are separated by blank lines"""
    if not by_line: text = re.sub(r"\[[^\]]*\]", " ", text).replace("\r", "")
    for para in (text.split("\n") if by_line else re.split(r"\n\s*\n", text)):
        para = " ".join(para.split())
        if len(para) < 10 or para.isupper(): continue
        for s in re.split(r"(?<=[.!?])\s+", para):
            raw = WORD.findall(s)
            if len(raw) >= 3: yield [w.lower() for w in raw], [w[0].isupper() for w in raw]


def wiki_articles(path, max_articles=0, meta=False):
    """plain text of each article (namespace 0, no redirects) of a pages-articles .xml.bz2 dump
    (meta, Stage 127: (title, [category names], text) instead - the page's own [[Category:...]] tags, read before cleaning)"""
    n, ns, intext, page, title = 0, None, False, [], ""
    with open(path, "rb") as f:
        dec, buf = bz2.BZ2Decompressor(), ""
        while True:
            chunk = f.read(1 << 20)
            if not chunk: break
            buf += dec.decompress(chunk).decode("utf-8", "ignore")
            if dec.eof and dec.unused_data: rest = dec.unused_data; dec = bz2.BZ2Decompressor(); buf += dec.decompress(rest).decode("utf-8", "ignore")
            *lines, buf = buf.split("\n")
            for ln in lines:
                if not intext:
                    if meta and "<title>" in ln: title = html.unescape(ln.strip()[7:-8])
                    if "<ns>" in ln: ns = ln.strip()[4:-5]
                    elif "<text" in ln:
                        intext, page = True, [ln[ln.find(">") + 1:]]
                        if ln.rstrip().endswith("/>"): intext = False; continue
                else: page.append(ln)
                if intext and "</text>" in page[-1]:
                    intext = False; body = "\n".join(page).replace("</text>", "")
                    if ns != "0" or body.lstrip().lower().startswith("#redirect"): continue
                    n += 1; yield wiki_clean(body) if not meta else (title, [html.unescape(c).strip() for c in CAT.findall(body)], wiki_clean(body))
                    if max_articles and n >= max_articles: return


def book_texts(max_books=0):
    """public-domain books already in the corpora (Project Gutenberg; what reader 0 learned from, plus year 4) - never
    the test, validation or grade-test books (the passage test is cut from those: learning from them would leak)"""
    import grammar as GR, graded_reading as GD
    held = tuple(GR.TEST_BOOKS) + tuple(GR.VAL_BOOKS) + tuple(GD.TEST_READERS) + tuple(GD.TEST_OTHER)
    ds = sorted(d for c in ("books", "books_more", "books_year4") for d in glob.glob(f"/home/claude/corpora/{c}/*") if os.path.isdir(d) and not any(t in os.path.basename(d) for t in held))
    for d in ds[:max_books or None]:
        try: yield GR.book_text(d)
        except Exception: pass


def download(dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 10 ** 8: return dest
    req = urllib.request.Request(URL, headers={"User-Agent": UA}); t0 = time.time()
    with urllib.request.urlopen(req) as r, open(dest + ".part", "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b)
    os.replace(dest + ".part", dest); print("downloaded", round(os.path.getsize(dest) / 2 ** 20), "MB in", round(time.time() - t0), "s", flush=True)
    return dest


def documents(a):
    """each source document (article or book): its sentences"""
    for src in a.source.split(","):
        if src == "wiki":
            for t in wiki_articles(a.dump, a.max_articles): yield split_sents(t, True)
        elif src == "books":
            for t in book_texts(a.max_books): yield split_sents(t, False)


def protected_words(passages=True):
    """every word of the memory networks' own data: bAbI and the other task files, and the string constants (not
    docstrings) of the scripts that generate lives, conversations and worlds. Returns (protected, passage words)."""
    ws = set(); tok = re.compile(r"[a-z]+(?:'[a-z]+)?")
    roots = [ROOT] + ([os.path.join(os.environ["GITHUB_WORKSPACE"], "synthetic-connectome")] if os.environ.get("GITHUB_WORKSPACE") else [])
    files = glob.glob("/home/claude/corpora/babi/**/qa*.txt", recursive=True)
    for r in roots:
        for d in ("tomi", "tomi_names", "chain", "chain_long", "chain_t8"): files += glob.glob(os.path.join(r, "data", d, "**", "*.txt"), recursive=True)
    for f in files: ws |= set(tok.findall(open(f, encoding="utf-8", errors="ignore").read().lower()))
    for name in GEN_SCRIPTS:
        p = os.path.join(HERE, name)
        if not os.path.exists(p): continue
        tree = ast.parse(open(p, encoding="utf-8").read()); docs = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant):
                docs.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs: ws |= set(tok.findall(node.value.lower()))
    pw = set()
    if passages:
        for r in roots:
            p = os.path.join(r, "data", "passages.json.gz")
            if os.path.exists(p): pw |= set(tok.findall(gzip.open(p, "rt", encoding="utf-8").read().lower())); break
    return ws, pw


# ------------------------------------------------------------------------------------------------ learning
def first_new(G, x):
    """per row of x: the position of the first grown / name word (x.shape[1] if none)"""
    g = G.lut[x]; T = x.shape[1]; pos = torch.arange(T).expand_as(x)
    return torch.where(g >= 0, pos, torch.full_like(pos, T)).min(1).values


def losses(M, G, x, drop=0.0, only_after=True):
    """the reader's own objective on a batch: -log P(next word), with P(new word) = P(<unk>) x split(word).
    Returns (old-layer loss summed over positions at or after the first new word, split loss summed, count)"""
    V0 = M.V; o, _ = read(M, x[:, :-1], drop); y = x[:, 1:]; T = y.shape[1]
    keep = y > 0
    if only_after: keep = keep & (torch.arange(T)[None] >= first_new(G, x[:, :-1])[:, None])
    yo = torch.where(y >= V0, torch.full_like(y, 3), y)
    lo = -M.m.o(o[keep], yo[keep]).output.sum() if bool(keep.any()) else o.sum() * 0
    uk = (y >= V0)
    if bool(uk.any()):
        cls = G.lut[y[uk]] + 1; cls = torch.where(cls > 0, cls, torch.zeros_like(cls))
        ls = torch.nn.functional.cross_entropy(G.split(o[uk]), cls, reduction="sum")
    else: ls = o.sum() * 0
    return lo, ls, int(keep.sum())


def train(M, G, data, a, log):
    """learn the new rows (and the split) from their sentences; everything else frozen"""
    opt_r = torch.optim.SparseAdam([G.emb.weight], lr=a.lr); opt_s = torch.optim.Adam(G.split.parameters(), lr=a.lr_split)
    order = np.argsort([len(s) for s in data], kind="stable"); groups = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
    rng = np.random.default_rng(a.seed); t0 = time.time(); cap = float(a.max_norm); step = 0
    for ep in range(a.epochs):
        tot_o = tot_s = n_o = 0
        for gi in rng.permutation(len(groups)):
            x = pad([data[i] for i in groups[gi]]); lo, ls, n = losses(M, G, x, a.drop)
            g = G.lut[x]; u = torch.unique(g[g >= 0])
            reg = a.lam * ((G.emb(u) - G.unk) ** 2).sum() if (a.lam and len(u)) else 0.0
            loss = (lo + ls) / max(1, n) + reg
            opt_r.zero_grad(); opt_s.zero_grad(); loss.backward(); opt_r.step(); opt_s.step(); step += 1
            if cap and len(u):
                with torch.no_grad():
                    w = G.emb.weight[u]; nr = w.norm(dim=1, keepdim=True); G.emb.weight[u] = w * (cap / nr).clamp(max=1.0)
            tot_o += lo.item(); tot_s += ls.item(); n_o += n
            if (time.time() - t0) / 60 > a.max_minutes: break
        for gp in opt_r.param_groups: gp["lr"] *= a.decay
        for gp in opt_s.param_groups: gp["lr"] *= a.decay
        log.append(dict(epoch=ep + 1, steps=step, loss_after_new=round(tot_o / max(1, n_o), 4), split_loss=round(tot_s / max(1, n_o), 4), minutes=round((time.time() - t0) / 60, 1)))
        print(log[-1], flush=True)
        if (time.time() - t0) / 60 > a.max_minutes: print("time limit: stopping", flush=True); break


@torch.no_grad()
def after_nll(M, G, sents, at, horizon=0):
    """mean -log P over the words after position at[i] (the word being judged; predicted words mapped to <unk> as
    the frozen layer sees them): next word only, and up to `horizon` words (0 = rest of sentence)"""
    V0 = M.V; nxt, rest = [], []
    order = np.argsort([len(s) for s in sents], kind="stable")
    for k in range(0, len(order), 128):
        g = order[k:k + 128]; x = pad([sents[i] for i in g]); o, _ = read(M, x[:, :-1]); y = x[:, 1:]
        yo = torch.where(y >= V0, torch.full_like(y, 3), y); keep = y > 0; lp = torch.zeros(y.shape)
        lp[keep] = M.m.o(o[keep], yo[keep]).output
        for r, i in enumerate(g):
            p = at[i] + 1; L = len(sents[i]) - 1; end = L if not horizon else min(L, p + horizon)      # input position p (word) predicts target p
            nxt.append((i, -float(lp[r, p]))); rest.append((i, -float(lp[r, p:end].mean())))
    nxt = np.array([v for _, v in sorted(nxt)]); rest = np.array([v for _, v in sorted(rest)])
    return nxt, rest


@torch.no_grad()
def parity(M, G, sents, label):
    """old vs grown reading of the same sentences: step-by-step network and fused GRU, outputs and word vectors"""
    out = {}; m = M.m
    for path in ("step", "fused"):
        mo = me = 0.0
        for k in range(0, len(sents), 64):
            x = pad(sents[k:k + 64]); res = []
            for on in (False, True):
                G.on = on
                if path == "step":
                    xx, ob, om = x, torch.zeros(x.shape[0], 3, 409), torch.zeros(x.shape[0], 3); o, _ = m(xx, ob, om); e = m.e(xx)
                else: o, e = read(M, x)
                res.append((o, e))
            G.on = True; mask = (x > 0)[..., None]
            mo = max(mo, float(((res[0][0] - res[1][0]).abs() * mask).max())); me = max(me, float(((res[0][1] - res[1][1]).abs() * mask).max()))
        out[path] = dict(max_abs_diff_outputs=mo, max_abs_diff_word_vectors=me)
    out["sentences"] = len(sents); print("parity", label, out, flush=True)
    return out


def nearest(M, G, words, k=6):
    """the old words whose rows are closest (cosine) to each learned row"""
    B = M.m.e.base.weight[4:M.V]; Bn = B / B.norm(dim=1, keepdim=True); out = {}
    for w in words:
        if w not in G.words: continue
        r = G.emb.weight[1 + G.words.index(w)].detach(); s = Bn @ (r / r.norm())
        out[w] = [M.itos[4 + int(i)] for i in s.topk(k).indices]
    return out


# ------------------------------------------------------------------------------------------------ the job
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--source", default="wiki")
    ap.add_argument("--dump", default="/tmp/vg_dump/simplewiki-latest-pages-articles.xml.bz2"); ap.add_argument("--max_articles", type=int, default=0); ap.add_argument("--max_books", type=int, default=0)
    ap.add_argument("--new", type=int, default=5000, help="new words with a row of their own (most frequent unknown words)")
    ap.add_argument("--min_count", type=int, default=20); ap.add_argument("--min_docs", type=int, default=3)
    ap.add_argument("--per_word", type=int, default=48, help="training sentences per new word (at most)"); ap.add_argument("--heldout", type=int, default=2)
    ap.add_argument("--names", type=int, default=50000, help="size of the name list read with the shared <name> row (0 = off)"); ap.add_argument("--name_sents", type=int, default=20000)
    ap.add_argument("--name_cap", type=float, default=0.9); ap.add_argument("--relearn", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-2); ap.add_argument("--lr_split", type=float, default=3e-3)
    ap.add_argument("--decay", type=float, default=0.7); ap.add_argument("--lam", type=float, default=0.0); ap.add_argument("--drop", type=float, default=0.0); ap.add_argument("--max_norm", type=float, default=14.0)
    ap.add_argument("--max_len", type=int, default=40); ap.add_argument("--known_share", type=float, default=0.75); ap.add_argument("--max_minutes", type=float, default=240)
    ap.add_argument("--no_protect", action="store_true")
    a = ap.parse_args(); t_start = time.time()
    torch.manual_seed(a.seed); torch.set_num_threads(int(os.environ.get("THREADS", "1")))
    out_dir = os.environ.get("EV_OUT", "/tmp/grow_vocab"); os.makedirs(out_dir, exist_ok=True)
    rep = dict(stage="119 VOCAB_GROW", seed=a.seed, args=vars(a)); M = load_reader(a.seed); V0 = M.V; known = set(M.itos[4:])
    if "wiki" in a.source.split(","):
        os.makedirs(os.path.dirname(a.dump), exist_ok=True)
        if not os.path.exists(a.dump): download(a.dump)
    prot, pw = (set(), set()) if a.no_protect else protected_words()
    prot -= known; rep["protected_unknown_words"] = len(prot)

    # ---- pass 1: counts (word, documents, capitalised when not sentence-initial)
    t0 = time.time(); cnt, docs, ni, cap = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(); n_doc = n_sent = 0
    for doc in documents(a):
        n_doc += 1; seen = set()
        for toks, caps in doc:
            n_sent += 1; cnt.update(toks); seen.update(toks)
            for w, c in zip(toks[1:], caps[1:]):
                if w not in known: ni[w] += 1; cap[w] += c
        docs.update(seen)
        if n_doc % 50000 == 0: print("pass 1:", n_doc, "documents", round(time.time() - t0), "s", flush=True)
    tot = sum(cnt.values()); kn = sum(c for w, c in cnt.items() if w in known); mk = sum(c for w, c in cnt.items() if w in MARKUP and w not in known)
    is_name = lambda w: ni[w] >= 3 and cap[w] >= a.name_cap * ni[w]
    cand = [w for w, c in cnt.most_common() if w not in known and w not in MARKUP and w not in prot and len(w) >= 2 and c >= a.min_count and docs[w] >= a.min_docs]
    words = cand[:a.new]; wset = set(words)
    names = [w for w, c in cnt.most_common() if w not in known and w not in wset and w not in prot and w not in MARKUP and len(w) >= 2 and is_name(w)][:a.names]; nset = set(names)
    # relearn control: known words of middle frequency (5+ letters: their shadow has the same three endings)
    rl_pool = [w for w in M.itos[2000:V0] if len(w) >= 5 and "'" not in w and cnt[w] >= a.per_word + a.heldout and w not in prot]
    rl = [rl_pool[i] for i in sorted(np.random.default_rng(a.seed + 7).choice(len(rl_pool), min(a.relearn, len(rl_pool)), replace=False))] if rl_pool and a.relearn else []
    print(f"pass 1: {n_doc} documents, {n_sent} sentences, {tot} words, {round(time.time() - t0)} s; known {kn / tot:.4f}; {len(cand)} candidates, {len(words)} new words, {len(names)} names, {len(rl)} relearn", flush=True)
    rep["pass1"] = dict(documents=n_doc, sentences=n_sent, running_words=tot, markup_words=mk, minutes=round((time.time() - t0) / 60, 1))
    rep["coverage_running_words"] = dict(old=round(kn / tot, 4), grown=round((kn + sum(cnt[w] for w in words)) / tot, 4),
                                         grown_plus_names=round((kn + sum(cnt[w] for w in words) + sum(cnt[w] for w in names)) / tot, 4))
    rep["new_words_needed_for"] = {}
    acc = kn
    for i, w in enumerate(cand, 1):
        acc += cnt[w]
        for p in (90, 95, 98):
            if str(p) not in rep["new_words_needed_for"] and acc / tot >= p / 100: rep["new_words_needed_for"][str(p)] = i
    rep["new_words_names_share"] = round(sum(is_name(w) for w in words) / max(1, len(words)), 4)

    # ---- pass 2: sentences for each new word, name sentences, relearn sentences (reservoir samples), sentence coverage
    t0 = time.time(); K = a.per_word + a.heldout; rng = np.random.default_rng(a.seed + 1)
    targets = wset | set(rl); res, seen_n = collections.defaultdict(list), collections.Counter(); nres, n_nm = [], 0; sc = collections.Counter(); pool = []
    ok_words = known | wset | nset
    for doc in documents(a):
        for toks, _ in doc:
            sc["all"] += 1; unk = [w for w in toks if w not in known]
            sc["old"] += not unk; sc["grown"] += all(w in wset for w in unk); sc["grown_names"] += all(w in wset or w in nset for w in unk)
            if len(toks) > a.max_len or sum(w in ok_words for w in toks) < a.known_share * len(toks): continue
            hit = targets.intersection(toks); hn = nset.intersection(toks)
            if not hit and not hn: continue
            si = None; toks = [sys.intern(w) for w in toks]
            for w in hit:
                seen_n[w] += 1
                if len(res[w]) < K: si = si if si is not None else (pool.append(toks) or len(pool) - 1); res[w].append(si)
                else:
                    j = int(rng.integers(seen_n[w]))
                    if j < K: si = si if si is not None else (pool.append(toks) or len(pool) - 1); res[w][j] = si
            if hn and not hit:
                n_nm += 1
                if len(nres) < a.name_sents: nres.append(len(pool)); pool.append(toks)
                else:
                    j = int(rng.integers(n_nm))
                    if j < a.name_sents: nres[j] = len(pool); pool.append(toks)
    rep["coverage_sentences_all_known"] = {k: round(sc[k] / max(1, sc["all"]), 4) for k in ("old", "grown", "grown_names")}
    print("pass 2:", round(time.time() - t0), "s; sentences", sc["all"], rep["coverage_sentences_all_known"], flush=True)
    rep["pass2_minutes"] = round((time.time() - t0) / 60, 1)

    # ---- held-out sentences (never trained on, for any word), training set
    held = {}
    for w in list(words) + rl:
        ids = res.get(w, [])
        if len(ids) > a.heldout + 1:
            held[w] = list(ids[-a.heldout:])
    hset = {i for h in held.values() for i in h}
    train_ids = sorted({i for w in list(words) + rl for i in res.get(w, []) if i not in hset} | {i for i in nres if i not in hset})
    shadow = {w: "\x01" + w for w in rl}                                                       # a known word read as if new
    def shadowed(toks): return [shadow.get(w, w) for w in toks]
    # ---- the grown reader
    allw = words + [shadow[w] for w in rl]
    prior = np.ones(2 + len(allw)); prior[0] = 1 + sum(1 for i in train_ids for w in pool[i] if w not in known and w not in wset and w not in nset)
    prior[1] = 1 + sum(1 for i in train_ids for w in pool[i] if w in nset)
    widx = {w: j for j, w in enumerate(allw)}
    for i in train_ids:
        for w in shadowed(pool[i]):
            if w in widx: prior[2 + widx[w]] += 1
    G = Grown(allw, names, M.m.e.base.weight[3].detach(), prior=prior); attach(M, G)
    vocab_extra = {w for i in train_ids + sorted(hset) for w in pool[i] if w not in M.stoi} | {"\x02" + w for w in held}
    register(M, sorted(vocab_extra)); G.lut = torch.cat([G.lut, G.lut.new_full((len(M.itos) - G.lut.shape[0],), -1)])
    data = [np.array(enc(M, shadowed(pool[i])), np.int64) for i in train_ids]
    rep["training"] = dict(sentences=len(data), words=int(sum(len(s) - 2 for s in data)), new_words_with_sentences=sum(1 for w in words if res.get(w)),
                           median_sentences_per_word=float(np.median([len(res.get(w, [])) for w in words])) if words else 0, name_sentences=len(nres), log=[])
    print("training:", {k: v for k, v in rep["training"].items() if k != "log"}, flush=True)

    # ---- parity before learning moves anything (rows start at <unk>: even new words read as before) and after
    kn_s = [enc(M, pool[i]) for i in range(len(pool)) if all(w in known for w in pool[i])][:1000]
    if len(kn_s) < 200:
        kn_s += [enc(M, t) for text in book_texts(3) for t, _ in split_sents(text) if all(w in known for w in t) and len(t) <= a.max_len][:1000 - len(kn_s)]
    train(M, G, data, a, rep["training"]["log"])

    # ---- checks
    rep["parity_known_sentences"] = parity(M, G, kn_s, "known sentences")
    mem = []
    for f in sorted(glob.glob("/home/claude/corpora/babi/**/qa*_test.txt", recursive=True))[:20]:
        for ln in open(f, encoding="utf-8", errors="ignore").read().lower().splitlines()[:60]:
            t = re.findall(r"[a-z]+(?:'[a-z]+)?", ln.split("\t")[0])
            if t: mem.append(t)
    try:
        import life as LF
        for sd in range(3):
            L = LF.live(seed=sd)
            for ep in L["episodes"]: mem += [list(x) for x in ep["sents"]]
            mem += [list(q["q"]) for q in L["questions"] if isinstance(q, dict) and "q" in q]
    except Exception as ex: print("life sample skipped:", ex, flush=True)
    for r in [ROOT] + ([os.path.join(os.environ["GITHUB_WORKSPACE"], "synthetic-connectome")] if os.environ.get("GITHUB_WORKSPACE") else []):
        for f in sorted(glob.glob(os.path.join(r, "data", "tomi", "en", "*test.txt")))[:1]:
            for ln in open(f).read().lower().splitlines()[:300]:
                t = re.findall(r"[a-z]+(?:'[a-z]+)?", ln.split("\t")[0])
                if t: mem.append(t)
    mem = [t for t in mem if t]
    if mem:
        register(M, [w for t in mem for w in t]); rep["parity_memory_data"] = parity(M, G, [enc(M, t) for t in mem], "memory networks' data")
        rep["parity_memory_data"]["grown_words_in_it"] = sorted({w for t in mem for w in t if G.lut[M.stoi[w]] >= 0})
    # learning: held-out sentences, the word read as <unk> (today: "\x02" + word = an unknown word with the same endings) vs learned
    def judge(ws, learned_form, unk_form, true_form=None):
        S_l, S_u, S_t, at = [], [], [], []
        for w in ws:
            for i in held.get(w, []):
                t = pool[i]; p = t.index(w); base_t = shadowed(t)
                S_l.append(enc(M, base_t[:p] + [learned_form(w)] + base_t[p + 1:])); S_u.append(enc(M, base_t[:p] + [unk_form(w)] + base_t[p + 1:]))
                if true_form: S_t.append(enc(M, base_t[:p] + [w] + base_t[p + 1:]))
                at.append(p)
        if not at: return {}
        r = {}; nl, rl_ = after_nll(M, G, S_l, at); nu, ru = after_nll(M, G, S_u, at)
        r.update(sentences=len(at), next_word_nll_unknown=round(float(nu.mean()), 4), next_word_nll_learned=round(float(nl.mean()), 4),
                 rest_nll_unknown=round(float(ru.mean()), 4), rest_nll_learned=round(float(rl_.mean()), 4), share_sentences_better=round(float(np.mean(rl_ < ru)), 4))
        if true_form:
            nt, rt = after_nll(M, G, S_t, at)
            r.update(next_word_nll_true=round(float(nt.mean()), 4), rest_nll_true=round(float(rt.mean()), 4),
                     gap_closed_next=round(float((nu.mean() - nl.mean()) / max(1e-9, nu.mean() - nt.mean())), 4), gap_closed_rest=round(float((ru.mean() - rl_.mean()) / max(1e-9, ru.mean() - rt.mean())), 4))
        return r
    rep["learning_new_words"] = judge(words, lambda w: w, lambda w: "\x02" + w)
    print("learning (held out)", rep["learning_new_words"], flush=True)
    if rl:
        rep["relearn_known_words"] = judge(rl, lambda w: shadow[w], lambda w: "\x02" + w, true_form=True)
        Bn = M.m.e.base.weight[4:V0] / M.m.e.base.weight[4:V0].norm(dim=1, keepdim=True); ranks, coss = [], []
        for w in rl:
            r_ = G.emb.weight[1 + widx[shadow[w]]].detach(); s = Bn @ (r_ / r_.norm()); j = M.stoi[w] - 4
            ranks.append(int((s > s[j]).sum()) + 1); coss.append(float(s[j]))
        rep["relearn_known_words"].update(words=len(rl), cos_to_true_row_median=round(float(np.median(coss)), 4), true_word_rank_median=float(np.median(ranks)),
                                          true_word_top10_share=round(float(np.mean(np.array(ranks) <= 10)), 4), cos_unk_to_true_median=round(float(np.median((Bn @ (G.unk / G.unk.norm()))[[M.stoi[w] - 4 for w in rl]].numpy())), 4))
        print("relearn (known words treated as new)", rep["relearn_known_words"], flush=True)
    show = [w for w in ["album", "census", "politician", "television", "computer", "hockey", "football", "pakistan", "korea", "chemical", "university", "species", "election", "movie", "video", "radio"] if w in wset] + words[:12]
    rep["nearest_old_words"] = nearest(M, G, list(dict.fromkeys(show))[:24])
    rep["first_new_words"] = words[:200]; rep["name_examples"] = names[:50]
    G.meta = dict(seed=a.seed, source=a.source, reader_vocab=V0, in_passages=sorted(set(words) & pw), names_in_passages=sorted(set(names) & pw),
                  coverage=rep["coverage_running_words"])
    rep["grown_words_in_passages"] = len(G.meta["in_passages"]); rep["names_in_passages"] = len(G.meta["names_in_passages"])
    keep = [j for j, w in enumerate(allw) if not w.startswith("\x01")]
    path = os.path.join(out_dir, f"grown_vocab_s{a.seed}.pt"); torch.save(G.state(keep), path)
    # the saved file read back into a fresh reader 0 must read known text identically and new words as trained
    M2 = load_reader(a.seed); G2 = attach(M2, path, verbose=False)
    rep["parity_reloaded"] = parity(M2, G2, kn_s[:200], "reloaded file")                       # known words: ids < V0, the same in both readers
    hs = [pool[i] for w in words for i in held.get(w, [])][:300]; register(M2, [w for t in hs for w in t]); d = 0.0
    with torch.no_grad():
        for k in range(0, len(hs), 64):
            o1, _ = read(M, pad([enc(M, t) for t in hs[k:k + 64]])); o2, _ = read(M2, pad([enc(M2, t) for t in hs[k:k + 64]])); d = max(d, float((o1 - o2).abs().max()))
    rep["reloaded_vs_trained_max_diff_on_new_word_sentences"] = d; print("reloaded file reads new words as trained: max diff", d, flush=True)
    rep["minutes"] = round((time.time() - t_start) / 60, 1); rep["file"] = os.path.basename(path); rep["file_mb"] = round(os.path.getsize(path) / 2 ** 20, 1)
    json.dump(rep, open(os.path.join(out_dir, "vocab_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("first_new_words", "name_examples", "args")})[:4000], flush=True)


if __name__ == "__main__":
    main()
