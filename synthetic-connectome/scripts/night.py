"""Stage 132: nights - the hippocampus replays the day into the reader (NIGHT=words | all).

Andrew's goal for VEGA: learn and grow on its own. Until now VEGA's reader (the language cortex: reader 0, Stage 73,
grown by Stage 119's 5,000 Wikipedia words) is FROZEN while the memory networks train: what VEGA reads by day lands in
the hippocampus (the events of each page) and in the memory networks' weights, never in the cortex. In the brain the
hippocampus learns fast and the cortex slowly, and in sleep the hippocampus replays the day's events to the cortex,
interleaved with older memories, so that the cortex takes the knowledge over without overwriting what it knew
(complementary learning systems: McClelland, McNaughton & O'Reilly 1995; replay in sleep: Wilson & McNaughton 1994;
new words become words of the mental lexicon only after a night: Dumay & Gaskell 2007; what was tagged as important by
day is replayed more: Rasch & Born 2013). Stages 69-71 showed the same for VEGA's old reader: replaying a day alone
overwrote older knowledge; replaying old and new together kept it.

THE DAY. Every lesson's story (a page, a SQuAD paragraph, a bAbI story) is recorded with whether VEGA answered it right
(the hippocampal record of the day). Wrong answers are TAGGED and replayed NIGHT_TAG times as often (ASSUMED 3).

THE NIGHT (every NIGHT_EVERY training steps, a "day"; ASSUMED 2,500 steps = 40,000 questions):
  1 new words   words the reader does not know (read as <unk>) that VEGA met in NIGHT_MIN_SEEN (3) or more of the day's
                sentences get a row of their own in the grown word table, starting AT <unk> (so they read exactly as
                before until the night teaches them). At most NIGHT_NEW_MAX (400) a night, the most often met first.
  2 replay      NIGHT_SENTS (12,000) sentences, half from the day (tagged ones more often), half older memory: sentences of
                the books the reader grew up on (Project Gutenberg, minus the test books) and of earlier days, shuffled
                together, and the reader is taught its own objective on them (next word; a new word as P(<unk>) x
                split(word), as Stage 119) for NIGHT_EPOCHS (1) passes.
                NIGHT=words  only the grown word table learns (the rows of new / grown words and the split). Text made of
                             known words reads BIT-IDENTICALLY after the night, so bAbI and VEGA's other skills see
                             exactly the inputs they were trained on; only what VEGA read about changes.
                NIGHT=all    the same, and the reader's GRU and output layer learn too, at NIGHT_LR (1e-4, ASSUMED: a
                             tenth of the memory networks' rate - the cortex learns slowly), each weight pulled back
                             toward its value at the start of the run by NIGHT_ANCHOR (0). The memory networks' inputs
                             then change: they adapt to the changed cortex by day.
  3 check       before and after: the reader's next-word loss on held-out pages (test pages: never read by day, never
                replayed - does it generalise?), on held-out book sentences (does it forget?) and on the day's own
                sentences; and VEGA's answers on a fixed held-out quiz. If the quiz drops by more than NIGHT_GUARD
                (0.05, ASSUMED) the night is undone (a bad night: the record says so).
After a night the reader's copies (the fused GRU the memory networks read through, cached answer vectors) are refreshed.

Numbers only are written (the night log goes into the run's JSON); no text. Off unless NIGHT is set: earlier stages
reproduce exactly.
"""
import collections, glob, os, re, sys, time

import numpy as np
import torch

E = os.environ.get
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grow_vocab as GV  # noqa: E402

F = torch.nn.functional


class Night:
    def __init__(self, M, parts, quiz_items=None, judge=None, held_pages=(), refresh=None, seed=0):
        if parts not in ("words", "all"): raise SystemExit(f"NIGHT={parts}: words or all")
        self.M, self.parts, self.judge, self.refresh = M, parts, judge, refresh
        self.G = getattr(M, "grown", None)
        if self.G is None: raise SystemExit("NIGHT needs the grown reader (BIG_VOCAB=...): new words go into its word table")
        self.every = int(E("NIGHT_EVERY", 2500)); self.n_sent = int(E("NIGHT_SENTS", 12000)); self.tag = float(E("NIGHT_TAG", 3))
        self.min_seen = int(E("NIGHT_MIN_SEEN", 3)); self.new_max = int(E("NIGHT_NEW_MAX", 400)); self.epochs = int(E("NIGHT_EPOCHS", 1))
        self.lr = float(E("NIGHT_LR", 1e-4)); self.lr_words = float(E("NIGHT_LR_WORDS", 1e-2)); self.lr_split = float(E("NIGHT_LR_SPLIT", 3e-3))
        self.anchor = float(E("NIGHT_ANCHOR", 0)); self.guard = float(E("NIGHT_GUARD", 0.05)); self.bs = int(E("NIGHT_BS", 64))
        self.max_min = float(E("NIGHT_MAX_MIN", 8)); self.max_norm = float(E("NIGHT_MAX_NORM", 14.0))
        self.rng = np.random.default_rng(1320 + seed)
        self.quiz = list(quiz_items or [])
        self.day = []; self.seen = set(); self.past = []; self.n_past = int(E("NIGHT_PAST", 30000))
        self.books = None; self.books_held = None
        self.held_pages = self._sample([s for it in held_pages for s in it["sents"]], int(E("NIGHT_NHELD", 400)))
        self.w0 = {k: v.detach().clone() for k, v in self._cortex_params().items()} if parts == "all" else {}
        self.log = dict(stage="132 nights: the hippocampus replays the day into the reader", parts=parts, every_steps=self.every,
                        sentences_per_night=self.n_sent, tag=self.tag, lr=self.lr if parts == "all" else None, lr_words=self.lr_words,
                        anchor=self.anchor, guard=self.guard, nights=[])

    # -- the day ------------------------------------------------------------------------------------------------------------------
    def saw(self, items, right):
        for it, r in zip(items, right):
            s = it.get("sents")
            if s: self.day.append((s, not bool(r)))

    def due(self, step): return step > 0 and step % self.every == 0

    # -- the reader, as the night trains it -----------------------------------------------------------------------------------------
    def _cortex_params(self):
        m = self.M.m; return {**{"cell." + k: v for k, v in m.cell.named_parameters()}, **{"o." + k: v for k, v in m.o.named_parameters()}}

    def _ids(self, s):
        st = self.M.stoi; return [1] + [st.get(w, 3) for w in s] + [2]

    def _read(self, x, gru):
        m = self.M.m; B, T = x.shape; e = m.e(x)
        nl = m.null.reshape(1, 1, -1); r = nl.expand(B, T, -1).clone(); r[:, 0] = 0
        h, _ = gru(torch.cat([e, r], -1)); return torch.cat([h, nl.expand(B, T, -1)], -1)

    def _loss(self, x, gru):
        """the reader's next-word loss, summed, and the number of words (Stage 119's objective: P(new) = P(<unk>) x split)"""
        G, V0 = self.G, self.M.V; o = self._read(x[:, :-1], gru); y = x[:, 1:]; keep = y > 0
        yo = torch.where(y >= V0, torch.full_like(y, 3), y)
        lo = -self.M.m.o(o[keep], yo[keep]).output.sum()
        uk = keep & (y >= V0)
        if bool(uk.any()):
            n = G.lut.shape[0]; yy = y[uk].clamp(max=n - 1)
            cls = G.lut[yy] + 1; cls = torch.where(cls > 0, cls, torch.zeros_like(cls))
            lo = lo + F.cross_entropy(G.split(o[uk]), cls, reduction="sum")
        return lo, int(keep.sum())

    def _gru(self, train):
        m = self.M.m; g = torch.nn.GRU(m.cell.input_size, m.cell.hidden_size, batch_first=True)
        with torch.no_grad():
            g.weight_ih_l0.copy_(m.cell.weight_ih); g.weight_hh_l0.copy_(m.cell.weight_hh); g.bias_ih_l0.copy_(m.cell.bias_ih); g.bias_hh_l0.copy_(m.cell.bias_hh)
        for p in g.parameters(): p.requires_grad_(train)
        return g

    @torch.no_grad()
    def nll(self, sents, gru=None):
        if not sents: return None
        gru = gru or self._gru(False); tot = n = 0
        order = np.argsort([len(s) for s in sents], kind="stable")
        for k in range(0, len(order), 128):
            x = GV.pad([self._ids(sents[i]) for i in order[k:k + 128]]); lo, c = self._loss(x, gru); tot += float(lo); n += c
        return round(tot / max(1, n), 4)

    # -- older memory ------------------------------------------------------------------------------------------------------------
    def _sample(self, xs, n):
        if len(xs) <= n: return list(xs)
        return [xs[i] for i in self.rng.choice(len(xs), n, replace=False)]

    def _load_books(self):
        if self.books is not None: return
        t0 = time.time(); out = []; cap = int(E("NIGHT_BOOK_SENTS", 60000))
        for text in GV.book_texts(int(E("NIGHT_MAX_BOOKS", 0))):
            for ws, _ in GV.split_sents(text):
                if 3 <= len(ws) <= 40: out.append(ws)
        out = self._sample(out, cap + 400); self.books_held, self.books = out[:400], out[400:]
        GV.register(self.M, sorted({w for s in out for w in s}))                               # ids for words the reader does not know (read as <unk>)
        self._grow_lut()
        print(f"night: {len(self.books)} book sentences as older memory ({time.time() - t0:.0f} s)", flush=True)

    def _grow_lut(self):
        G = self.G; n = len(self.M.itos)
        if G.lut.shape[0] < n: G.lut = torch.cat([G.lut, G.lut.new_full((n - G.lut.shape[0],), -1)])

    # -- 1 new words -------------------------------------------------------------------------------------------------------------
    def _new_words(self, day_sents):
        G, V0 = self.G, self.M.V; self._grow_lut(); cnt = collections.Counter()
        for s in day_sents:
            for w in set(s):
                i = self.M.stoi.get(w)
                if i is not None and i >= V0 and int(G.lut[i]) < 0 and len(w) >= 3 and w.isalpha(): cnt[i] += 1
        new = [i for i, c in cnt.most_common(self.new_max) if c >= self.min_seen]
        if not new: return 0
        n0 = len(G.words); k = len(new)
        emb = torch.nn.Embedding(1 + n0 + k, G.emb.weight.shape[1], sparse=True)
        split = torch.nn.Linear(G.split.in_features, 2 + n0 + k)
        with torch.no_grad():
            emb.weight[:1 + n0] = G.emb.weight; emb.weight[1 + n0:] = G.unk                       # a new word reads exactly as <unk> until it is learned
            # the new words take their share of "still unknown" (how often each was met today, among all still-unknown words
            # met today) with the same weights as that class: every probability the reader gives stays EXACTLY as before
            # (Stage 132 first runs: a free prior here raised the loss on unseen pages before every night)
            tot = float(sum(cnt.values())); f = min(0.99, sum(cnt[i] for i in new) / max(1.0, tot)); c = torch.tensor([float(cnt[i]) for i in new])
            split.weight[:2 + n0] = G.split.weight; split.weight[2 + n0:] = G.split.weight[0]
            split.bias[:2 + n0] = G.split.bias; split.bias[0] = G.split.bias[0] + float(np.log(1 - f))
            split.bias[2 + n0:] = G.split.bias[0] + torch.log(f * c / c.sum())
        G.emb, G.split = emb, split
        for j, i in enumerate(new): G.words.append(self.M.itos[i]); G.lut[i] = 1 + n0 + j
        return k

    # -- the night ---------------------------------------------------------------------------------------------------------------
    def _snapshot(self):
        G, m = self.G, self.M.m
        return dict(emb=G.emb.weight.detach().clone(), split=G.split.state_dict(), words=list(G.words), lut=G.lut.clone(),
                    cell={k: v.clone() for k, v in m.cell.state_dict().items()}, o={k: v.clone() for k, v in m.o.state_dict().items()})

    def _restore(self, z):
        G, m = self.G, self.M.m; n = z["emb"].shape[0]
        G.emb = torch.nn.Embedding(n, z["emb"].shape[1], sparse=True); G.split = torch.nn.Linear(z["split"]["weight"].shape[1], z["split"]["weight"].shape[0])
        with torch.no_grad(): G.emb.weight.copy_(z["emb"])
        G.split.load_state_dict(z["split"]); G.words = list(z["words"]); G.lut = z["lut"].clone(); self._grow_lut()
        m.cell.load_state_dict(z["cell"]); m.o.load_state_dict(z["o"])
        for p in list(m.cell.parameters()) + list(m.o.parameters()): p.requires_grad_(False)

    def _quiz(self):
        if not self.quiz or self.judge is None: return None
        return round(float(np.mean(self.judge(self.quiz))), 4)

    def _done(self):
        self.M._gru = None                                                                       # grow_vocab's fused copy
        if self.refresh: self.refresh()

    def sleep(self, step):
        t0 = time.time(); self._load_books(); self._grow_lut()
        day = {}
        for s, wrong in self.day:                                                                # one entry per story; tagged if ever wrong today
            k = id(s); day[k] = (s, day.get(k, (s, False))[1] or wrong)
        stories = list(day.values()); self.day = []
        sents, wts = [], []
        for s, wrong in stories:
            for x in s:
                if 3 <= len(x) <= 60: sents.append(x); wts.append(self.tag if wrong else 1.0)
        if not sents: return None
        rec = dict(step=step, stories=len(stories), tagged=int(sum(w for _, w in stories)), day_sentences=len(sents))
        snap = self._snapshot()
        GV.register(self.M, sorted({w for s in sents for w in s})); self._grow_lut()            # (words never given an id yet: read as <unk>)
        rec["new_words"] = self._new_words(sents)
        p = np.array(wts) / sum(wts); nd = self.n_sent // 2
        today = [sents[i] for i in self.rng.choice(len(sents), nd, p=p)]
        old_pool_n = self.n_sent - nd; n_past = min(len(self.past), old_pool_n // 2)
        old = self._sample(self.books, old_pool_n - n_past) + self._sample(self.past, n_past)
        probe_today = self._sample(sorted({id(s): s for s in today}.values(), key=len), 300)
        gru0 = self._gru(False)
        rec["before"] = dict(pages=self.nll(self.held_pages, gru0), books=self.nll(self.books_held, gru0), today=self.nll(probe_today, gru0), quiz=self._quiz())
        # -- replay: the day and older memory, shuffled together
        G, m = self.G, self.M.m; train_all = self.parts == "all"; gru = self._gru(train_all)
        opt_w = torch.optim.SparseAdam([G.emb.weight], lr=self.lr_words); opt_s = torch.optim.Adam(G.split.parameters(), lr=self.lr_split)
        G.emb.weight.requires_grad_(True)
        cort = []
        if train_all:
            for q in m.o.parameters(): q.requires_grad_(True)
            cort = list(gru.parameters()) + list(m.o.parameters()); opt_c = torch.optim.Adam(cort, lr=self.lr)
            w0 = [self.w0["cell.weight_ih"], self.w0["cell.weight_hh"], self.w0["cell.bias_ih"], self.w0["cell.bias_hh"]] + [self.w0["o." + k] for k, _ in m.o.named_parameters()]
        data = today + old; seen_rows = set(); steps = tot = n_tot = 0
        for ep in range(self.epochs):
            order = self.rng.permutation(len(data))
            for k in range(0, len(order), self.bs):
                x = GV.pad([self._ids(data[i]) for i in order[k:k + self.bs]]); lo, c = self._loss(x, gru); loss = lo / max(1, c)
                if train_all and self.anchor: loss = loss + self.anchor * sum(((a - b) ** 2).sum() for a, b in zip(cort, w0))
                opt_w.zero_grad(); opt_s.zero_grad()
                if train_all: opt_c.zero_grad()
                loss.backward()
                if G.emb.weight.grad is not None: opt_w.step()
                opt_s.step()
                if train_all: torch.nn.utils.clip_grad_norm_(cort, 1.0); opt_c.step()
                g = G.lut[x.clamp(max=G.lut.shape[0] - 1)]; u = torch.unique(g[g >= 1])
                if self.max_norm and len(u):                                                    # (as Stage 119: rows kept at a sensible length)
                    with torch.no_grad(): w = G.emb.weight[u]; nr = w.norm(dim=1, keepdim=True); G.emb.weight[u] = w * (self.max_norm / nr).clamp(max=1.0)
                seen_rows.update(u.tolist()); steps += 1; tot += float(lo.detach()); n_tot += c
                if (time.time() - t0) / 60 > self.max_min: break
        G.emb.weight.requires_grad_(False)
        for q in m.o.parameters(): q.requires_grad_(False)
        if train_all:
            with torch.no_grad():
                m.cell.weight_ih.copy_(gru.weight_ih_l0); m.cell.weight_hh.copy_(gru.weight_hh_l0); m.cell.bias_ih.copy_(gru.bias_ih_l0); m.cell.bias_hh.copy_(gru.bias_hh_l0)
        self._done()
        gru1 = self._gru(False)
        rec.update(replayed=min(len(data) * self.epochs, steps * self.bs), steps=steps, train_loss=round(tot / max(1, n_tot), 4),
                   rows_taught=len(seen_rows), grown_words=len(G.words))
        rec["after"] = dict(pages=self.nll(self.held_pages, gru1), books=self.nll(self.books_held, gru1), today=self.nll(probe_today, gru1), quiz=self._quiz())
        b, a = rec["before"]["quiz"], rec["after"]["quiz"]
        if b is not None and a is not None and a < b - self.guard:                               # a bad night: undo it
            self._restore(snap); self._done(); rec["undone"] = True
        self.past.extend(self._sample(sents, max(1, self.n_past // 8)))
        if len(self.past) > self.n_past: self.past = self._sample(self.past, self.n_past)
        rec["minutes"] = round((time.time() - t0) / 60, 2); self.log["nights"].append(rec)
        print("night", len(self.log["nights"]), {k: v for k, v in rec.items() if k not in ("step",)}, flush=True)
        return rec

    # -- checkpoints -------------------------------------------------------------------------------------------------------------
    def state(self):
        return dict(reader=self._snapshot(), log=self.log)

    def load(self, z):
        self._restore(z["reader"]); self.log = z.get("log", self.log); self._done()


def save_reader(M, path):
    """the reader as the nights left it (grown table + GRU + output layer): enough to read again exactly as VEGA does now"""
    G, m = M.grown, M.m
    torch.save(dict(emb=G.emb.weight.detach().clone(), split=G.split.state_dict(), words=list(G.words), names=list(G.names), unk=G.unk.clone(),
                    lut_words={M.itos[i]: int(G.lut[i]) for i in torch.nonzero(G.lut >= 0).flatten().tolist() if i < len(M.itos)},
                    cell=m.cell.state_dict(), o=m.o.state_dict()), path)


def load_reader(M, path):
    """read again as the nights left the reader (save_reader's file)"""
    z = torch.load(path, weights_only=False); G, m = M.grown, M.m
    GV.register(M, sorted(z["lut_words"])); n = len(M.itos)
    G.emb = torch.nn.Embedding(z["emb"].shape[0], z["emb"].shape[1], sparse=True); G.split = torch.nn.Linear(z["split"]["weight"].shape[1], z["split"]["weight"].shape[0])
    with torch.no_grad(): G.emb.weight.copy_(z["emb"])
    G.split.load_state_dict(z["split"]); G.words = list(z["words"]); G.lut = torch.full((n,), -1, dtype=torch.long)
    for w, v in z["lut_words"].items(): G.lut[M.stoi[w]] = v
    m.cell.load_state_dict(z["cell"]); m.o.load_state_dict(z["o"]); M._gru = None
    for p in list(m.cell.parameters()) + list(m.o.parameters()) + list(G.parameters()): p.requires_grad_(False)
    print("reader as the nights left it:", path, len(G.words), "grown words", flush=True)
