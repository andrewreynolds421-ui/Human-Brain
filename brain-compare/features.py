"""Word-by-word features for the LeBel et al. 2023 story-listening fMRI set (OpenNeuro ds003020), Lanczos-downsampled
to fMRI volumes with the same timing convention as the dataset's own encoding code (simulated TRs of 2.0 s, sound at
10 s, word time = middle of the word, 3-lobe Lanczos filter). Re-implemented here (no downloaded code is run).

Feature sets:
  awake_h          VEGA's reader (language cortex GRU, 256 units) after reading the last 20 words, as hippo_events reads
  awake_emb        VEGA's input word vector (128): the word alone, no context
  awake_surprisal  how surprised VEGA's reader is by each word (-log p of its first piece)
  random_h/_emb    the same reader shape with random, never-trained weights (does training matter?)
  night_words_h / night_all_h   the reader as Stage 132's sleep nights left it
  eng1000          English1000, the dataset authors' own word-meaning features (a published reference point)
  wordrate / phonerate         how many words / speech sounds per volume (sound-level baseline)
"""
import json, os, re, sys
import numpy as np, torch

LEBEL = "/home/claude/dl/lebel"; OUT = "/home/claude/bfeat"; os.makedirs(OUT, exist_ok=True)
VEGA = "/home/claude/vega"
sys.path.insert(0, f"{VEGA}/code")
os.environ["VOCAB"] = f"{VEGA}/reader_vocab_s0.txt"; os.environ["READER_PT"] = f"{VEGA}/reader_s0.pt"
import grow_vocab as GV
torch.set_num_threads(4); W = int(os.environ.get("CTX", 20))
BAD = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp", ""}

resp = json.load(open(f"{LEBEL}/respdict.json")); stories = sorted(resp)


def tier(path, name):
    """(start, end, text) of one interval tier of a Praat ooTextFile TextGrid"""
    txt = open(path, encoding="utf-8", errors="replace").read()
    if txt.startswith('"Praat chronological'):                                          # 3 of the 84 stories use this layout
        k = {"phone": "1", "word": "2"}[name]
        return [(float(a), float(b), c) for t, a, b, c in re.findall(r'^(\d+) ([\d.]+) ([\d.]+)\s*\n"(.*?)"', txt, re.M) if t == k]
    if "item [" not in txt:                                                             # Praat's short layout (one value a line)
        v = [x.strip() for x in txt.splitlines() if x.strip()][6:]; out = {}
        i = 1
        while i < len(v):
            nm = v[i].strip('"'); n = int(v[i + 3]); rows = v[i + 4:i + 4 + 3 * n]
            out[nm] = [(float(rows[j]), float(rows[j + 1]), rows[j + 2][1:-1]) for j in range(0, 3 * n, 3)]
            i += 4 + 3 * n + 1
        return out[name]
    parts = re.split(r'\n\s*item \[\d+\]:', txt)
    for p in parts:
        if re.search(r'name = "%s"' % name, p):
            return [(float(a), float(b), c) for a, b, c in re.findall(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*?)"', p)][0:]
    raise KeyError(name)


def timing(st):
    n = resp[st] - 5; tr = 2.0
    return (np.arange(n) * tr - 10.0) + tr / 2.0                                        # volume times relative to sound onset


WORDS, WT, PT, TRT = {}, {}, {}, {}
for st in stories:
    g = f"{LEBEL}/tg/{st}.TextGrid"
    w = [(a, b, c) for a, b, c in tier(g, "word") if c.lower().strip("{}").strip() not in BAD]
    ph = [(a, b, c) for a, b, c in tier(g, "phone") if c.strip().lower() not in BAD]
    WORDS[st] = [c.lower() for _, _, c in w]; WT[st] = np.array([(a + b) / 2 for a, b, _ in w])
    PT[st] = np.array([(a + b) / 2 for a, b, _ in ph]); TRT[st] = timing(st)


def lanczos(data, old, new, window=3):
    cutoff = 1 / np.mean(np.diff(new)); t = (new[:, None] - old[None, :]) * cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        s = window * np.sin(np.pi * t) * np.sin(np.pi * t / window) / (np.pi ** 2 * t ** 2)
    s[t == 0] = 1.0; s[np.abs(t) > window] = 0.0
    return s @ data


def toks(w):
    w = w.lower().replace("’", "'"); w = re.sub(r"[^a-z']", "", w).strip("'")
    if not w: return []
    if w.endswith("'s") and w[:-2]: return [w[:-2], "s"]                                # VEGA's lessons: "anna's" -> "anna s"
    return [w]


def reader(kind):
    M = GV.load_reader(0); GV.attach(M, f"{VEGA}/grown_vocab_s0.pt", verbose=False)
    if kind.startswith("night_"):                                                       # = night.load_reader (Stage 132)
        z = torch.load(f"{VEGA}/night/n132_{kind[6:]}.pt", weights_only=False); G, m = M.grown, M.m
        GV.register(M, sorted(z["lut_words"])); n = len(M.itos)
        G.emb = torch.nn.Embedding(z["emb"].shape[0], z["emb"].shape[1], sparse=True)
        with torch.no_grad(): G.emb.weight.copy_(z["emb"])
        G.words = list(z["words"]); G.lut = torch.full((n,), -1, dtype=torch.long)
        for w, v in z["lut_words"].items(): G.lut[M.stoi[w]] = v
        m.cell.load_state_dict(z["cell"]); m.o.load_state_dict(z["o"]); M._gru = None
    if kind == "long":                                                                  # Stage 134: a reader trained on passages
        M.m.load_state_dict(torch.load(os.environ["LONG_PT"])); M._gru = None
    if kind == "random":                                                                # same shape, never trained (seeded)
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in list(M.m.cell.parameters()) + list(M.m.e.parameters()) + [M.grown.emb.weight]:
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) / 16)                 # PyTorch's own GRU range, 1/sqrt(256)
        M._gru = None
    return M


def known(M, t):
    i = M.stoi.get(t)
    if i is None: return False
    return i < M.V or (i < len(M.grown.lut) and int(M.grown.lut[i]) >= 0)


def vega(kind):
    M = reader(kind); feats, surpr, cover = {}, {}, [0, 0]
    for st in stories:
        ws = WORDS[st]; per = []
        for w in ws:
            t = toks(w); GV.register(M, t); per.append([M.stoi[x] for x in t])
            cover[0] += sum(known(M, x) for x in t); cover[1] += len(t)
        seqs, ends = [], []
        for i in range(len(ws)):
            s = [1]
            for j in range(max(0, i - W), i + 1): s += per[j]
            seqs.append(s); ends.append(len(s) - 1)
        H = np.zeros((len(ws), 256), np.float32); E = np.zeros((len(ws), 128), np.float32); S = np.zeros(len(ws), np.float32)
        for k in range(0, len(seqs), 512):
            x = GV.pad(seqs[k:k + 512]); B = x.shape[0]; ar = torch.arange(B)
            with torch.no_grad():
                o, e = GV.read(M, x)
                te = torch.tensor(ends[k:k + B])
                H[k:k + B] = o[ar, te, :256].numpy(); E[k:k + B] = e[ar, te].numpy()
                t0 = torch.tensor([ends[k + r] - len(per[k + r]) for r in range(B)])  # state just before the word
                tgt = torch.tensor([per[k + r][0] if per[k + r] else 3 for r in range(B)])
                tgt = torch.where(tgt >= M.V, torch.full_like(tgt, 3), tgt)               # new words are predicted as <unk>
                S[k:k + B] = -M.m.o.log_prob(o[ar, t0])[ar, tgt].numpy()
        feats[st] = (H, E); surpr[st] = S
    print(f"{kind}: {cover[0]}/{cover[1]} word pieces known to VEGA ({100 * cover[0] / cover[1]:.1f} %)", flush=True)
    return feats, surpr


def save(name, vecs, times=WT):
    out = {st: lanczos(vecs[st], times[st], TRT[st]).astype(np.float32) for st in stories}
    np.savez(f"{OUT}/{name}.npz", **out); print("saved", name, out[stories[0]].shape, flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:] or ["low", "eng1000", "awake", "random", "night_words", "night_all"]:
        if k == "low":
            save("wordrate", {st: np.ones((len(WORDS[st]), 1)) for st in stories})
            save("phonerate", {st: np.ones((len(PT[st]), 1)) for st in stories}, PT)
        elif k == "eng1000":
            import h5py
            f = h5py.File(f"{LEBEL}/english1000sm.hf5", "r"); D = f["data"][:].T.astype(np.float32)
            V = {w.decode(): i for i, w in enumerate(f["vocab"][:])}
            hit = sum(w in V for st in stories for w in WORDS[st]); tot = sum(len(WORDS[st]) for st in stories)
            print(f"eng1000: {hit}/{tot} words covered", flush=True)
            save("eng1000", {st: np.stack([D[V[w]] if w in V else np.zeros(D.shape[1], np.float32) for w in WORDS[st]]) for st in stories})
        else:
            F, S = vega(k); sfx = os.environ.get("SFX", ""); save(f"{k}_h{sfx}", {st: F[st][0] for st in stories})
            if sfx: continue
            if k in ("awake", "random"): save(f"{k}_emb", {st: F[st][1] for st in stories})
            if k != "random": save(f"{k}_surprisal", {st: S[st][:, None] for st in stories})
