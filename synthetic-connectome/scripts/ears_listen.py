"""Stage 137: VEGA answers questions about a story it HEARD.

The 12 held-out stories of Stage 135 (storytellers VEGA never heard) are cut into utterances at pauses of 0.25 s or more
(speech has no full stops). Questions are made exactly as VEGA's reading test makes them from Wikipedia pages
(wiki_qa.py, kind 61 "wiki_cloze"): a run of 5-20 utterances is the story; one of its utterances, with one content word
replaced by "what", is the question; VEGA must find where it was said and copy the missing word.

The same network answers - the app's reading network (Stage 130, s130_random), unchanged - under three conditions:
  text     the story as the transcript (reading)
  heard    the story as VEGA's ears heard it: each word is the reader word its ears chose (Stage 136, nearest of all
           26,865 readable words), so a misheard word is told as the wrong word
  other    the transcript of a different part of the story (control: what the question alone gives)
The question itself is given as text in every condition (told a story aloud, then asked in writing).

Blanks are only words VEGA can read (so text and heard compete on the same words).

    python ears_listen.py --seed 0        (needs /home/claude/vega: the app's data folder, and Stage 136's hear2read)
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import ears as E
import ears_reader as R
import wiki_qa as WQ

VEGA = R.VEGA
GAP = 0.25


def utterances(st):
    out, cur, last = [], [], None
    for a, b, w in E.words_of(st):
        if cur and (a - last > GAP or len(cur) >= WQ.MAXS):
            out.append(cur); cur = []
        cur.append((a, b, w)); last = b
    if cur:
        out.append(cur)
    return out


def heard_words(seed, M, net, a1n, mu, sd, st, us):
    C = E.load_coch([st])
    items = [(st, int(a * 100) - E.PAD, min(int(b * 100) + E.PAD, int(a * 100) - E.PAD + E.MAXF), w) for u in us for a, b, w in u]
    H = R.heard_vectors(net, a1n, items, C, mu, sd)
    allr = R.readable(M); T = R.word_vectors(M, allr)
    pick = R.cos_logits(H, T, 1.0).argmax(1)
    ws = [M.itos[int(allr[k])] for k in pick]
    out, k = [], 0
    for u in us:
        out.append(ws[k:k + len(u)]); k += len(u)
    return out


def worker():
    env = dict(os.environ)
    p = subprocess.Popen([sys.executable, f"{VEGA}/code/vega_chat.py", "--worker", "reading", "--data", VEGA], cwd=f"{VEGA}/code",
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("worker ended")
        if line.startswith("@@VEGA ") and json.loads(line[7:]).get("ready"):
            return p


def ask(p, sents, q):
    p.stdin.write(json.dumps(dict(id=1, sents=sents, q=q)) + "\n"); p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if line.startswith("@@VEGA "):
            return json.loads(line[7:])


def main(seed, per_story=int(os.environ.get("LISTEN_Q", 60))):
    torch.set_num_threads(4); rng = np.random.default_rng(137 + seed)
    M, data, vocab, cnt, a1n, mu, sd, belt = R.setup(seed)
    HEAR = os.environ.get("HEAR", "vector")                                             # vector (Stage 136) | spell (Stage 138)
    if HEAR == "spell":                                                                 # each word: spelled by the ears, looked up
        import ears_spell as SP
        net = SP.Speller(); net.load_state_dict(torch.load(os.environ["SPELLER"], weights_only=False)["state"])
        lex = SP.Lexicon([M.itos[int(i)] for i in R.readable(M)])
    if HEAR in ("vector", "dual"):
        ck = torch.load(E.DATA / "models" / f"hear2read_s{seed}.pt", weights_only=False)
        hnet = R.Hear2Read(belt); hnet.load_state_dict(ck["state"]); hnet.eval()
        net = hnet
    if HEAR == "dual":                                                                  # Stage 139: both routes, weight from the dual test
        import ears_spell as SP
        snet = SP.Speller(); snet.load_state_dict(torch.load(os.environ["SPELLER"], weights_only=False)["state"])
        allr = R.readable(M); words = [M.itos[int(i)] for i in allr]; T = R.word_vectors(M, allr); beta = float(os.environ["DUAL_BETA"])
    if HEAR == "raw":                                                                   # Stage 143: raw sound, no timings at all
        import hear as HR
        ears = HR.Ears(os.environ["EARS_PT"], M)
    import vega_chat as VC
    sp = lambda w: VC.words(w)                                                          # VEGA's spelling of a heard word
    readable = lambda w: R.tok(M, w) is not None
    qs, werr = [], []
    for st in E.TEST:
        us = utterances(st)
        if HEAR == "spell":
            C = E.load_coch([st]); its = [(st, max(int(a * 100) - E.PAD, 0), int(b * 100) + E.PAD, w) for u in us for a, b, w in u]
            ws = [lex.nearest(x.replace(" ", "")) for x in SP.spell_words(net, a1n, mu, sd, its, C)]; hw, k = [], 0
            for u in us:
                hw.append(ws[k:k + len(u)]); k += len(u)
        elif HEAR == "raw":
            raw = ears.hear(E.load_coch([st])[st])
            import ears_spell as SP
            tw = [w for u in us for _, _, w in u]; rw = [w for u in raw for _, _, w in u]
            werr.append((SP.edit(rw, tw), len(tw), len(rw)))
            def span(a, n):                                                              # what was heard while these utterances were said
                t0, t1 = us[a][0][0] - 0.1, us[a + n - 1][-1][1] + 0.1
                return [[w for x, y, w in u if t0 <= (x + y) / 2 <= t1] for u in raw if any(t0 <= (x + y) / 2 <= t1 for x, y, _ in u)] or [["nothing"]]
            hw = None
        elif HEAR == "dual":
            C = E.load_coch([st]); its = [(st, max(int(a * 100) - E.PAD, 0), min(int(b * 100) + E.PAD, int(a * 100) - E.PAD + E.MAXF), w) for u in us for a, b, w in u]
            ws = [words[i] for i in SP.dual_pick(hnet, snet, a1n, mu, sd, its, C, words, T, [beta])[0]]; hw, k = [], 0
            for u in us:
                hw.append(ws[k:k + len(u)]); k += len(u)
        else:
            hw = heard_words(seed, M, net, a1n, mu, sd, st, us)
        text = [[w for _, _, w in u] for u in us]
        made = 0; tries = 0
        while made < per_story and tries < per_story * 20:
            tries += 1
            n = int(rng.integers(WQ.S_LO, WQ.S_HI + 1)); a = int(rng.integers(0, max(1, len(us) - n)))
            S = text[a:a + n]
            if sum(map(len, S)) > WQ.MAXW or len(S) < WQ.S_LO:
                continue
            c = WQ.cloze(S, [[False] * len(s) for s in S], rng)
            if c is None or not readable(S[c[0]][c[1]]):
                continue
            j, p_, rec = c
            b = int(rng.integers(0, max(1, len(us) - n)))
            while abs(b - a) < n and len(us) > 3 * n:
                b = int(rng.integers(0, len(us) - n))
            if HEAR == "raw":
                H = span(a, n); hr_ = any(S[j][p_] == w for u in H for w in u)
            else:
                H = hw[a:a + n]; hr_ = hw[a + j][p_] == S[j][p_]
            qs.append(dict(story=st, text=S, heard=H, other=text[b:b + n], j=j, p=p_, ans=S[j][p_], rec=bool(rec),
                           q=S[j][:p_] + [WQ.BLANK] + S[j][p_ + 1:], heard_right=hr_))
            made += 1
    print(f"{len(qs)} questions from {len(E.TEST)} held-out stories", flush=True)
    w = worker(); res = {k: [] for k in ("text", "heard", "other")}; src = {k: [] for k in res}; t0 = time.time()
    for i, it in enumerate(qs):
        q = [x for t in it["q"] for x in sp(t)]
        for cond in res:
            sents = [[x for t in s for x in sp(t)] for s in it[cond]]
            r = ask(w, sents, q)
            res[cond].append(r.get("answer") == " ".join(sp(it["ans"])))
            src[cond].append(r.get("source") == it["j"])
        if i % 100 == 0:
            print(i, {k: round(float(np.mean(v)), 3) for k, v in res.items()}, f"{time.time() - t0:.0f} s", flush=True)
    w.stdin.close(); w.wait()
    hr = np.array([it["heard_right"] for it in qs]); hv = np.array(res["heard"])
    out = {"config": {"seed": seed, "hear": HEAR, "questions": len(qs), "stories": E.TEST, "gap_s": GAP, "network": "reading (s130_random)", "dual_beta": os.environ.get("DUAL_BETA")},
           "right": {k: float(np.mean(v)) for k, v in res.items()},
           "found_the_sentence": {k: float(np.mean(v)) for k, v in src.items()},
           "heard": {"answer_word_heard_right": float(hr.mean()),
                     "right_when_answer_word_heard_right": float(hv[hr].mean()) if hr.any() else None,
                     "right_when_answer_word_misheard": float(hv[~hr].mean()) if (~hr).any() else None,
                     "words_heard_right_in_stories": None if HEAR == "raw" else float(np.mean([a == b for it in qs for s, h in zip(it["text"], it["heard"]) for a, b in zip(s, h)])),
                     "note": "raw: answer word heard anywhere in the span; found_the_sentence is not meaningful (heard sentences differ)" if HEAR == "raw" else None},
           "raw_word_error_rate": (sum(e for e, _, _ in werr) / sum(n for _, n, _ in werr)) if werr else None,
           "raw_words_heard_per_word_said": (sum(r for _, _, r in werr) / sum(n for _, n, _ in werr)) if werr else None,
           "reference": "VEGA's own reading test on unseen Wikipedia pages (wiki cloze): about 0.56-0.68 (battery)"}
    E.RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(E.RES / f"listen{'' if HEAR == 'vector' else '_' + HEAR}_s{seed}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    main(a.seed)
