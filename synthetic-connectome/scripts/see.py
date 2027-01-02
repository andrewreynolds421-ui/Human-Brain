"""Stage 144: VEGA's eyes, joined to VEGA - a photo in, the words VEGA sees out, and questions about the photo.

Andrew (27 Dec): "Then lets connect the eyes and test." The Stage 142 eyes (COCO, words through VEGA's own reader)
score every word they were taught (4,176) for a photo. What VEGA "sees" is the words that stand out most for this
photo: each word's score minus its usual score over many photos (so words said of every photo, like "a" or "of",
do not crowd out the things in it; MODEL: surprise - what is unusual in a scene draws attention, Itti & Baldi 2009).

Test (picture questions): for a held-out photo, one of its descriptions (written by people) with the name of an object
in the photo replaced by "what" - VEGA's reading network (as in the app) must fill it in from:
  seen    the words VEGA's eyes saw in the photo (top 8)
  text    the photo's other 4 descriptions (what VEGA could answer if it read about the photo instead)
  other   the words VEGA's eyes saw in a different photo (chance level of the test)

    python see.py bundle --seed 0           (eyes + links + usual scores -> eyes_vega_s0.pt)
    python see.py test   --seed 0           (picture questions, needs VEGA: env VEGA)
    python see.py look FILE                 (prints what VEGA sees)
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import eyes_coco as EC

TOP = int(os.environ.get("SEE_TOP", 8))


def bundle(seed):
    z = torch.load(EC.DATA / f"eyes_ground_s{seed}.pt", weights_only=False)
    import ears_reader as R
    M = R.reader(); Wv = R.word_vectors(M, z["vocab"]).detach()
    eyes, links = EC.Eyes(), EC.Links(); eyes.load_state_dict(z["eyes"]); links.load_state_dict(z["links"]); eyes.eval(); links.eval()
    X, _ = EC.load("train"); idx = np.random.default_rng(seed).choice(len(X), min(3000, len(X)), replace=False)
    with torch.no_grad():
        f = torch.cat([eyes(EC.crops(X, idx[k:k + 256], None, train=False)) for k in range(0, len(idx), 256)])
        base = links.naming(f, Wv).mean(0)
    out = EC.DATA / f"eyes_vega_s{seed}.pt"
    torch.save({"eyes": z["eyes"], "links": z["links"], "vocab": z["vocab"], "base": base, "top": TOP,
                "about": "VEGA's eyes (Stage 142, COCO, words via VEGA's reader); see scripts/see.py"}, out)
    print("wrote", out, round(out.stat().st_size / 1e6, 1), "MB")


class Sight:
    def __init__(s, path, M=None):
        import ears_reader as R
        z = torch.load(path, weights_only=False)
        s.eyes, s.links = EC.Eyes(), EC.Links(); s.eyes.load_state_dict(z["eyes"]); s.links.load_state_dict(z["links"])
        s.eyes.eval(); s.links.eval(); s.base = z["base"]; s.top = z.get("top", TOP)
        s.M = M or R.reader(); s.vocab = z["vocab"]; s.Wv = R.word_vectors(s.M, s.vocab).detach()
        s.names = [s.M.itos[int(i)] for i in s.vocab]

    def scores(s, views):                                                                # views: uint8 (B, 96, 96, 3)
        with torch.no_grad():
            return s.links.naming(s.eyes(views), s.Wv) - s.base

    def see(s, views, k=None):
        sc = s.scores(views); k = k or s.top
        return [[s.names[int(j)] for j in row] for row in sc.topk(k, 1).indices]

    def see_file(s, path, k=None):
        from PIL import Image
        im = Image.open(path).convert("RGB"); w, h = im.size; r = EC.S / min(w, h)
        im = im.resize((max(EC.S, round(w * r)), max(EC.S, round(h * r))), Image.BICUBIC); w, h = im.size
        l, t = (w - EC.SEE) // 2, (h - EC.SEE) // 2
        v = torch.from_numpy(np.asarray(im.crop((l, t, l + EC.SEE, t + EC.SEE))).copy())[None]
        return s.see(v, k)[0]


def test(seed, n=int(os.environ.get("SEE_Q", 1000))):
    import ears_reader as R, ears_listen as L
    sys.path.insert(0, f"{R.VEGA}/code"); import vega_chat as VC
    M = R.reader(); sight = Sight(EC.DATA / f"eyes_vega_s{seed}.pt", M)
    X, meta = EC.load("val"); rng = np.random.default_rng(144 + seed)
    with torch.no_grad():
        seen = []
        for k in range(0, len(X), 256):
            seen += sight.see(EC.crops(X, range(k, min(k + 256, len(X))), None, train=False))
    kinds = {k: EC.KIND_WORD.get(k, k) for k in meta["kinds"]}
    named = [np.mean([kinds[o] in seen[i] for o in meta["objects"][i]]) for i in range(len(X)) if meta["objects"][i]]
    qs = []
    for i in rng.permutation(len(X)):
        caps = [VC.words(c) for c in meta["captions"][i]]
        objs = {kinds[o] for o in meta["objects"][i]}
        hits = [(j, p) for j, c in enumerate(caps) for p, w in enumerate(c) if w in objs and R.tok(M, w) is not None]
        if not hits:
            continue
        j, p = hits[rng.integers(len(hits))]; c = caps[j]
        o = (i + 1 + rng.integers(len(X) - 1)) % len(X)
        qs.append(dict(img=int(i), ans=c[p], q=c[:p] + ["what"] + c[p + 1:], text=[x for jj, x in enumerate(caps) if jj != j],
                       seen=[seen[i]], other=[seen[o]], seen_has=c[p] in seen[i]))
        if len(qs) >= n:
            break
    w = L.worker(); res = {k: [] for k in ("seen", "text", "other")}
    for it in qs:
        for cond in res:
            res[cond].append(L.ask(w, it[cond], it["q"]).get("answer") == it["ans"])
    w.stdin.close(); w.wait()
    sh = np.array([it["seen_has"] for it in qs]); sv = np.array(res["seen"])
    out = {"config": {"seed": seed, "questions": len(qs), "top_words_seen": sight.top, "photos": len(X), "network": "reading (s130_random)"},
           "right": {k: float(np.mean(v)) for k, v in res.items()},
           "answer_among_words_seen": float(sh.mean()),
           "right_when_answer_seen": float(sv[sh].mean()) if sh.any() else None,
           "objects_in_photo_named_in_top_words": float(np.mean(named)),
           "examples": [dict(q=" ".join(it["q"]), ans=it["ans"], seen=" ".join(it["seen"][0])) for it in qs[:12]]}
    EC.RES.mkdir(parents=True, exist_ok=True); json.dump(out, open(EC.RES / f"see_s{seed}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("file", nargs="?"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "bundle":
        bundle(a.seed)
    elif a.cmd == "test":
        test(a.seed)
    elif a.cmd == "look":
        print(" ".join(Sight(os.environ.get("EYES_PT", EC.DATA / f"eyes_vega_s{a.seed}.pt")).see_file(a.file)))
