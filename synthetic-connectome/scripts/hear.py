"""Stage 143: VEGA's ears, end to end - raw sound in, VEGA's words out. No transcript and no word timings.

Andrew (27 Dec): "Lets connect the Ears then test." Until now the tests cut the speech into words at the dataset's
own word timings. Here the ears find everything themselves:
  1. pauses: stretches of quiet in the cochlea's output split the sound into utterances (people pause between
     phrases; a stretch counts as quiet when its loudness is near the recording's quietest level for >= 0.2 s)
  2. letters: the Stage 138 speller writes each utterance down (one letter or nothing every 30 ms); the spaces it
     writes are where it hears word edges, and the times of a word's letters say where the word is in the sound
  3. words: for each word found, both routes (Stage 139): whole word (the Stage 136 link to VEGA's word vectors) when
     it is sure, else the spelling looked up among the words VEGA can read

    python hear.py bundle --seed 0               (gathers A1, speller, whole-word link into models/ears_vega_s0.pt)
    python hear.py wav FILE                      (prints what VEGA heard)
In code: E = Ears(path); E.hear_wav(path) or E.hear(cochleagram) -> [[(t0, t1, word), ...], ...] (seconds)
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P)); sys.path.insert(0, str(P.parent))
import ears as E
import ears_spell as SP

GATE = float(os.environ.get("DUAL_BETA", -4))          # Stage 139's choice on the dev stories
QUIET_S, FPS = 0.2, 100


def bundle(seed):
    a1 = torch.load(E.DATA / "models" / f"a1_s{seed}.pt", weights_only=False)
    sp = torch.load(E.DATA / "models" / f"speller_s{seed}{os.environ.get('SPELL_NAME', '_libri')}.pt", weights_only=False)["state"]
    h2 = torch.load(E.DATA / "models" / f"hear2read_s{seed}.pt", weights_only=False)
    n_out = h2["state"]["belt.out.weight"].shape[0]
    out = E.DATA / "models" / f"ears_vega_s{seed}.pt"
    torch.save({"a1": a1["state"], "mu": a1["mu"], "sd": a1["sd"], "speller": sp, "hear2read": h2["state"], "belt_out": n_out,
                "gate": GATE, "about": "VEGA's ears (Stages 135-139): A1, speller (libri2), whole-word link; see scripts/hear.py"}, out)
    print("wrote", out, round(out.stat().st_size / 1e6, 1), "MB")


class Ears:
    def __init__(s, path, M=None):
        import ears_reader as R
        z = torch.load(path, weights_only=False)
        s.a1 = E.a1_net(torch); s.a1.load_state_dict(z["a1"]); s.a1.eval(); s.mu, s.sd = z["mu"], z["sd"]
        s.sp = SP.Speller(); s.sp.load_state_dict(z["speller"]); s.sp.eval()
        belt = E.belt_net(torch, E.N_A1, z["belt_out"]); s.h2 = R.Hear2Read(belt); s.h2.load_state_dict(z["hear2read"]); s.h2.eval()
        s.gate = z.get("gate", GATE)
        s.M = M or R.reader(); allr = R.readable(s.M)
        s.words = [s.M.itos[int(i)] for i in allr]; s.T = R.word_vectors(s.M, allr).detach()

    # 1. pauses
    def utterances(s, C):
        loud = np.log(C.astype(np.float32).sum(1) + 1e-3)
        loud = np.convolve(loud, np.ones(5) / 5, "same")
        lo, hi = np.percentile(loud, 5), np.percentile(loud, 95)
        quiet = loud < lo + 0.25 * (hi - lo)
        cuts, k, n = [], 0, len(quiet)
        while k < n:                                                                     # quiet stretches >= 0.2 s
            if quiet[k]:
                j = k
                while j < n and quiet[j]:
                    j += 1
                if j - k >= QUIET_S * FPS:
                    cuts.append((k, j))
                k = j
            else:
                k += 1
        edges = [0] + [x for a, b in cuts for x in (a, b)] + [n]
        segs = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2) if edges[i + 1] - edges[i] >= 15]
        out = []
        for a, b in segs:                                                                # too long: cut at the quietest point
            stack = [(a, b)]
            while stack:
                a, b = stack.pop()
                if b - a <= SP.MAXU:
                    out.append((a, b)); continue
                m = a + 300 + int(np.argmin(loud[a + 300:b - 300]))
                stack += [(m, b), (a, m)]
        return sorted(out)

    # 2. letters, and where the words are
    def spell(s, C, segs):
        items = [("x", a, b, "") for a, b in segs]
        res = []
        with torch.no_grad():
            for k in range(0, len(items), 32):
                part = items[k:k + 32]; x, lens = SP.batch(part, {"x": C}, s.mu, s.sd)
                lp = s.sp(s.a1(x)[..., :x.shape[-1]])
                for i, L in enumerate((lens - 1) // SP.SUB + 1):
                    path = lp[i, :L].argmax(-1).tolist(); a0 = part[i][1]
                    ws, cur, prev = [], None, 0
                    for t, c in enumerate(path):                                         # CTC: repeats merge, blank (0) separates
                        if c != prev and c != 0:
                            ch = SP.LETTERS[c - 1]
                            if ch == " ":
                                if cur: ws.append(cur); cur = None
                            else:
                                cur = cur or ["", t, t]; cur[0] += ch; cur[2] = t
                        prev = c
                    if cur:
                        ws.append(cur)
                    res.append([(w, a0 + t0 * SP.SUB, a0 + (t1 + 1) * SP.SUB) for w, t0, t1 in ws])
        return res

    # 3. VEGA's words
    def hear(s, C):
        import ears_reader as R
        from rapidfuzz.process import cdist
        from rapidfuzz.distance import Levenshtein
        segs = s.utterances(C); spelled = s.spell(C, segs)
        flat = [(w, max(0, a - E.PAD), min(b + E.PAD, a - E.PAD + E.MAXF)) for u in spelled for w, a, b in u]
        if not flat:
            return []
        picks = []
        with torch.no_grad():
            for k in range(0, len(flat), 256):
                part = flat[k:k + 256]
                H = R.heard_vectors(s.h2, s.a1, [("x", a, b, "") for _, a, b in part], {"x": C}, s.mu, s.sd)
                lp = torch.log_softmax(R.cos_logits(H, s.T, s.h2.scale), 1); mx, wd = lp.max(1)
                D = torch.from_numpy(cdist([w for w, _, _ in part], s.words, scorer=Levenshtein.distance, dtype=np.int32, workers=-1)).float()
                sp_pick = (lp - 1000 * D).argmax(1)
                picks += torch.where(mx >= s.gate, wd, sp_pick).tolist()
        out, k = [], 0
        for u in spelled:
            out.append([(a / FPS, b / FPS, s.words[picks[k + i]]) for i, (w, a, b) in enumerate(u)]); k += len(u)
        return [u for u in out if u]

    def hear_wav(s, path):
        import soundfile as sf
        try:
            from synth.cochlea import cochlea
        except ImportError:                                                              # the VEGA app carries cochlea.py beside this file
            from cochlea import cochlea
        x, fs = sf.read(path, dtype="float32", always_2d=True)
        return s.hear(cochlea(x.mean(1), fs).astype(np.float16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("file", nargs="?"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "bundle":
        bundle(a.seed)
    elif a.cmd == "wav":
        ears = Ears(os.environ.get("EARS_PT", E.DATA / "models" / f"ears_vega_s{a.seed}.pt"))
        for u in ears.hear_wav(a.file):
            print(f"[{u[0][0]:6.1f}s] " + " ".join(w for _, _, w in u))
