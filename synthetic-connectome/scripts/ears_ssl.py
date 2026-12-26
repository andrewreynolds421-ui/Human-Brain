"""Stage 141: self-taught ears - learning from speech with no text at all, before learning to spell.

Andrew (26 Dec): do both - more hours of audiobooks (Stage 140) and ears that learn from unlabelled audio. Babies hear
hundreds of hours of speech before they know a single word, and they learn its sound categories from that alone
(Kuhl 2004; statistical learning of phonetic categories, Maye et al. 2002). The auditory cortex keeps predicting the
sound to come and the sound that is masked by noise (phonemic restoration, Warren 1970; Leonard et al. 2016).
Speech models that learn this way first need far less transcribed speech, and their layers match the auditory cortex
best (HuBERT, Hsu et al. 2021; Millet et al. 2022; Li et al. 2023).

Here: the same network as the Stage 138 speller (A1 -> belt -> second layer), but instead of letters it guesses the
SOUND CATEGORY of stretches of speech that are hidden from it (about half of every utterance, in 150 ms spans), from
the speech around them. The categories are found first, without labels, by grouping 30 ms snippets of A1 activity
(k-means, 100 groups). No text is used anywhere in this stage. Afterwards the speller is started from these ears and
taught to spell exactly as in Stage 138 (same speech, same time), so the only difference is the self-teaching.

    python ears_ssl.py cats  --seed 0          (the sound categories)
    python ears_ssl.py train --seed 0          (minutes: SSL_MIN; resumes from its checkpoint)
    then: SPELL_INIT=<ssl_s0.pt> SPELL_NAME=_ssl python ears_spell.py train --seed 0 --libri
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ears as E
import ears_spell as SP

K = int(os.environ.get("SSL_K", 100))          # sound categories
MASK_P, MASK_LEN = 0.08, 5                     # span starts, span length in 30 ms steps: about half of each utterance hidden
SUBSETS = os.environ.get("SSL_SUBSETS", "train-clean-100,train-clean-360").split(",")


def speech(seed):
    """all the speech the ears may hear in this stage: the training stories and the LibriSpeech subsets (text ignored)"""
    names = [s for s in E.stories() if E.split(s) == "train"]
    C = E.load_coch(names); utts = SP.story_utts(names)
    for sub in SUBSETS:
        Cl, ul = SP.libri_utts(sub); C.update(Cl); utts += ul
    return C, [u[:3] + ("",) for u in utts]                                              # the text is thrown away here


def steps(a):
    """A1 activity (B, 128, T) -> 30 ms snippets (B, ceil(T/3), 128): what each step of the network sees"""
    B, N, T = a.shape; L = (T - 1) // SP.SUB + 1
    a = torch.nn.functional.pad(a, (0, L * SP.SUB - T))
    return a.reshape(B, N, L, SP.SUB).mean(-1).transpose(1, 2)


def cats(seed, n=int(os.environ.get("SSL_KM_N", 300000)), iters=25):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    a1n, mu, sd, belt = SP.setup(seed)
    C, utts = speech(seed)
    pick = np.random.permutation(len(utts))[:4000]; X = []
    with torch.no_grad():
        for k in range(0, len(pick), 32):
            part = [utts[i] for i in pick[k:k + 32]]
            x, lens = SP.batch(part, C, mu, sd); s = steps(a1n(x)[..., :x.shape[-1]])
            for i, L in enumerate((lens - 1) // SP.SUB + 1):
                X.append(s[i, :L])
    X = torch.cat(X); X = X[torch.randperm(len(X))[:n]]
    cen = X[torch.randperm(len(X))[:K]].clone()                                         # k-means (Lloyd), plain
    for it in range(iters):
        lab = torch.cdist(X, cen).argmin(1)
        for j in range(K):
            m = lab == j
            cen[j] = X[m].mean(0) if m.any() else X[torch.randint(len(X), (1,))][0]
    lab = torch.cdist(X, cen).argmin(1); use = torch.bincount(lab, minlength=K).float() / len(X)
    print(f"{len(X)} snippets, {K} categories; largest {use.max():.3f}, smallest {use.min():.4f}", flush=True)
    torch.save({"centroids": cen, "share": use}, E.DATA / "models" / f"ssl_cats_s{seed}.pt")


class SelfTaught(torch.nn.Module):
    """the Stage 138 speller's layers, a 'hidden' input for the masked stretches, and a guess of the sound category"""
    def __init__(s, belt=None):
        super().__init__()
        body = SP.Speller(belt)
        s.c1, s.c2, s.g1, s.g2, s.drop = body.c1, body.c2, body.g1, body.g2, body.drop
        s.mask_emb = torch.nn.Parameter(torch.zeros(192)); s.head = torch.nn.Linear(384, K)

    def forward(s, a, hide):                                                             # hide: (B, steps) bool
        h = torch.relu(s.c1(a)); h = torch.relu(s.c2(h)).transpose(1, 2)
        h = torch.where(hide[..., None], s.mask_emb.expand_as(h), h)
        h, _ = s.g1(s.drop(h)); h, _ = s.g2(s.drop(h))
        return s.head(s.drop(h))


def hide_spans(B, L):
    hide = torch.zeros(B, L, dtype=torch.bool)
    st = torch.rand(B, L) < MASK_P
    for d in range(MASK_LEN):
        hide[:, d:] |= st[:, :L - d]
    return hide


def train(seed, minutes=float(os.environ.get("SSL_MIN", 290))):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    a1n, mu, sd, belt = SP.setup(seed)
    cen = torch.load(E.DATA / "models" / f"ssl_cats_s{seed}.pt", weights_only=False)["centroids"]
    C, utts = speech(seed); utts.sort(key=lambda u: u[2] - u[1])
    net = SelfTaught(belt); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    ckp = E.DATA / "models" / f"ssl_s{seed}.pt"; step, hist = 0, []
    if ckp.exists():
        z = torch.load(ckp, weights_only=False); net.load_state_dict(z["state"]); opt.load_state_dict(z["opt"]); step, hist = z["step"], z["hist"]
        print("resumed at step", step, flush=True)
    groups, cur = [], []
    for u in utts:
        if cur and (len(cur) + 1) * (u[2] - u[1]) > 60000:
            groups.append(cur); cur = []
        cur.append(u)
    groups.append(cur)
    print(f"{len(utts)} utterances, {sum(u[2] - u[1] for u in utts) / 360000:.1f} h (no text), {len(groups)} batches a pass", flush=True)
    t0 = time.time(); tot = acc = n = 0
    while time.time() - t0 < minutes * 60:
        g = groups[np.random.randint(len(groups))]
        x, lens = SP.batch(g, C, mu, sd)
        with torch.no_grad():
            a = a1n(x)[..., :x.shape[-1]]; s = steps(a)
            y = torch.cdist(s, cen[None].expand(len(s), -1, -1)).argmin(-1)              # the sound category of each 30 ms
        ol = (lens - 1) // SP.SUB + 1
        logits = net(a, hide := hide_spans(len(g), s.shape[1]))
        L = min(logits.shape[1], s.shape[1]); valid = torch.arange(L)[None] < ol[:, None]
        m = hide[:, :L] & valid
        loss = torch.nn.functional.cross_entropy(logits[:, :L][m], y[:, :L][m])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        step += 1; tot += loss.item(); acc += (logits[:, :L][m].argmax(-1) == y[:, :L][m]).float().mean().item(); n += 1
        if step % int(os.environ.get("SPELL_LOG", 100)) == 0:
            hist.append({"step": step, "loss": tot / n, "hidden_guessed": acc / n, "min": round((time.time() - t0) / 60, 1)}); tot = acc = n = 0
            print(hist[-1], flush=True)
        if step % 500 == 0:
            torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ckp)
    torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ckp)
    E.RES.mkdir(parents=True, exist_ok=True)
    json.dump({"seed": seed, "categories": K, "subsets": SUBSETS, "steps": step, "hist": hist[-50:]}, open(E.RES / f"ssl_s{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    {"cats": cats, "train": train}[a.cmd](a.seed)
