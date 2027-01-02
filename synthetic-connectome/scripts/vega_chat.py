"""Stage 128b: talk to VEGA - the worker behind the VEGA app (scripts/vega_app.py).

One worker runs one of VEGA's trained networks exactly as hippo_events.py built and trained it (same code, same switches),
on the computer's processor. Nothing is borrowed: every answer and every word VEGA says comes from its own reader, memory
and speech networks. The app sends what VEGA has been told and a question; the worker answers with:
  answer   the answer word(s) - picked from the answers it learned, or copied from what it was told
  said     the sentence its speech network (Broca's role) forms
  sure     how likely that answer is, by its own networks
  told     its familiarity check: how sure it is that it was told anything about this (the "know" check)
  source   the sentence its first thought landed on

    python scripts/vega_chat.py --worker conversation --data DIR     # one worker (JSON lines on stdin / stdout)
    python scripts/vega_chat.py --export conversation --data DIR     # (build step) write that network's answer list

The networks and the switches each was trained with are in DIR/nets.json (see NETS below for what goes in it).
"""
import json, os, re, sys

import numpy as np

TAG = "@@VEGA "                                    # the worker's replies; anything else on stdout is the training script's log

# What each network is, and the switches it was trained with (only those that shape the network; data switches are left out).
NETS = {
    "conversation": dict(
        title="Conversation", run="r145_s1_conv", speaks=True,      # Stage 146 baseline (2 Jan 2027): 8 thoughts, reader v1 (error 11.39, 11 passed)
        flags="--sup 1 --roles --val --sched cos --prio --mix --seq --daystamp --ponder --speak --know --monitor",
        env=dict(LIFE="store", DIALOG="1", WORLD="big", QKINDS="more", DAY_SUP="1", HOPS="8", COPY="1", LONG_READER="{data}/long_reader_s0.pt")),
    "stories": dict(
        title="Stories", run="r145_s2_stories", speaks=False,    # Stage 146 baseline: error 2.09, 21 passed   # (its speech and know parts were never taught: it answers with a word)
        flags="--sup 1 --roles --val --sched cos --prio --mix --seq --ponder --speak --know --monitor --space-sup --wm 4",
        env=dict(HOPS="8", COPY="1", NOVEL="1", LONG_READER="{data}/long_reader_s0.pt")),
    "reading": dict(
        title="Read a page", run="r145_s2_read", speaks=False,        # Stage 146 baseline: fill-in 88.7%, two pages 88.9%, real questions 32.3%           # Stage 133: s130_random +960k (fill-in 67.7%, two pages 69.4%, real questions 29.4%)
        flags="--sup 1 --roles --val --sched cos --prio --mix --seq --ponder --speak --know --monitor --space-sup --wm 4",
        env=dict(HOPS="8", COPY="1", NOVEL="1", WIKI_QA="1", BIG_VOCAB="{data}/grown_vocab_s0.pt", COPY_QIN="1", LONG_READER="{data}/long_reader_s0.pt")),
}


def words(text):
    """VEGA's spelling, as its lessons were written: lower case, "anna's" -> "anna s", no punctuation."""
    t = (text or "").lower().replace("’", "'").replace("'s", " s")
    return re.sub(r"[^a-z0-9 ]", " ", t).split()


def serve(ctx):
    """Called from inside hippo_events.run (CHAT=<network .pt>): answer requests until stdin closes."""
    net, M, torch, batch = ctx["net"], ctx["M"], ctx["torch"], ctx["batch"]
    cp, fill_of = ctx["copy_pick"], ctx["fill_of"]
    allc = [tuple(c) for c in json.load(open(os.environ["CHAT_ANSWERS"]))]
    if os.environ.get("CHAT_PORT"):                                                   # the app: a local socket (a windowed app may have no stdin / stdout)
        import socket
        sk = socket.create_connection(("127.0.0.1", int(os.environ["CHAT_PORT"])))
        inp, out = sk.makefile("r", encoding="utf-8"), sk.makefile("w", encoding="utf-8")
    else: inp, out = sys.stdin, sys.stdout

    def reply(d):
        out.write(TAG + json.dumps(d) + "\n"); out.flush()

    def answer(req):
        sents = [list(s) for s in req.get("sents") or [] if s] or [["nothing"]]          # empty memory reads as "nothing" (as in the lessons)
        ages = list(req.get("ages") or [])
        ages = (ages + [0] * len(sents))[:len(sents)] if req.get("sents") else [0]
        q = list(req["q"]) or ["nothing"]
        it = dict(sents=sents, q=q, cands=allc, y=-1, age=np.asarray(np.clip(ages, 0, 29), np.int8))
        with torch.no_grad():
            lg, scs = net(*batch([it], fast=False))
            p = torch.softmax(lg, -1)[0]
            if cp is not None:
                picks, copied = cp(lg, [it]); ans, copied = picks[0], bool(copied[0])
                c = net.cp; g = float(c["g"].reshape(-1)[0])
                if copied:
                    aw = M.stoi.get(ans[0], -1); sure = g * float((c["p"][0] * (c["wid"][0] == aw)).sum())
                else: sure = (1 - g) * float(p.max())
            else:
                ans, copied, sure = allc[int(p.argmax())], False, float(p.max())
            said = None
            if ctx["speak"] and os.environ.get("CHAT_SPEAKS", "1") != "0":                # (only where its speech was taught)
                said = net.speak(net.ctx, **(dict(fill=fill_of(lg, [it])) if fill_of is not None else {}))[0]
            told = float(torch.sigmoid(net.know_logit[0])) if hasattr(net, "know_logit") else None
            src = int(scs[0][0, :len(sents)].argmax()) if scs else None
        return dict(answer=" ".join(ans), said=" ".join(said) if said is not None else None, copied=copied, sure=round(sure, 4),
                    told=None if told is None else round(told, 4), source=src)

    reply(dict(ready=True, words=len(M.itos)))
    for line in inp:
        line = line.strip()
        if not line: continue
        try:
            req = json.loads(line)
            reply(dict(id=req.get("id"), **answer(req)))
        except Exception as e:                                                       # a bad request must not end the worker
            reply(dict(id=None, error=f"{type(e).__name__}: {e}"))


def _setup(name, data):
    """environment and arguments for hippo_events, from DATA/nets.json"""
    cfg = json.load(open(os.path.join(data, "nets.json")))[name]
    for k, v in cfg["env"].items(): os.environ[k] = v.replace("{data}", data)
    scratch = os.environ.get("VEGA_SCRATCH") or os.path.join(data, "_scratch"); os.makedirs(scratch, exist_ok=True)
    os.environ.update(EV_OUT=scratch, EV_DATA=scratch, READER_PT=os.path.join(data, "reader_s0.pt"),
                      VOCAB=os.path.join(data, "reader_vocab_s0.txt"), THREADS=os.environ.get("THREADS", str(max(1, min(4, os.cpu_count() or 2)))))
    sys.argv = ["hippo_events.py", "--seed", "0"] + cfg["flags"].split()
    return cfg


def worker(name, data, log=None):
    if log:                                                                          # the training script's own messages go to a log file
        f = open(log, "w", encoding="utf-8", buffering=1); sys.stdout = sys.stderr = f
    cfg = _setup(name, data)
    os.environ["CHAT"] = os.path.join(data, cfg["file"]); os.environ["CHAT_ANSWERS"] = os.path.join(data, cfg["answers"])
    os.environ["CHAT_SPEAKS"] = "1" if cfg.get("speaks") else "0"
    if cfg.get("reader_file"): os.environ["CHAT_READER"] = os.path.join(data, cfg["reader_file"])
    import hippo_events
    hippo_events.main()


def export(name, data, out):
    _setup(name, data); os.environ["CHAT_EXPORT"] = out
    os.environ["WIKI_QA"] = "0"                    # the pages add no answers (theirs are copied), and are not downloaded here
    import hippo_events
    hippo_events.main()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--worker"); ap.add_argument("--export"); ap.add_argument("--out"); ap.add_argument("--data", required=True)
    a = ap.parse_args()
    if a.worker: worker(a.worker, os.path.abspath(a.data))
    elif a.export: export(a.export, os.path.abspath(a.data), a.out)
