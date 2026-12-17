"""How much of Simple English Wikipedia can VEGA's reader read? (14 Dec 2026, for the research phase)

Runs on a GitHub machine (the workspace cannot reach Wikipedia). Streams the Simple English Wikipedia
articles dump, strips the wiki markup roughly, splits sentences and words, and compares them with
reader 0's vocabulary (data/reader_vocab_s0.txt). Writes:

  coverage.json      share of running words known; share of sentences with every word known; how many new
                     words would lift coverage to 95 / 98 / 99 %
  unknown_words.json the most frequent unknown words with counts (a word list only, no article text)

Text: Simple English Wikipedia, CC BY-SA 4.0 (Wikimedia Foundation). Only word counts are kept.
"""
import argparse
import bz2
import collections
import json
import os
import re
import urllib.request

URL = "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2"


def clean(t):
    t = re.sub(r"\{\{[^{}]*\}\}", " ", t); t = re.sub(r"\{\{[^{}]*\}\}", " ", t)           # templates (two levels)
    t = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", " ", t, flags=re.S)                      # references
    t = re.sub(r"<[^>]+>", " ", t); t = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", " ", t)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)                                 # [[link|text]] -> text
    t = re.sub(r"\[https?://\S+ ?([^\]]*)\]", r"\1", t); t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"^[{|!*#:=].*$", " ", t, flags=re.M)                                          # tables, lists, headings
    return t.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max_articles", type=int, default=0)
    a = ap.parse_args()
    out = os.environ.get("EV_OUT", "."); os.makedirs(out, exist_ok=True)
    vf = os.environ.get("VOCAB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "reader_vocab_s0.txt")
    V = set(w.strip() for w in open(vf) if w.strip())
    words, sent_all, sent_known, n_art = collections.Counter(), 0, 0, 0
    req = urllib.request.Request(URL, headers={"User-Agent": "VEGA-reader-coverage/1.0 (https://github.com/andrewreynolds421-ui/Human-Brain; research word counts)"})   # Wikimedia refuses the default Python agent
    with urllib.request.urlopen(req) as r:
        dec, buf, intext, page = bz2.BZ2Decompressor(), "", False, []
        while True:
            chunk = r.read(1 << 20)
            if not chunk: break
            buf += dec.decompress(chunk).decode("utf-8", "ignore")
            *lines, buf = buf.split("\n")
            for ln in lines:
                if "<text" in ln: intext, page = True, [ln[ln.find(">") + 1:]]
                elif intext: page.append(ln)
                if intext and "</text>" in ln:
                    intext = False; body = "\n".join(page).replace("</text>", "")
                    if body.lstrip().lower().startswith("#redirect"): continue
                    n_art += 1
                    for s in re.split(r"(?<=[.!?])\s+", clean(body)):
                        toks = re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower())
                        if len(toks) < 3: continue
                        words.update(toks); sent_all += 1; sent_known += all(t in V for t in toks)
                    if a.max_articles and n_art >= a.max_articles: break
            if a.max_articles and n_art >= a.max_articles: break
            if n_art and n_art % 20000 == 0: print("articles", n_art, flush=True)
    tot = sum(words.values()); known = sum(c for w, c in words.items() if w in V)
    unk = sorted(((c, w) for w, c in words.items() if w not in V), reverse=True)
    need, acc = {}, known
    for i, (c, w) in enumerate(unk, 1):
        acc += c
        for p in (95, 98, 99):
            if p not in need and acc / tot >= p / 100: need[p] = i
    res = dict(articles=n_art, running_words=tot, distinct_words=len(words), known_share=round(known / tot, 4),
               sentences=sent_all, sentences_all_known=round(sent_known / max(1, sent_all), 4),
               new_words_needed_for={f"{p}%": need.get(p) for p in (95, 98, 99)}, reader_vocab=len(V))
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(out, "coverage.json"), "w"), indent=1)
    json.dump([[w, c] for c, w in unk[:30000]], open(os.path.join(out, "unknown_words.json"), "w"))


if __name__ == "__main__":
    main()
