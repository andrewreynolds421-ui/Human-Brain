"""VEGA - a desktop window for talking to VEGA's trained networks (Human-Brain project, Stage 128b).

Every answer comes from VEGA's own networks (reader, hippocampal memory, prefrontal loop, speech), run on this
computer's processor. No language model and no internet connection is used.

Three networks, one per tab:
  Conversation  the conversation network: tell it things about its small world, ask about them, follow up
  Stories       the understanding network: tell it a short story, ask questions about it
  Read a page   the reading network: paste a page, give a sentence from it with one word replaced by "what"

    python app/vega_app.py --data DIR          (DIR: the folder made by the build, see app/README.md)
The built app carries its data (the "vega" folder) inside its own files.
"""
import argparse, datetime as dt, json, os, queue, re, socket, subprocess, sys, threading

APP = "VEGA"
HOME = os.path.join(os.path.expanduser("~"), ".vega")
QWORDS = {"where", "what", "who", "whom", "whose", "when", "why", "how", "which", "is", "are", "was", "were", "does", "do", "did", "can", "has", "have"}


def data_dir(arg=None):
    if arg: return os.path.abspath(arg)
    if getattr(sys, "frozen", False): return os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)), "vega")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def words(text):
    """VEGA's spelling, as its lessons were written: lower case, "anna's" -> "anna s", no punctuation."""
    t = (text or "").lower().replace("’", "'").replace("'s", " s")
    return re.sub(r"[^a-z0-9 ]", " ", t).split()


def sentences(text):
    """split text into sentences (a full stop, ! or ? followed by a space, or a new line)"""
    out = []
    for line in (text or "").splitlines():
        out += [p.strip() for p in re.split(r"(?<=[.!?;])\s+", line) if p.strip()]
    return out


def is_question(s):
    w = words(s)
    return s.strip().endswith("?") or (bool(w) and w[0] in QWORDS)


# ---------------------------------------------------------------------------------------------------- the worker side
def run_worker(mode, data, port):
    sys.path.insert(0, os.path.join(data, "code"))
    os.makedirs(HOME, exist_ok=True)
    os.environ["CHAT_PORT"] = str(port); os.environ["VEGA_SCRATCH"] = os.path.join(HOME, "scratch")
    import vega_chat
    vega_chat.worker(mode, data, log=os.path.join(HOME, f"worker_{mode}.log"))


class Worker:
    """one network in its own process (each was trained with its own switches), over a local socket"""

    def __init__(self, mode, data, inbox):
        self.mode, self.inbox, self.ready, self.dead = mode, inbox, False, None
        self.srv = socket.socket(); self.srv.bind(("127.0.0.1", 0)); self.srv.listen(1); port = self.srv.getsockname()[1]
        if getattr(sys, "frozen", False): cmd = [sys.executable, "--worker", mode, "--port", str(port), "--data", data]
        else: cmd = [sys.executable, os.path.abspath(__file__), "--worker", mode, "--port", str(port), "--data", data]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        self.out = None; self.lock = threading.Lock()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        try:
            self.srv.settimeout(600)                      # the first start can be slow (a virus scanner reading the libraries)
            conn, _ = self.srv.accept(); conn.settimeout(None)
            self.out = conn.makefile("w", encoding="utf-8")
            for line in conn.makefile("r", encoding="utf-8"):
                if line.startswith("@@VEGA "): self.inbox.put((self.mode, json.loads(line[7:])))
            self.dead = "the network stopped"
        except Exception as e:
            self.dead = f"{type(e).__name__}: {e}"
        log = os.path.join(HOME, f"worker_{self.mode}.log")
        tail = open(log, encoding="utf-8", errors="replace").read()[-1500:] if os.path.exists(log) else ""
        self.inbox.put((self.mode, dict(dead=self.dead, log=tail)))

    def ask(self, req):
        with self.lock:
            self.out.write(json.dumps(req) + "\n"); self.out.flush()

    def stop(self):
        try: self.proc.terminate()
        except Exception: pass


# ---------------------------------------------------------------------------------------------------- memory on disk
class Store:
    def __init__(self):
        os.makedirs(HOME, exist_ok=True); self.path = os.path.join(HOME, "memory.json")
        try: self.d = json.load(open(self.path, encoding="utf-8"))
        except Exception: self.d = {}
        self.d.setdefault("conversation", []); self.d.setdefault("stories", []); self.d.setdefault("page", ""); self.d.setdefault("day_shift", 0)

    def save(self):
        tmp = self.path + ".tmp"; json.dump(self.d, open(tmp, "w", encoding="utf-8"), indent=0); os.replace(tmp, self.path)

    def today(self):
        return dt.date.today() + dt.timedelta(days=self.d["day_shift"])


HELP = {
    "conversation": (
        "The conversation network. It learned to talk about a small world: people (emma, tom, mary, henry, ...), "
        "places (kitchen, garden, barn, school, park, ...), things (cup, ball, hat, key, book, ...) and pets with names. "
        "Everything you say, and everything it answers, is kept as its memory, with the day it was said.\n"
        "Try:  emma went to the garden  /  emma picked up the cup  /  where is the cup now  /  who has it now  /  "
        "is the cup in the barn  /  no the cup is in the barn  /  tom lives in the office  /  emma has a dog called rex  /  "
        "where was emma yesterday (use Next day)  /  hello  /  thank you"),
    "stories": (
        "The understanding network (bAbI-style stories). Type story sentences; type a question to ask about the story so far. "
        "It answers with a word and shows the sentence its first thought landed on. It has not learned to speak sentences.\n"
        "Try:  Mary went to the kitchen. John picked up the football. John went to the garden.  Then:  Where is the football?  "
        "Is Mary in the kitchen?  How many objects is John carrying?  Made-up names work too (zorvax went to the office)."),
    "reading": (
        "The reading network. Paste a page on the right (it practised on pages of 5 to 40 sentences). Then type a sentence "
        "from the page with one word replaced by \"what\" (or ___). It finds the sentence and copies the missing word. "
        "On new Wikipedia pages it gets the word right about 55% of the time and finds the right sentence about 93%.\n"
        "Example question:  The keeper lived in a small what beside the tower"),
}
MODES = [("conversation", "Conversation"), ("stories", "Stories"), ("reading", "Read a page")]
SELFTEST = {
    "conversation": ["hello", "emma went to the garden", "emma picked up the cup", "where is the cup now", "who has it now",
                     "is the cup in the barn", "no the cup is in the barn", "where is the cup now", "thank you"],
    "stories": ["Mary went to the kitchen. John picked up the football. John went to the garden.", "Where is the football?",
                "Zorvax travelled to the office.", "Where is zorvax?", "Is Mary in the kitchen?"],
    "reading": ["The keeper lived in a small what beside the tower", "It stands on a ___ rock at the mouth of the river"],
}
SELFTEST_PAGE = ("The lighthouse was built in 1874 by the harbour company. It stands on a granite rock at the mouth of the river. "
                 "The keeper lived in a small cottage beside the tower. Ships used its light to avoid the shallow sandbanks.")


class App:
    def __init__(self, data):
        import tkinter as tk
        from tkinter import ttk, scrolledtext
        self.tk, self.data, self.store, self.inbox = tk, data, Store(), queue.Queue()
        self.workers, self.pending, self.mode, self.nid = {}, {}, None, 0
        self.nets = json.load(open(os.path.join(data, "nets.json"), encoding="utf-8"))
        BG, FG, PANEL, ACC = "#0f141a", "#d8dee9", "#161d26", "#e0b85a"
        self.root = r = tk.Tk(); r.title("VEGA"); r.geometry("1080x700"); r.configure(bg=BG); r.minsize(820, 520)
        st = ttk.Style(r)
        try: st.theme_use("clam")
        except Exception: pass
        st.configure("TFrame", background=BG); st.configure("Panel.TFrame", background=PANEL)
        st.configure("TLabel", background=BG, foreground=FG); st.configure("Panel.TLabel", background=PANEL, foreground=FG)
        st.configure("Dim.TLabel", background=BG, foreground="#7b8794")
        st.configure("TButton", background="#222b36", foreground=FG, borderwidth=0, padding=(8, 5)); st.map("TButton", background=[("active", "#2d3845")])
        st.configure("Mode.TButton", padding=(16, 7)); st.configure("On.TButton", background=ACC, foreground="#111", padding=(16, 7)); st.map("On.TButton", background=[("active", ACC)])
        st.configure("TCheckbutton", background=BG, foreground=FG); st.map("TCheckbutton", background=[("active", BG)])

        top = ttk.Frame(r); top.pack(fill="x", padx=12, pady=(10, 4))
        ttk.Label(top, text="VEGA", font=("Segoe UI", 16, "bold"), foreground=ACC).pack(side="left", padx=(0, 16))
        self.mbtn = {}
        for m, t in MODES:
            b = ttk.Button(top, text=t, style="Mode.TButton", command=lambda m=m: self.switch(m)); b.pack(side="left", padx=3); self.mbtn[m] = b
        self.status = ttk.Label(top, text="", style="Dim.TLabel"); self.status.pack(side="right")
        self.help = ttk.Label(r, text="", style="Dim.TLabel", wraplength=1040, justify="left"); self.help.pack(fill="x", padx=14, pady=(2, 6))

        body = ttk.Frame(r); body.pack(fill="both", expand=True, padx=12)
        right = ttk.Frame(body, style="Panel.TFrame", width=380); right.pack(side="right", fill="y", padx=(10, 0)); right.pack_propagate(False)
        self.side_title = ttk.Label(right, text="", style="Panel.TLabel", font=("Segoe UI", 10, "bold")); self.side_title.pack(anchor="w", padx=10, pady=(8, 4))
        self.side = scrolledtext.ScrolledText(right, width=30, wrap="word", bg="#121820", fg=FG, insertbackground=FG, relief="flat", font=("Segoe UI", 10), padx=8, pady=6)
        self.side.pack(fill="both", expand=True, padx=8); self.side.tag_configure("age", foreground="#7b8794")
        btns = ttk.Frame(right, style="Panel.TFrame"); btns.pack(fill="x", padx=8, pady=8)
        self.b_clear = ttk.Button(btns, text="Forget all", command=self.clear); self.b_clear.pack(side="left")
        self.b_day = ttk.Button(btns, text="Next day", command=self.next_day); self.b_day.pack(side="left", padx=6)
        self.details = tk.BooleanVar(value=True)
        ttk.Checkbutton(btns, text="Details", variable=self.details).pack(side="left", padx=(6, 0))

        left = ttk.Frame(body); left.pack(side="left", fill="both", expand=True)
        self.chat = scrolledtext.ScrolledText(left, width=40, wrap="word", bg=PANEL, fg=FG, insertbackground=FG, relief="flat", font=("Segoe UI", 11), padx=10, pady=8, state="disabled")
        self.chat.pack(fill="both", expand=True)
        self.chat.tag_configure("you", foreground="#8fbcbb"); self.chat.tag_configure("vega", foreground=ACC)
        self.chat.tag_configure("note", foreground="#7b8794", font=("Segoe UI", 9)); self.chat.tag_configure("err", foreground="#bf616a")
        row = ttk.Frame(left); row.pack(fill="x", pady=8)
        self.entry = tk.Entry(row, bg="#1c2530", fg=FG, insertbackground=FG, relief="flat", font=("Segoe UI", 12))
        self.entry.pack(side="left", fill="x", expand=True, ipady=6); self.entry.bind("<Return>", lambda e: self.send())
        ttk.Button(row, text="Send", command=self.send).pack(side="left", padx=(6, 0))

        r.protocol("WM_DELETE_WINDOW", self.close); r.after(100, self.poll); self.test = None
        self.logs = {m: [] for m, _ in MODES}
        self.switch("conversation")
        self.entry.focus_set()

    # -- display ----------------------------------------------------------------------------------------------------
    def write(self, text, tag=None, mode=None):
        mode = mode or self.mode; self.logs[mode].append((text, tag))
        if mode != self.mode: return
        c = self.chat; c.configure(state="normal"); c.insert("end", text + "\n", tag); c.configure(state="disabled"); c.see("end")

    def redraw(self):
        c = self.chat; c.configure(state="normal"); c.delete("1.0", "end")
        for text, tag in self.logs[self.mode]: c.insert("end", text + "\n", tag)
        c.configure(state="disabled"); c.see("end")

    def show_side(self):
        s = self.side; s.configure(state="normal"); s.delete("1.0", "end")
        if self.mode == "conversation":
            self.side_title.configure(text=f"VEGA's memory  (today is {self.store.today():%a %d %b})")
            today = self.store.today()
            for x in self.store.d["conversation"][-200:]:
                ago = (today - dt.date.fromisoformat(x["day"])).days
                s.insert("end", ("today" if ago == 0 else f"{ago} day{'s' if ago > 1 else ''} ago") + ":  ", "age"); s.insert("end", x["w"] + "\n")
            s.configure(state="disabled")
        elif self.mode == "stories":
            self.side_title.configure(text="The story so far")
            for i, x in enumerate(self.store.d["stories"]): s.insert("end", f"{i + 1}.  ", "age"); s.insert("end", x + "\n")
            s.configure(state="disabled")
        else:
            self.side_title.configure(text="The page (paste it here)")
            s.insert("1.0", self.store.d["page"]); s.configure(state="normal")
        s.see("end")

    # -- modes ------------------------------------------------------------------------------------------------------
    def switch(self, mode):
        if self.mode == "reading": self.store.d["page"] = self.side.get("1.0", "end").strip(); self.store.save()
        self.mode = mode
        for m, b in self.mbtn.items(): b.configure(style="On.TButton" if m == mode else "Mode.TButton")
        self.help.configure(text=HELP[mode])
        self.b_day.configure(state="normal" if mode == "conversation" else "disabled")
        self.b_clear.configure(text={"conversation": "Forget all", "stories": "New story", "reading": "Clear page"}[mode])
        self.redraw(); self.show_side()
        if mode not in self.workers:
            self.workers[mode] = Worker(mode, self.data, self.inbox)
            self.write(f"Waking the {dict(MODES)[mode].lower()} network ({self.nets[mode]['run']}) ...", "note")
        self.update_status()

    def update_status(self):
        w = self.workers.get(self.mode)
        txt = "not started" if w is None else ("stopped" if w.dead else "ready" if w.ready else "waking up ...")
        self.status.configure(text=f"{self.nets[self.mode]['run']}  -  {txt}")

    # -- talking ----------------------------------------------------------------------------------------------------
    def send(self):
        text = self.entry.get().strip()
        if not text: return
        w = self.workers.get(self.mode)
        if w is None or w.dead: self.write("This network is not running. Restart the app (see the log in " + HOME + ").", "err"); return
        if not w.ready: self.write("Still waking up - one moment.", "note"); return
        self.entry.delete(0, "end")
        getattr(self, "send_" + self.mode)(text)

    def ask(self, q, sents, ages=None, ctx=None):
        self.nid += 1; self.pending[self.nid] = (self.mode, q, sents, ctx)
        self.workers[self.mode].ask(dict(id=self.nid, q=q, sents=sents, ages=ages or [0] * len(sents)))

    def send_conversation(self, text):
        self.write("you:  " + text, "you")
        q = words(text)
        if not q: return
        mem = self.store.d["conversation"][-400:]                         # the newest 400 sentences (its lessons: lives of a few hundred)
        today = self.store.today()
        ages = [min(29, max(0, (today - dt.date.fromisoformat(x["day"])).days)) for x in mem]
        self.ask(q, [x["w"].split() for x in mem], ages, ctx=dict(text=text))

    def send_stories(self, text):
        for s in sentences(text):
            if is_question(s):
                self.write("you:  " + s, "you")
                sents = [x.split() for x in self.store.d["stories"]]
                if not sents: self.write("Tell it a story first.", "note"); continue
                self.ask(words(s), sents, ctx=dict(text=s))
            elif words(s):
                self.store.d["stories"].append(" ".join(words(s))); self.write("you:  " + s, "you")
        self.store.save(); self.show_side()

    def send_reading(self, text):
        page = self.side.get("1.0", "end").strip(); self.store.d["page"] = page; self.store.save()
        ps = [words(s) for s in sentences(page)]; ps = [s for s in ps if s]
        if not ps: self.write("Paste a page into the box on the right first.", "note"); return
        q = words(re.sub(r"_{2,}|\[\s*\]", " what ", text))
        self.write("you:  " + text, "you")
        if "what" not in q: self.write("Put \"what\" (or ___) where the missing word goes.", "note"); return
        if len(ps) > 40: self.write(f"The page has {len(ps)} sentences; VEGA practised on pages of up to 40.", "note")
        self.ask(q, ps, ctx=dict(text=text, page=ps))

    def got(self, mode, r):
        w = self.workers.get(mode)
        if "dead" in r:
            if w: w.dead = r["dead"]
            self.write(f"The {mode} network stopped ({r['dead']}).", "err", mode)
            if r.get("log"): self.write(r["log"], "note", mode)
            self.update_status(); return
        if r.get("ready"):
            w.ready = True; self.write(f"Ready. (Its reader knows {r['words']:,} words.)", "note", mode); self.update_status(); return
        if r.get("error"): self.write("error: " + r["error"], "err", mode); return
        m_, q, sents, ctx = self.pending.pop(r.get("id"), (mode, None, None, {}))
        det = f"answer word: {r['answer']}" + ("  (copied from what it was told)" if r.get("copied") else "") + f"  -  sure: {round(100 * r['sure'])}%"
        if mode == "conversation":
            said = r.get("said") or r["answer"]
            self.write("VEGA:  " + said, "vega", mode)
            if r.get("told") is not None: det += f"  -  was told about this: {round(100 * r['told'])}%"
            day = self.store.today().isoformat()
            self.store.d["conversation"] += [dict(w=" ".join(q), day=day), dict(w=" ".join(words(said)), day=day)]   # its lessons kept both sides
            self.store.save()
            if self.mode == mode: self.show_side()
        else:
            self.write("VEGA:  " + r["answer"], "vega", mode)
            if r.get("source") is not None and sents and r["source"] < len(sents):
                det += f"  -  first thought on sentence {r['source'] + 1}: \"{' '.join(sents[r['source']])}\""
        if self.details.get(): self.write("      " + det, "note", mode)

    def poll(self):
        try:
            while True: self.got(*self.inbox.get_nowait())
        except queue.Empty: pass
        if self.test: self.test_step()
        self.root.after(80, self.poll)

    # -- self-test (the build runs it under a virtual screen and keeps the screenshots) ---------------------------------
    def start_test(self, out):
        self.test = dict(out=out, plan=[(m, list(SELFTEST[m])) for m, _ in MODES], wait=0)
        os.makedirs(out, exist_ok=True); self.store.d.update(conversation=[], stories=[], page=SELFTEST_PAGE, day_shift=0)

    def test_step(self):
        t = self.test
        if not t["plan"]:
            for m, _ in MODES:
                self.switch(m); self.root.update(); self.root.after(300); self.root.update(); self.shot(os.path.join(t["out"], m + ".png"))
            open(os.path.join(t["out"], "transcript.txt"), "w", encoding="utf-8").write(
                "\n\n".join(f"== {m}\n" + "\n".join(x for x, _ in self.logs[m]) for m, _ in MODES))
            self.test = None; self.close(); return
        m, todo = t["plan"][0]
        if self.mode != m: self.switch(m); return
        w = self.workers[m]
        if w.dead: t["plan"].pop(0); return
        if not w.ready or self.pending: return
        if not todo: t["plan"].pop(0); return
        self.entry.delete(0, "end"); self.entry.insert(0, todo.pop(0)); self.send()

    def shot(self, path):
        try:
            from PIL import ImageGrab
            r = self.root; ImageGrab.grab(bbox=(r.winfo_rootx(), r.winfo_rooty(), r.winfo_rootx() + r.winfo_width(), r.winfo_rooty() + r.winfo_height())).save(path)
        except Exception as e:
            print("no screenshot:", e)

    # -- buttons ----------------------------------------------------------------------------------------------------
    def clear(self):
        if self.mode == "conversation": self.store.d["conversation"] = []; self.store.d["day_shift"] = 0; self.write("(VEGA's memory of this chat is cleared.)", "note")
        elif self.mode == "stories": self.store.d["stories"] = []; self.write("(New story.)", "note")
        else: self.store.d["page"] = ""
        self.store.save(); self.show_side()

    def next_day(self):
        self.store.d["day_shift"] += 1; self.store.save(); self.show_side()
        self.write(f"(A day passes. Today is now {self.store.today():%A %d %B}.)", "note")

    def close(self):
        if self.mode == "reading": self.store.d["page"] = self.side.get("1.0", "end").strip()
        self.store.save()
        for w in self.workers.values(): w.stop()
        self.root.destroy()


def check(data, out):
    """no window: start every network, ask each one question, write what came back (the build checks each package this way)"""
    import time
    inbox, res = queue.Queue(), {}
    tests = dict(conversation=([["emma", "went", "to", "the", "garden"]], words("where is emma now"), "garden"),
                 stories=([["mary", "went", "to", "the", "kitchen"], ["john", "went", "to", "the", "garden"]], words("where is mary"), "kitchen"),
                 reading=([words(s) for s in sentences(SELFTEST_PAGE)], words("The keeper lived in a small what beside the tower"), "cottage"))
    ws = {m: Worker(m, data, inbox) for m in tests}; t0 = time.time()
    while sum(m in res for m in tests) < len(tests) and time.time() - t0 < 900:
        try: m, r = inbox.get(timeout=1)
        except queue.Empty: continue
        if r.get("ready"):
            res.setdefault(m + "_start_s", round(time.time() - t0, 1)); s_, q_, _ = tests[m]; ws[m].ask(dict(id=1, sents=s_, q=q_, ages=[0] * len(s_)))
        elif "dead" in r: res[m] = dict(ok=False, dead=r["dead"], log=r.get("log"))
        else: res[m] = dict(ok=r.get("answer") == tests[m][2], **r)
    for w in ws.values(): w.stop()
    ok = all(isinstance(res.get(m), dict) and res[m].get("ok") for m in tests)
    json.dump(dict(ok=ok, **res), open(out, "w"), indent=1)
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--worker"); ap.add_argument("--port", type=int)
    ap.add_argument("--check"); ap.add_argument("--selftest")
    a, _ = ap.parse_known_args()
    data = data_dir(a.data)
    if a.worker: run_worker(a.worker, data, a.port); return
    if not os.path.exists(os.path.join(data, "nets.json")):
        raise SystemExit(f"VEGA's networks were not found in {data}")
    if a.check: raise SystemExit(0 if check(data, a.check) else 1)
    app = App(data)
    if a.selftest: app.start_test(a.selftest)
    app.root.mainloop()


if __name__ == "__main__":
    main()
