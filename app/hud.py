"""VEGA's HUD: an animated visualizer for the app window (plain tkinter, no extra libraries).

It shows what the app is doing, not anything inside the networks: a network waking up, a question in flight
(thinking), an answer arriving (speaking, the bar ring moves with the answer's letters, the gauge shows how sure the
networks were) and idle. Two looks: JARVIS (cyan) and RASPUTIN (warmind red and amber).

    python app/hud.py              a window with the HUD alone, cycling through its states (a preview)
"""
import math, random, time
import tkinter as tk

THEMES = {
    "JARVIS":   dict(bg="#03080c", main="#3fd8ff", hot="#e8fbff", dim="#0b3442", alt="#7cf0ff", warn="#ffb347", text="#9fe9ff"),
    "RASPUTIN": dict(bg="#0a0404", main="#ff3b2f", hot="#ffe2c2", dim="#3d0f0c", alt="#ffb000", warn="#ffd166", text="#ffb39a"),
}
STATES = {"boot": "INITIALIZING", "wake": "WAKING NETWORK", "idle": "STANDING BY", "think": "THINKING", "speak": "RESPONDING", "offline": "OFFLINE"}
MONO = ("Consolas", "DejaVu Sans Mono", "Courier New")


def _rgb(h): return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def mix(a, b, t):
    """colour between a and b (t in 0..1): Tk has no transparency, so glows are drawn as blends toward the background"""
    t = max(0.0, min(1.0, t)); A, B = _rgb(a), _rgb(b)
    return "#%02x%02x%02x" % tuple(round(A[i] + (B[i] - A[i]) * t) for i in range(3))


class Hud(tk.Canvas):
    FPS = 30

    def __init__(self, parent, theme="JARVIS", width=400, height=330, **kw):
        self.th = THEMES.get(theme, THEMES["JARVIS"]); self.theme = theme if theme in THEMES else "JARVIS"
        super().__init__(parent, width=width, height=height, bg=self.th["bg"], highlightthickness=0, bd=0, **kw)
        self.t0 = self.tlast = time.time(); self.state, self.state_t = "boot", self.t0
        self.energy, self.target, self.sure, self.sure_shown = 0.0, 0.0, None, 0.0
        self.bars = [0.0] * 72; self.voice, self.voice_i, self.caption, self.caption_n = "", 0.0, "", 0.0
        self.label_mode, self.label_net = "", ""
        rnd = random.Random(7)
        self.nodes = [dict(r=rnd.uniform(0.18, 0.34), a=rnd.uniform(0, 6.283), s=rnd.uniform(-0.5, 0.5) or 0.2, z=rnd.uniform(1.2, 2.6)) for _ in range(16)]
        self.hexes = [rnd.getrandbits(24) for _ in range(6)]
        self.after(10, self._tick)

    # -- what the app tells it ----------------------------------------------------------------------------------
    def set_theme(self, name):
        if name in THEMES: self.theme, self.th = name, THEMES[name]; self.configure(bg=self.th["bg"])

    def set_labels(self, mode="", net=""):
        self.label_mode, self.label_net = mode.upper(), net

    def set_state(self, s):
        if s != self.state and not (s == "idle" and self.state == "speak" and self.voice_i < len(self.voice)):
            self.state, self.state_t = s, time.time()

    def speak(self, text, sure=None):
        """an answer arrived: the bar ring follows its letters, the caption types it out"""
        self.voice, self.voice_i, self.caption, self.caption_n = (text or "").lower(), 0.0, text or "", 0.0
        self.sure = sure; self.state, self.state_t = "speak", time.time()

    # -- animation --------------------------------------------------------------------------------------------------
    def _tick(self):
        try:
            self._frame()
        except tk.TclError:
            return                                                    # the window closed
        self.after(int(1000 / self.FPS), self._tick)

    def _drive(self, now, dt):
        st, age = self.state, now - self.state_t
        if st == "speak":
            self.voice_i += dt * 16                                   # about 16 letters a second
            self.caption_n += dt * 40
            i = int(self.voice_i)
            if i < len(self.voice):
                ch = self.voice[i]
                self.target = 1.0 if ch in "aeiou" else 0.15 if ch in " .,?!" else 0.62
            else:
                self.target = 0.08
                if age > 1.5 + len(self.voice) / 16: self.state, self.state_t = "idle", now
        elif st == "think": self.target = 0.45 + 0.25 * math.sin(age * 7)
        elif st in ("boot", "wake"): self.target = 0.25 + 0.2 * abs(math.sin(age * 3))
        elif st == "offline": self.target = 0.0
        else: self.target = 0.10 + 0.05 * math.sin(age * 1.3)
        self.energy += (self.target - self.energy) * min(1.0, dt * 10)
        goal = self.sure if (self.sure is not None and st in ("speak", "idle")) else 0.0
        self.sure_shown += (goal - self.sure_shown) * min(1.0, dt * 3)

    def _frame(self):
        now = time.time(); dt = min(0.1, now - self.tlast); self.tlast = now; T = now - self.t0
        self._drive(now, dt)
        W, H = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        th, st, E = self.th, self.state, self.energy
        top, bot = 46, 40; cx, cy = W / 2, top + (H - top - bot) / 2; R = max(20, min(W * 0.42, (H - top - bot) / 2))
        boot = min(1.0, (now - self.t0) / 2.2)                       # rings draw themselves in when the app starts
        off = st == "offline"
        main = mix(th["main"], th["dim"], 0.7) if off else th["main"]
        self.delete("all")
        c = self

        # background grid and corner brackets
        g = mix(th["bg"], th["dim"], 0.45)
        for x in range(0, int(W), 24): c.create_line(x, 0, x, H, fill=g)
        for y in range(0, int(H), 24): c.create_line(0, y, W, y, fill=g)
        L = 18
        for (x, y, dx, dy) in ((6, 6, 1, 1), (W - 6, 6, -1, 1), (6, H - 6, 1, -1), (W - 6, H - 6, -1, -1)):
            c.create_line(x, y, x + dx * L, y, fill=main, width=2); c.create_line(x, y, x, y + dy * L, fill=main, width=2)

        # outer tick ring (slow turn)
        rot = T * 6
        n = 120
        for k in range(int(n * boot)):
            a = math.radians(k * 360 / n + rot); long_ = k % 10 == 0
            r1, r2 = R, R - (10 if long_ else 5)
            c.create_line(cx + r1 * math.cos(a), cy + r1 * math.sin(a), cx + r2 * math.cos(a), cy + r2 * math.sin(a),
                          fill=main if long_ else mix(th["bg"], main, 0.55), width=2 if long_ else 1)

        # segmented arc rings, each at its own speed and direction
        spin = 1 + (3 if st == "think" else 1.5 if st == "speak" else 0)
        rings = [(0.88, 40 * spin, [(0, 70), (90, 40), (150, 100), (270, 60)], 3, main),
                 (0.80, -25 * spin, [(10, 30), (60, 120), (200, 20), (240, 90)], 2, th["alt"] if not off else main),
                 (0.73, 60 * spin, [(0, 15)] + [(30 * i, 8) for i in range(1, 12)], 4, mix(th["bg"], main, 0.8))]
        for frac, speed, segs, wdt, col in rings:
            rr = R * frac
            for s0, ext in segs:
                c.create_arc(cx - rr, cy - rr, cx + rr, cy + rr, start=(s0 + T * speed) % 360, extent=ext * boot, style="arc", outline=col, width=wdt)

        # confidence gauge: how sure the networks were of the last answer
        rg = R * 0.94
        c.create_arc(cx - rg, cy - rg, cx + rg, cy + rg, start=-150, extent=-240, style="arc", outline=mix(th["bg"], th["dim"], 0.9), width=4)
        if self.sure_shown > 0.01:
            c.create_arc(cx - rg, cy - rg, cx + rg, cy + rg, start=-150, extent=-240 * self.sure_shown, style="arc", outline=th["warn"], width=4)

        # reactive bar ring (the "voice")
        rb = R * 0.52; nb = len(self.bars)
        for k in range(nb):
            a = k * 6.2832 / nb
            if st == "think": want = 0.25 + 0.75 * max(0.0, math.cos(a - T * 5)) ** 6
            elif st == "speak": want = E * (0.45 + 0.55 * abs(math.sin(k * 1.7 + T * 13)) * abs(math.cos(k * 0.6 - T * 7)))
            else: want = E * (0.5 + 0.5 * math.sin(k * 0.9 + T * 2))
            self.bars[k] += (want - self.bars[k]) * 0.35
            ln = 3 + self.bars[k] * R * 0.16
            r1 = rb; r2 = rb + ln
            col = mix(th["dim"], th["hot"] if self.bars[k] > 0.7 else main, 0.35 + 0.65 * min(1, self.bars[k] * 1.3))
            c.create_line(cx + r1 * math.cos(a), cy + r1 * math.sin(a), cx + r2 * math.cos(a), cy + r2 * math.sin(a), fill=col, width=3)

        # orbiting nodes with links (a little neural mesh around the core)
        pts = []
        for nd in self.nodes:
            nd["a"] += nd["s"] * dt * (1 + 3 * E)
            rr = R * nd["r"] * (1 + 0.05 * math.sin(T * nd["z"]))
            pts.append((cx + rr * math.cos(nd["a"]), cy + rr * math.sin(nd["a"])))
        lim = (R * 0.2) ** 2
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
                if d < lim: c.create_line(*pts[i], *pts[j], fill=mix(th["bg"], main, 0.6 * (1 - d / lim) + 0.2 * E))
        for x, y in pts: c.create_oval(x - 2, y - 2, x + 2, y + 2, fill=th["alt"] if not off else main, outline="")

        # radar sweep while thinking
        if st == "think":
            for k in range(14):
                a = math.radians(T * 240 - k * 3)
                c.create_line(cx, cy, cx + R * 0.70 * math.cos(a), cy + R * 0.70 * math.sin(a), fill=mix(th["bg"], main, 0.9 - k * 0.06), width=2)

        # the core: blended circles for a glow, beating with the energy
        pulse = 0.5 + 0.5 * math.sin(T * (2.0 + 6 * E))
        rc = R * (0.17 + 0.05 * E + 0.012 * pulse)
        for k in range(9, 0, -1):
            rr = rc * (1 + k * 0.16)
            c.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline="", fill=mix(th["bg"], main, (0.25 + 0.5 * E) * (1 - k / 10) ** 2))
        c.create_oval(cx - rc, cy - rc, cx + rc, cy + rc, outline=th["hot"] if not off else main, width=2, fill=mix(th["bg"], main, 0.35 + 0.4 * E))
        ri = rc * 0.62
        c.create_oval(cx - ri, cy - ri, cx + ri, cy + ri, outline="", fill=mix(main, th["hot"], 0.3 + 0.6 * E) if not off else th["dim"])
        c.create_text(cx, cy, text="VEGA", fill=th["bg"] if not off else main, font=(MONO[0], max(9, int(R * 0.085)), "bold"))

        # readouts
        f_s = (MONO[0], 8); f_m = (MONO[0], 9, "bold")
        lab = STATES.get(st, st.upper())
        blink = st not in ("think", "boot", "wake") or int(T * 3) % 2 == 0
        c.create_text(14, 14, anchor="nw", text=f"{self.theme} // {self.label_mode}", fill=main, font=f_m)
        c.create_text(14, 30, anchor="nw", text=self.label_net, fill=th["text"], font=f_s)
        c.create_text(W - 14, 14, anchor="ne", text=(lab if blink else ""), fill=th["warn"] if st in ("think", "speak") else main, font=f_m)
        c.create_text(W - 14, 30, anchor="ne", text="UPTIME %02d:%02d:%02d" % (T // 3600, T // 60 % 60, T % 60), fill=th["text"], font=f_s)
        rate = 1 if st in ("idle", "offline") else 6                  # readouts scroll faster while it works
        if int(T * rate) != getattr(self, "_hx", -1):
            self._hx = int(T * rate); self.hexes = self.hexes[1:] + [random.getrandbits(24)]
        for i, h in enumerate(self.hexes):
            c.create_text(14, H * 0.30 + i * 12, anchor="nw", text="%06X" % h, fill=mix(th["bg"], th["text"], 0.35 + 0.1 * i), font=f_s)
        lvl = int(E * 10)
        for i in range(10):
            y = H * 0.30 + (9 - i) * 7
            c.create_rectangle(W - 26, y, W - 14, y + 4, outline="", fill=th["warn"] if i < lvl and i > 6 else main if i < lvl else mix(th["bg"], th["dim"], 0.9))
        if self.sure is not None:
            c.create_text(W - 14, 46, anchor="ne", text="SURE %3d%%" % round(100 * self.sure_shown), fill=th["warn"], font=f_s)

        # caption: the last answer typed out
        cap = self.caption[:int(self.caption_n)]
        if len(cap) > 70: cap = "..." + cap[-67:]
        cur = "_" if (st == "speak" and int(T * 4) % 2 == 0) else " "
        c.create_line(W * 0.12, H - 30, W * 0.88, H - 30, fill=mix(th["bg"], main, 0.5))
        c.create_text(cx, H - 15, text=(cap + cur) if cap else ("> " + lab.lower() + cur), fill=th["text"], font=(MONO[0], 10))


def demo():
    r = tk.Tk(); r.title("VEGA HUD preview"); r.configure(bg="#000")
    h = Hud(r, width=520, height=440); h.pack(fill="both", expand=True); h.set_labels("conversation", "m129_conv_copy")
    plan = [(2.5, lambda: h.set_state("wake")), (2.0, lambda: h.set_state("idle")), (2.5, lambda: h.set_state("think")),
            (6.0, lambda: h.speak("The cup is in the barn now.", 0.87)), (2.0, lambda: h.set_theme("RASPUTIN" if h.theme == "JARVIS" else "JARVIS")),
            (2.5, lambda: h.set_state("think")), (5.0, lambda: h.speak("garden", 0.62))]

    def step(i=0):
        d, f = plan[i % len(plan)]; f(); r.after(int(d * 1000), step, i + 1)
    step(); r.mainloop()


if __name__ == "__main__":
    demo()
