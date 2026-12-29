#!/usr/bin/env python3
"""Stage 89: a hippocampus that stores whole sentences as events, and is taught each recall step.

What Stages 79-88 and the review (AUDIT 64) found: VEGA's hippocampus recalled single facts but did not chain them
(the two-step strategy pays only when both steps work, so training settled for guessing), and on real books its
memory hardly beat counting words (it had been built on toy sentences with an 8-word window). Two changes:

1. EVENTS ARE SENTENCES. Each sentence of the story is one stored event (hippocampal event segmentation at
   boundaries: Zacks et al. 2007; Ben-Yakov & Henson 2018). An event holds its words (each filed under its own
   dentate-gyrus code, as before, with a learned key strength from the word's role) and the reading network's
   state at the sentence end (the gist). Recall is pattern completion over events: any word of an event - or a
   gist cue - brings the event back, by attention over all stored events (one step of a modern Hopfield network,
   the standard model of CA3 autoassociation: Ramsauer et al. 2020), with learned recency and "before / after
   the event just recalled" (time cells). What comes back is the rest of the event: its other words, weighted by
   learned importance. Three recall steps; a prefrontal working memory (GRU, MODEL) holds the question and what
   was recalled, and forms the next cue through the learned re-entry loop of Stage 84.
   Recognition as well as recall: each candidate answer is also offered to the memory as a cue, and how strongly
   the recalled events respond to it is added to its score (familiarity / recognition memory; starts at zero).
2. EACH STEP IS TAUGHT (--sup 1). bAbI marks which sentences support each answer, in the order of the reasoning.
   Recall step k is rewarded for landing on supporting sentence k (more supports than steps: on any of them).
   This is the "strong supervision" of Weston et al. 2015; --sup 0 is the control (answer only).
Real book passages (Stage 86's passage test) are in the training mix from the start, not a last "day".

Tested like for like (AUDIT 64): ONE answer list for all 20 bAbI tasks; the passage test is reported next to its
"most frequent candidate" baseline. Compare with: Stage 84 one-list (8, 5, 7, 8 passed, 24.7 %), LSTM 4 / 36.4 %,
MemN2N (answer only) 14 / 7.5 %, strongly supervised MemNN (Weston et al. 2015; supporting facts, as here).

    QUESTIONS=160000 PASSAGES=data/passages.json.gz python scripts/hippo_events.py --sup 1 --seed 0
"""
import argparse, gzip, json, os, re, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import grammar_memory as GM, output_order as OO, world as W, hippocampus as HP, hippo_babi as HB   # noqa: E402
OUT = os.environ.get("EV_OUT", os.path.join(ROOT, "results", "events"))
DATA = os.environ.get("EV_DATA", "/home/claude/models/events")
FAST116 = not os.environ.get("SLOW_READ")   # Stage 116: same results, less work (SLOW_READ=1: the old paths)
_WID = [None]                                # Stage 116: the word ids behind the next batch's es (set by batch(), used once by forward)
HOPS, N_DG, ACTIVE, D_KEY, BS, MAX_SENT = int(os.environ.get("HOPS", 3)), 512, 0.05, 64, int(os.environ.get("BS", 16)), 50   # Stage 109: HOPS = most thoughts it may take
# Stage 110: thinking past the length it was trained on (phase 1 of the reasoning plan). All off by default: earlier stages reproduce.
PONDER_RANGE = os.environ.get("PONDER_RANGE", "")      # "2,8": with --ponder every lesson draws its own thought limit from this range
                                                       # (a varying limit, as PonderNet; Stage 109 used all HOPS half the time, else 2 .. HOPS-1)
PONDER_COST = float(os.environ.get("PONDER_COST", 0))  # > 0: after every thought VEGA decides whether to stop, trained as PonderNet (Banino et al.
                                                       # 2021): its answer after each thought is scored, weighted by the chance it stopped there,
                                                       # and the stopping chances are pulled toward a geometric prior that stops at this rate per
                                                       # thought - the small cost for every extra thought
PONDER_BETA = float(os.environ.get("PONDER_BETA", 0.01))   # weight of that pull (PonderNet's beta)
STAY = bool(os.environ.get("STAY"))                    # thoughts left after the last supporting fact are taught to stay on it (a settled chain)
                                                       # (Stage 111: this cost route-finding in Stage 110 - its free 3rd-5th recalls carry the answer)
RECENT_CUE = bool(os.environ.get("RECENT_CUE"))        # the next cue is drawn with a learned preference for what was found most recently -
                                                       # the same preference at every step, so step 7 looks like step 3 (starts at zero;
                                                       # a 32k-question trial on 11 Dec gained nothing from it, so the Stage 110 runs leave it off)
THINK_MAX = int(os.environ.get("THINK_MAX", HOPS))     # tests: thoughts allowed, may exceed HOPS; the readout then sees the first HOPS-1 thoughts and
                                                       # the latest one, as training fills the slots after the last thought with the latest recall
# Stage 111: trial and error (Andrew, 11 Dec 2026: "let it think once, test the answer, if that doesn't work let it think again").
TRIAL = int(os.environ.get("TRIAL", 0))                # > 0: most thoughts a lesson may take. After every thought VEGA gives an answer and a check
                                                       # (anterior cingulate) judges whether that answer is right; every try is marked against the
                                                       # truth, and the check learns from the marks. Tested: think, check, think again only if the
                                                       # check says wrong, up to THINK_MAX thoughts. Thoughts past HOPS keep the HOPS answer layers.
TRIAL_W = float(os.environ.get("TRIAL_W", 0.5))        # weight of the marks on the tries and on the check
CHECK_TH = float(os.environ.get("CHECK_TH", 0.9))      # tests: the check must be this sure the answer is right to stop (0.5 stopped too soon)
QUESTIONS = int(os.environ.get("QUESTIONS", 160_000))
SUP_W = 1.0                                                              # weight of the step teaching (ASSUMED)
DOPA_ON = bool(int(os.environ.get("DOPA", 0)))
DOPA_LP = bool(int(os.environ.get("DOPA_LP", 0)))   # Stage 139: dopamine for learning progress (scripts/dopamine.py, Progress)   # Stage 137: reward and punishment from a mesocorticolimbic dopamine circuit (scripts/dopamine.py)
REWARD = False       # Stage 96: dopamine - each recall is a CHOICE of one event (sampled); a critic predicts success; choices that did
                     # better than predicted are strengthened, worse weakened (reward prediction error; Schultz et al. 1997)
HINDSIGHT = False    # Stage 96: after the answer is given, the sentences that mention it are where recall should have gone (no labels needed)
ENTITIES = False     # Stage 93: a running situation model - memory cells updated sentence by sentence while reading (Henaff et al. 2017; Zwaan & Radvansky 1998)
N_CELLS, D_ENT = 20, 128
SPACE_SUP = False    # Stage 92b: the map is taught - for path questions the answer's moves give the displacement it should read (training answers only)
MOVES = {"n": (0.0, 1.0), "s": (0.0, -1.0), "e": (1.0, 0.0), "w": (-1.0, 0.0)}
SPACE = False        # Stage 92: a spatial map - things are placed in 2-D so that the stated relations agree (path integration)
ROLES = False        # Stage 90b: role-aware recall - read one word of the recalled event by its role in the sentence
SEM = False          # Stage 90a: word meaning from the semantic cortex (scripts/semantic_cortex.py) joined to every word
D_SEM = 128
REL = 0              # Stage 102: a relational step - every ordered pair of recalled facts (with the question) goes through one shared
                     # network and the results are summed (Santoro et al. 2017; Palm et al. 2018). 1 = after recall, into the answer;
                     # 2 = also between recall steps, so what one pair implies can steer the next recall (three-fact chains)
                     # 3 = (Stage 102b) as 1, but each fact is a structured triple - three words of the recalled sentence read by
                     #     learned role slots (e.g. thing / relation / other thing) - instead of a bag of its words, so who is
                     #     left of whom survives into the pair step
D_REL = 128
DAYSTAMP = False     # Stage 100b: every stored event carries how many days ago it happened; recall can ask for an age
                     # (a "when" code, like hippocampal time cells / the lateral entorhinal time signal)
SPEAK = False        # Stage 105: answer in a whole sentence VEGA builds word by word (a small speech network, Broca's role),
                     # and read its own sentence back to check it carried the answer (inner speech)
KNOW = False         # Stage 105 step 2: a familiarity check - does memory hold anything about this question at all? (recognition,
                     # the perirhinal "have I met this?" signal) - so "i do not know" can be checked against memory
MONITOR = False      # Stage 105 step 2: inner speech - VEGA reads back what it said and learns to understand it as it meant it
WM_SLOTS = 0         # Stage 106a: prefrontal working memory as separate slots; a basal-ganglia-like gate picks which slot each new
                     # thought goes into, or none (PBWM, O'Reilly & Frank 2006), and the slots are read by attention
SMALL = float(os.environ.get("SMALL", 0))   # Stage 127: a small learner brain - the memory network's own widths (prefrontal P, gist and role D, working-memory
                     # slots, the answer / loop / speech hidden layers) times SMALL; the reader (language cortex) is shared and unchanged. 0 / unset: full size
D_SLOT = 128 if not SMALL else max(8, round(128 * SMALL))
HID = 256 if not SMALL else max(8, round(256 * SMALL))   # (Stage 127) the hidden width of the answer head, the big loop and speech
THINK = False        # Stage 106b: thinking in steps - after each recall, Broca's area says the recalled fact silently, the reader
                     # understands it, and that understanding steers the next recall (inner speech as a working tool)
CONCLUDE = False     # Stage 106c: after its recollection thoughts (one after every recall) VEGA forms a conclusion sentence by
                     # attending to its own thoughts and the question, reads it, and the answer is drawn from what it understood
# Stage 117: optional extra depth in the reasoning core (all 0 = off: earlier stages reproduce exactly). Every new layer is residual,
# x + f(x), with f's output layer at zero, so a warm-started network answers exactly as before until training moves it.
DEEP_PFC = int(os.environ.get("DEEP_PFC", 0))       # k layers on the prefrontal state after every thought, each also reading the question
DEEP_DEC = int(os.environ.get("DEEP_DEC", 0))       # k layers between the answer head's two layers (on its 256 hidden units)
DEEP_REENT = int(os.environ.get("DEEP_REENT", 0))   # k layers inside the re-entry loop that turns each recall into a cue for the next


def fix_keys(sd):                                                                              # Stage 110: the map's reader was renamed sp_out -> map_out
    return {("map_out." + k[len("sp_out."):] if k.startswith("sp_out.0.") else k): v for k, v in sd.items()}


def conclusion(q, ans):
    """Stage 106c: the conclusion sentence for a bAbI question (life questions carry their own in "say")"""
    q, a = list(q), list(ans)
    if q[:2] == ["where", "is"]: return q[2:] + ["is", "in", "the"] + a
    if q[:2] == ["where", "was"] and "before" in q: i = q.index("before"); return q[2:i] + ["was", "in", "the"] + a + q[i:]
    if q[:2] == ["where", "will"]: return q[2:-1] + ["will", "go", "to", "the"] + a
    if q[:2] == ["what", "is"] and q[-1] in ("of",) and q[2] == "the" and q[-2] != "afraid": return q[2:4] + ["is"] + q[4:] + ["the"] + a
    if q[:2] == ["what", "is"] and q[2] in ("north", "south", "east", "west"): return ["the"] + a + ["is"] + q[2:]
    if q[:2] == ["what", "did"] and "give" in q: return [q[2], "gave", "the"] + a + q[4:]
    if q[:2] == ["who", "gave"] or q[:2] == ["who", "received"]: return a + q[1:]
    if q[:2] == ["who", "did"] and "give" in q: return [q[2], "gave"] + q[4:-1] + ["to"] + a
    if q[:3] == ["how", "many", "objects"]: return [q[4], "is", "carrying"] + a + ["objects"]
    if q[:2] == ["what", "is"] and q[-1] == "carrying": return [q[2], "is", "carrying"] + a
    if q[:2] == ["what", "is"] and q[-2:] == ["afraid", "of"]: return [q[2], "is", "afraid", "of"] + a
    if q[:2] == ["what", "color"]: return [q[3], "is"] + a
    if q[:2] == ["how", "do"]: return ["go"] + a
    if q[:2] == ["why", "did"]: return [q[2], "was"] + a
    if q[0] in ("is", "does"): return a                           # yes / no / maybe
    return ["it", "is"] + a


CHECK = False        # Stage 108b: a learned check of the two-thought answer (confidence + does the answer match what was recalled)
SEQ = False          # Stage 107: time-ordered recall - each recall can ask for the event before / after the one just recalled, and
                     # the one *just* before / after it, counted in events (CA3's chaining of one moment to the next), not as a
                     # fraction of the whole story (too blurry in a 600-sentence life)
LIFE = os.environ.get("LIFE", "")   # Stage 100: train and test on VEGA's life - "floor" (working window only) or "store" (every episode kept)
# Stage 118: one network for bAbI and VEGA's life (both off by default: earlier stages reproduce exactly)
LIFE_MIX = os.environ.get("LIFE_MIX", "")             # "store"/"floor": the life kinds join bAbI as tasks 31-35, one answer list; each batch is all
                                                      # life or all bAbI (life batches read words <-> events by index, the map included)
DAY_SUP = float(os.environ.get("DAY_SUP", 0))         # > 0: the day head is taught the age a question asks for ("three days ago" -> 3), this weight
LIFE_SHARE = float(os.environ.get("LIFE_SHARE", 0))   # > 0: with LIFE_MIX, this share of task batches is life (else: the life tasks' summed --prio weights)
DAY_RECALL = bool(int(os.environ.get("DAY_RECALL", 0)))  # Stage 119: the day head's reading steers recall - every thought favours the latest sentence at or
                                                      # before the asked-for day (learned gains, start at 0: a warm start recalls exactly as before)
P_WORLD, P_PASS = 0.15, 0.25                                             # share of training batches (ASSUMED)
QK_AGE = os.environ.get("QKINDS") == "more" and os.environ.get("AGE_READ", "1") != "0"   # Stage 120 (scripts/qkinds.py, "when did ..."): the recalled events' day stamps reach the answer
# Stage 120: a perspective gate (all off by default: earlier stages reproduce exactly). "Where will A look?" / "where does A think B looks?" -
# recall leans on what A (and B) saw; who saw each sentence comes from the story's rooms (scripts/witness.py); gains start at 0
PERSPECTIVE = bool(int(os.environ.get("PERSPECTIVE", 0)))
PERSP_SUP = float(os.environ.get("PERSP_SUP", 1))     # weight of teaching the "does the question ask what 0 / 1 / 2 people saw?" head (label: the question's form)
PERSP_WIT = float(os.environ.get("PERSP_WIT", 0))     # > 0: a witness head learns who saw each sentence from VEGA's own memory (taught by the rooms), this weight
PERSP_SRC = os.environ.get("PERSP_SRC", "rule")      # "head": the gate reads the witness head's guesses, not the rooms (tests: does the skill stand alone?)
PERSP_FIX = os.environ.get("PERSP_FIX", "")          # tests: the gate by rule at this fixed gain (the kind from the question's form, nothing learned)
_PSP = [None]                                         # Stage 120: (kind, who saw each sentence) of the latest batch (set by batch(), read by forward)
P_WORLD, P_PASS = 0.15, 0.25                                            # share of training batches (ASSUMED)
# Stage 117: optional extra depth on the memory side (all 0 = off: earlier stages reproduce exactly). Every new layer is residual, x + g f(x),
# with its gain g at zero, so a warm-started network answers exactly as before until training moves it.
DEEP_KEY = int(os.environ.get("DEEP_KEY", 0))     # k layers on each word's stored key (EC -> DG). Still a function of the word alone, so Stage 116's
                                                  # once-per-distinct-word coding holds; cues and candidates pass the same layers (one key space)
DEEP_CUE = int(os.environ.get("DEEP_CUE", 0))     # k layers on what each thought looks for: the cue, reshaped by the prefrontal state
DEEP_TIME = int(os.environ.get("DEEP_TIME", 0))   # k hidden layers under the time heads (recency, before / after, day stamp), reading the state and the question
# Stage 120: answers copied from memory (both off by default: earlier stages reproduce exactly)
COPY = bool(int(os.environ.get("COPY", 0)))           # the answer may be any stored word: a pointer over the memory's word positions, mixed with the answer
COPY_QIN = bool(int(os.environ.get("COPY_QIN", 0)))   # Stage 143 (Andrew, 27 Dec 2026): the pointer also learns how much to trust a stored word the question already says
TRAIN_SEED = int(os.environ.get("TRAIN_SEED", 0))   # Stage 145 (Andrew, 29 Dec 2026: seeds of one VEGA): > 0 changes only the lesson order and training draws;
                                                       # --seed also picks the reader and the stories, so a warm start would meet a different VEGA
                                                      # list by a learned gate (shut at the start: a warm start answers as before); speech gets a copy switch
NOVEL = bool(int(os.environ.get("NOVEL", 0)))         # people and pets get made-up names the reader never read: in training (NOVEL_SHARE of lives / stories) and a test
NOVEL_SHARE = float(os.environ.get("NOVEL_SHARE", 0.5))
WIKI_QA = bool(int(os.environ.get("WIKI_QA", 0)))     # Stage 126: kinds 61-62 - real Simple English Wikipedia pages, cloze questions answered by copying (scripts/wiki_qa.py)
TEACH_GOLD = int(os.environ.get("TEACH_GOLD", 0))    # Stage 127: 1 = items a small brain taught also learn the page's own answer and source (default: only the teacher's)
WIKI_SHARE = float(os.environ.get("WIKI_SHARE", 0))  # Stage 127: > 0 (with --mix): this share of task batches is wiki reading, the rest the other tasks
_CP = [None]                                          # Stage 120: (ids of the stored words, which of them the answer list holds), set by batch(), read by forward


# Stage 99 --aug: words that can be swapped for one another without changing what a story means
AUG_WOMEN = "emily gertrude jessica julie lily mary sandra winona".split()                 # renamed only within a gender, so "she" / "he" still fit
AUG_MEN = "antoine bernhard bill brian daniel fred greg jason jeff john julius sumit yann".split()
AUG_PLACES = "bathroom bedroom garden hallway kitchen office cinema park school".split()
AUG_OBJECTS = "apple football milk".split()
AUG_COLOURS = "gray green white yellow".split()
AUG_SKIP = {20}                                                                       # motives: hungry -> kitchen is world knowledge, not a name
PRIO_EVERY = int(os.environ.get("PRIO_EVERY", 4000))                                  # steps between re-weighting tasks by error (--prio)


def load_task(path):
    items, sents, ids = [], [], []
    for line in open(path):
        n, rest = line.split(" ", 1); n = int(n)
        if n == 1: sents, ids = [], []
        if "\t" in rest:
            q, ans, sup = rest.rstrip("\n").split("\t")
            kept, kid = sents[-MAX_SENT:], ids[-MAX_SENT:]; pos = {i: j for j, i in enumerate(kid)}; want = [int(x) for x in sup.split()]
            items.append(dict(sents=kept, q=HB.words(q), ans=tuple(HB.words(ans.replace(",", " "))),
                              supp=[pos[x] for x in want] if all(x in pos for x in want) else None))     # None: a supporting sentence was cut off
        else:
            sents.append(HB.words(rest)); ids.append(n)
    return items


def load_all():
    tasks = {}
    for f in sorted(os.listdir(os.path.join(HB.BABI, "en-10k"))):
        m = re.match(r"qa(\d+)_(.+)_train.txt", f)
        if not m: continue
        tasks[int(m.group(1))] = dict(name=f"qa{m.group(1)}_{m.group(2)}", train=load_task(os.path.join(HB.BABI, "en-10k", f)),
                                      test=load_task(os.path.join(HB.BABI, "en", f.replace("_train", "_test"))))
    if os.environ.get("CHAIN_DIR"):                                                       # Stage 109: nested containers, 1-5 recalls in training, 6 in test
        cd = os.environ["CHAIN_DIR"]; tasks[21] = dict(name="qa21_nested-containers", train=load_task(os.path.join(cd, "en-10k", "qa21_nested-containers_train.txt")),
                                                        test=load_task(os.path.join(cd, "en", "qa21_nested-containers_test.txt")))
    if os.environ.get("TOMI_DIR"):                                                        # Stage 115: ToMi (Le et al. 2019) - who believes what (Sally-Anne), balanced
        td = os.environ["TOMI_DIR"]; tr = load_task(os.path.join(td, "en-10k", "qa22_tomi_train.txt")); te = load_task(os.path.join(td, "en", "qa22_tomi_test.txt"))
        kinds = [l.strip().split(",")[-2:] for l in open(os.path.join(td, "en", "qa22_tomi_test.trace")) if l.strip()]
        assert len(kinds) == len(te), (len(kinds), len(te))
        for it in tr + te: it["supp"] = None                                              # ToMi's third column is not a supporting fact: no recall step is taught
        for it, (qk, sk) in zip(te, kinds): it["tomi"] = (qk, sk)
        tasks[22] = dict(name="qa22_tomi", train=tr, test=te)
    if LIFE_MIX:                                                                          # Stage 118: VEGA's life kinds (scripts/stage100.py) as tasks 31-35
        import stage100 as S100
        tasks.update({30 + k: t for k, t in S100.load(LIFE_MIX)[0].items()})
    allc = sorted({it["ans"] for t in tasks for it in tasks[t]["train"]})              # ONE answer list for all tasks (AUDIT 64)
    for t in tasks:
        for it in tasks[t]["train"] + tasks[t]["test"]: it["cands"] = allc; it["y"] = allc.index(it["ans"]) if it["ans"] in allc else -1
    return tasks, allc


def widen_hops(sd0, own, bad, h0):
    """Stage 140 (Andrew, 21 Dec 2026: "train the longer-thinking version"): carry a network trained with h0 thought slots
    into one with more (HOPS). Every weight the h0 slots had keeps its place; the new slots start silent (zero weights in, the
    answer mix leans away from them), so the widened network answers as before until training teaches it to use them."""
    import torch
    H1 = HOPS; dh = H1 - h0; sd0 = dict(sd0); done = []
    for k in bad:
        o, n = sd0[k], own[k]
        if k in ("mix.weight", "mix.bias"):                                       # rows: NR blocks of h0 thoughts, then the decoder (+ entities)
            extra = 1 + (1 if ENTITIES else 0); NR = (o.shape[0] - extra) // h0; w = torch.zeros_like(n)
            for b in range(NR): w[b * H1:b * H1 + h0] = o[b * h0:(b + 1) * h0]
            w[NR * H1:] = o[NR * h0:]
            if k == "mix.bias":
                for b in range(NR): w[b * H1 + h0:(b + 1) * H1] = o[:NR * h0].min() - 2.0
        elif k == "dec.0.weight":                                                 # columns: st, q | NR * h0 recalls of E | h0 counts | the rest
            PH = own["pfc0.weight"].shape[0] + own["pfc0.weight"].shape[1]; NR = (own["mix.weight"].shape[0] - 1 - (1 if ENTITIES else 0)) // H1
            E = ((n.shape[1] - o.shape[1]) // dh - 1) // NR; w = torch.zeros_like(n); w[:, :PH] = o[:, :PH]
            for i in range(NR * h0):
                b, j = divmod(i, h0); w[:, PH + (b * H1 + j) * E:PH + (b * H1 + j + 1) * E] = o[:, PH + i * E:PH + (i + 1) * E]
            c0, c1 = PH + NR * h0 * E, PH + NR * H1 * E; w[:, c1:c1 + h0] = o[:, c0:c0 + h0]; w[:, c1 + H1:] = o[:, c0 + h0:]
        elif k in ("recw.weight", "recw.bias"):                                   # rows: everything recognised, then one gain per thought
            w = torch.zeros_like(n); w[:1 + h0] = o
        elif k == "know.0.weight":                                                # columns: 3 per thought, then 16 from the question
            w = torch.zeros_like(n); w[:, :3 * h0] = o[:, :3 * h0]; w[:, 3 * H1:] = o[:, 3 * h0:]
        elif k == "age_read.weight":                                              # columns: 30 days per thought
            w = torch.zeros_like(n); w[:, :30 * h0] = o
        else: continue
        assert w.shape == n.shape, (k, w.shape, n.shape); sd0[k] = w; done.append(k)
    print("widened from", h0, "to", H1, "thoughts:", done, flush=True)
    return sd0, [k for k in bad if k not in done]


def narrow_init(sd0, own, bad):
    """Stage 127 (SMALL): carry a wider network's weights into a narrower one by weight selection (the leading units of each
    width; Xu et al. 2024, "Initializing models with larger ones"). Only dimensions that are one pure width are cut: 256 -> P
    or HID, 128 -> D or D_SLOT, 768 -> 3 x P / HID (a GRU's three gates, each cut alone). A dimension that joins several
    parts (e.g. P + H) has no safe cut, so that tensor starts fresh. Returns (weights to load, names not carried over)."""
    import torch
    sd, left, fit = dict(sd0), [], {256: (P_S := max(8, round(256 * SMALL))), 128: max(8, round(128 * SMALL)), 768: 3 * P_S}
    for k in bad:
        a, b = sd0[k], own[k]
        if a.dim() != b.dim() or any(x != y and (x not in fit or fit[x] != y) for x, y in zip(a.shape, b.shape)): left.append(k); del sd[k]; continue
        t = a
        for d, (x, y) in enumerate(zip(a.shape, b.shape)):
            if x == y: continue
            t = torch.cat([c.narrow(d, 0, y // 3) for c in t.chunk(3, d)], d) if x == 768 else t.narrow(d, 0, y)
        sd[k] = t.clone()
    n_c = sum(sd[k].numel() for k in bad if k in sd); n_o = sum(v.numel() for v in own.values())
    print(f"small brain: {len(bad) - len(left)} of {len(bad)} resized tensors cut from the full network; weights carried over: "
          f"{sum(v.numel() for k, v in sd.items() if k in own and k not in bad) + n_c} of {n_o}", flush=True)
    return sd, left


def item_ids(its):                                                                       # Stage 118: a fingerprint of each question and what it sees, so a
    import zlib                                                                          # teacher's saved answers are checked to line up with the student's stories
    return np.array([zlib.crc32(repr((it.get("lref"), it.get("day"), len(it["sents"]), list(it["q"]), tuple(it["ans"]))).encode()) for it in its], np.int64)


def split(words, ends):
    out, a = [], 0
    for e in ends: out.append(list(map(str, words[a:e + 1]))); a = e + 1
    return out


def world_item(it, rng=None):
    q, c, _ = HP.query_of(it); cands = [(str(w),) for w in c]; y = 0
    if rng is not None:
        o = rng.permutation(len(cands)); cands = [cands[k] for k in o]; y = int(np.nonzero(o == 0)[0][0])
    return dict(sents=split(it["story"], it["ends"]), q=list(map(str, q)), cands=cands, y=y, supp=None)


def world_batch(rng, n, names=None):
    out = []
    while len(out) < n:
        it = W.question(rng, *W.story(rng, names or W.NAMES, W.OBJECTS, W.PLACES, int(rng.integers(4, 19))), W.PLACES, ("carried", "who_has", "where_person", "carried")[len(out) % 4])
        if it: out.append(world_item(it, rng))
    return out


def passage_item(it):
    return dict(sents=split(it["story"], it["ends"]), q=it["q"], cands=[tuple(c) for c in it["cands"]], y=it["y"], supp=None, sent=it["sent"], pos=it["pos"])


def spell_code(w, n):                                                                        # Stage 120: a word's letter trigrams ("#fl", "flu", ...), each a fixed
    import zlib                                                                              # random vector (numpy, seeded by the trigram: the numpy port makes the same), summed, unit length
    t = "#" + w + "#"; v = sum(np.random.default_rng(zlib.crc32(t[i:i + 3].encode())).standard_normal(n) for i in range(len(t) - 2))
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def novel_names(n, part, known):                                                             # Stage 120: made-up names (part 0: training, 1: test - never the same word)
    import zlib
    r = np.random.default_rng(120 + part); out = []
    on, vo = "b bl br d dr f fl fr g gl gr k kl l m n p pl pr qu r s sk sl sn sp st t tr v w z".split(), "a e i o u oo ee ai ou".split()
    co, end = "b ck d ff g k l m n nk p r sh t x z".split(), ["", "", "le", "et", "o", "y", "in", "ix", "wick", "nut", "ora", "elle"]
    while len(out) < n:
        w = "".join(str(r.choice(on)) + str(r.choice(vo)) for _ in range(int(r.integers(1, 3)))) + str(r.choice(co)) + str(r.choice(end))
        if len(w) >= 4 and w not in known and w not in out and zlib.crc32(w.encode()) % 2 == part: out.append(w)
    return out


def build(M, seed):
    torch = M.torch; nn = torch.nn; torch.manual_seed(8900 + seed); H = getattr(M, "H", 320); E = M.m.e.base.embedding_dim + (D_SEM if SEM else 0); P, D = (256, 128) if not SMALL else (max(8, round(256 * SMALL)), max(8, round(128 * SMALL))); NR = 2 if ROLES else 1

    class Deep(nn.Module):                                                                         # Stage 117: x + g * f([x, context]); the gain g starts at 0
        def __init__(s, din, dh, dout):                                                            # (ReZero, Bachlechner et al. 2020: enters gently - a zeroed
            super().__init__(); s.f = nn.Sequential(nn.Linear(din, dh), nn.Tanh(), nn.Linear(dh, dout)); s.g = nn.Parameter(torch.zeros(1))   # output matrix grew too fast under Adam)

        def forward(s, x, *ctx): return x + s.g * s.f(torch.cat((x,) + ctx, -1))

    class EventMemory(nn.Module):
        def __init__(s):
            super().__init__()
            s.wk = nn.Linear(E, D_KEY); s.pp = nn.Linear(D_KEY, N_DG)                              # EC -> DG / CA3 key (as Stage 75)
            s.ksal = nn.Linear(H, 1); s.sal = nn.Linear(E, 1); s.sproj = nn.Linear(H, D)           # key strength (role), importance, event gist
            s.pfc0 = nn.Linear(H, P); s.pfc = nn.GRUCell((1 + NR) * E + D + (D_REL if REL == 2 else 0), P)                             # prefrontal working memory
            s.cue_q = nn.Linear(P, E); s.qs = nn.Linear(P, D); s.tw = nn.Linear(P, 3)              # cue word, gist cue, time (recency / before / after)
            s.beta = nn.Parameter(torch.tensor(10.0)); s.temp = nn.Parameter(torch.tensor(5.0))
            s.reent = nn.Sequential(nn.Linear(E + P, HID), nn.Tanh(), nn.Linear(HID, E))           # big loop (Stage 84); starts as a copy
            s.mix = nn.Linear(H, NR * HOPS + 1 + (1 if ENTITIES else 0)); s.dec = nn.Sequential(nn.Linear(P + H + NR * HOPS * E + HOPS + 1 + (64 if SPACE else 0) + (D_ENT if ENTITIES else 0) + (D_REL if REL else 0), HID), nn.Tanh(), nn.Linear(HID, E))
            if ROLES: s.hproj = nn.Linear(H, D); s.rq = nn.Linear(P + E, D)                          # a word's role (from its context) / the role asked for
            if SPACE:                                                                              # entorhinal-like map (MODEL)
                s.sp_h = nn.Linear(H, D); s.sp_u = nn.Parameter(torch.randn(2, D) * 0.1)             # which two things a sentence relates (by role)
                s.sp_d = nn.Linear(H, 2); s.sp_g = nn.Linear(H, 1)                                   # the displacement it states; whether it is spatial at all
                s.sp_q = nn.Linear(H, 2 * E); s.map_out = nn.Sequential(nn.Linear(10, 64), nn.Tanh())  # the two things asked about; what is read off the map (was sp_out: clashed with speech)
                with torch.no_grad(): s.sp_g.bias.fill_(-2.0)                                        # sentences are not spatial until learned otherwise
                s.register_buffer("dirs", torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]))
            if ENTITIES:                                                                           # the state of the story, kept up while reading (MODEL)
                s.en_keys = nn.Parameter(torch.randn(N_CELLS, D_ENT) * 0.1); s.en_s = nn.Linear(H + E, D_ENT)   # what each cell is about; a sentence as read
                s.en_U = nn.Linear(D_ENT, D_ENT, bias=False); s.en_V = nn.Linear(D_ENT, D_ENT, bias=False); s.en_W = nn.Linear(D_ENT, D_ENT, bias=False); s.en_a = nn.PReLU()
                s.en_q = nn.Linear(H, D_ENT); s.en_o = nn.Sequential(nn.Linear(2 * D_ENT, D_ENT), nn.PReLU()); s.en_e = nn.Linear(D_ENT, E)
            if REWARD: s.critic = nn.Linear(H, 1)                                                  # expected success, from the question
            s.recw = nn.Linear(H, HOPS + 1)                                                        # recognition gains; start at zero
            with torch.no_grad():
                s.reent[2].weight.zero_(); s.reent[2].bias.zero_(); s.recw.weight.zero_(); s.recw.bias.zero_(); s.tw.weight.zero_(); s.tw.bias.zero_()
            g = torch.Generator().manual_seed(89 + seed); s.register_buffer("dg", torch.randn(D_KEY, N_DG, generator=g) / D_KEY ** 0.5)
            if WM_SLOTS:                                                                           # Stage 106a (created late: everything above starts as before)
                din = (1 + NR) * E + D + (D_REL if REL == 2 else 0)
                s.wm_in = nn.Linear(din, D_SLOT); s.wm_gate = nn.Linear(P + D_SLOT, WM_SLOTS + 1); s.wm_q = nn.Linear(P, D_SLOT); s.wm_out = nn.Linear(D_SLOT, P)
                with torch.no_grad(): s.wm_out.weight.zero_(); s.wm_out.bias.zero_()           # reads nothing until learned: starts as today's VEGA
            if THINK:
                s.think_in = nn.Linear(H, P)
                with torch.no_grad(): s.think_in.weight.zero_(); s.think_in.bias.zero_()        # thoughts change nothing until learned
            if CONCLUDE:
                s.conc_proj = nn.Linear(H, E); s.conc_gain = nn.Parameter(torch.zeros(1))      # the conclusion's say in the answer starts at zero
            if SEQ:
                s.seq_w = nn.Linear(P, 4)
                with torch.no_grad(): s.seq_w.weight.zero_(); s.seq_w.bias.zero_()              # no effect until learned
            if CHECK: s.chk_q = nn.Linear(H, 16); s.chk = nn.Sequential(nn.Linear(3 + 1 + 2 * HOPS + 16, 64), nn.Tanh(), nn.Linear(64, 1))   # anterior cingulate: is this answer right?
            if KNOW: s.know_q = nn.Linear(H, 16); s.know = nn.Sequential(nn.Linear(3 * HOPS + 16, 64), nn.Tanh(), nn.Linear(64, 1))
            if SPEAK:                                                                              # Stage 105 (created late: everything above starts as before)
                C = P + E + H; s.sp_init = nn.Linear(C, HID); s.sp_c = nn.Linear(C, E); s.sp_cell = nn.GRUCell(3 * E, HID)
                s.sp_out = nn.Linear(HID + E, E); s.sp_att = nn.Linear(HID, E)   # attention over the words just heard (lets it repeat "the bell")
                s.sp_scale = nn.Parameter(torch.tensor(5.0)); s._vt = (0, None)
            if DAYSTAMP:                                                                           # Stage 100b (created late: everything above starts as before)
                s.day_t = nn.Linear(P, 1); s.day_w = nn.Linear(P, 4)
                with torch.no_grad(): s.day_w.weight.zero_(); s.day_w.bias.zero_()                 # no effect until learned
            if REL:                                                                                # Stage 102 (created last: everything above starts as before)
                s.rel_q = nn.Linear(H, 64); s.rel_g = nn.Sequential(nn.Linear(2 * (3 if REL == 3 else NR) * E + 64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, D_REL))
                s.rel_f = nn.Sequential(nn.Linear(D_REL, D_REL), nn.ReLU(), nn.Linear(D_REL, D_REL))
                if REL == 3: s.rel_u = nn.Parameter(torch.randn(3, D) * 0.1)                          # three role slots, read from the reader's context
            if RECENT_CUE: s.rec_bias = nn.Parameter(torch.zeros(4))                                 # Stage 110 (created last): found 0, 1, 2, 3+ thoughts ago
            if PONDER_COST:                                                                        # Stage 110: stop or think on, from the working memory and question
                s.halt = nn.Linear(P + H, 1)
                with torch.no_grad(): s.halt.weight.zero_(); s.halt.bias.fill_(float(np.log(PONDER_COST / (1 - PONDER_COST))))   # starts at the prior's rate
            if TRIAL: s.trial_chk = nn.Sequential(nn.Linear(P + H + 6, 64), nn.Tanh(), nn.Linear(64, 1))   # Stage 111 (created last): is this try right?
            for nm, k, din, dh, dout in (("deep_key", DEEP_KEY, D_KEY, 256, D_KEY), ("deep_cue", DEEP_CUE, E + P, 256, E), ("deep_time", DEEP_TIME, P + H, 128, P)):
                if k: setattr(s, nm, nn.ModuleList([Deep(din, dh, dout) for _ in range(k)]))     # Stage 117 (created last: all else starts as before)
            if DAY_RECALL:                                                                         # Stage 119 (created last, zeros, no random draws: all else starts as before)
                s.day_rw = nn.Parameter(torch.zeros(2, P)); s.day_rb = nn.Parameter(torch.full((2,), float(os.environ.get("DAY_RECALL_B0", 0))))   # DAY_RECALL_B0: start both gains here (0 = answers exactly as before)   # gains: [shut out younger than asked, prefer the closest older]
            if QK_AGE and DAYSTAMP: s.age_read = nn.Linear(30 * HOPS, E); nn.init.zeros_(s.age_read.weight); nn.init.zeros_(s.age_read.bias)   # Stage 120 (created last, zeros: a warm start answers as before)
            if COPY:                                                                               # Stage 120 (created last: all else starts as before)
                s.cp_k = nn.Linear(H + E, D); s.cp_q = nn.Linear(P + E + H, D); s.cp_r = nn.Parameter(torch.ones(3))   # pointer: each stored word in context / what is looked for / priors
                s.cp_g = nn.Linear(P + H + E + 2, 1); s.cp_sg = nn.Parameter(torch.zeros(1)); s._sc = {}   # the gate (copy or the list); the spelling code's gain
                if SPEAK: s.sp_cp = nn.Linear(HID + E, 1)                                          # speech: say the answer word here
                if COPY_QIN: s.cp_qg = nn.Parameter(torch.zeros(1))                                # Stage 143: gain on "the question already says this word" (0: as before)
                with torch.no_grad():                                                              # gate and switch shut (weights 0, bias -0.8, read x10: -8): the list wins, speech
                    for m_ in [s.cp_g] + ([s.sp_cp] if SPEAK else []): m_.weight.zero_(); m_.bias.fill_(-0.8)   # as before (x10: they open in hundreds of steps, not thousands)
            if PERSPECTIVE:                                                                        # Stage 120 (created last, zeros: all else starts as before)
                s.persp_kw = nn.Parameter(torch.zeros(3, H)); s.persp_kb = nn.Parameter(torch.zeros(3)); s.persp_g = nn.Parameter(torch.full((2,), float(os.environ.get("PERSP_B0", 0))))   # PERSP_B0: start the gains here (0 = answers exactly as before; 0.1 = penalty 3, enough by the rule check)   # kind head; gate gains (1 person, 2)
                if PERSP_WIT:                                                                      # the witness head (its random start is drawn aside: the global stream is untouched)
                    with torch.random.fork_rng(devices=[]): s.persp_wq = nn.Linear(H, 2 * E); s.persp_wr = nn.GRU(D + 2, 32, batch_first=True, bidirectional=True); s.persp_wo = nn.Linear(64, 2)

        def day_order(s, age, smask):
            """Stage 119: a sentence's age with its place in its day: age + 0.5 * (share of its day still to come), so the day's last
            sentence reads its whole-day age and the days stay 0.5 apart (a cut at the asked day - 0.25 falls between two days)"""
            with torch.no_grad():
                B, S = age.shape; ai = age.long().clamp(min=0); A = int(ai.max()) + 1; ip = torch.arange(S, dtype=torch.float32)[None].expand(B, -1); v = smask > 0
                Lg = torch.full((B, A), -1.0).scatter_reduce(1, ai, ip.masked_fill(~v, -1.0), "amax").gather(1, ai)   # last / first sentence of each sentence's day
                Fg = torch.full((B, A), 1e9).scatter_reduce(1, ai, ip.masked_fill(~v, 1e9), "amin").gather(1, ai)
                return age + 0.5 * ((Lg - ip) / (Lg - Fg + 1).clamp(min=1)).clamp(0, 1) * v

        def perspective(s, q, qe, lm, es, mask, ssum, smask, per_event):
            """Stage 120: how far each sentence is held back from recall because the person asked about did not see it (B, S): 30 x (gain for
            one person x the kind head's belief that the question is about one person's view x not seen by A, the same for two people with
            "not seen by both"). Exactly 0 while the gains are 0. PERSP_FIX: the kind by rule, both gains fixed (the before-training check)"""
            B, S = smask.shape; ok = _PSP[0] is not None and tuple(_PSP[0][1].shape) == (B, 2, S)
            kind, W = _PSP[0] if ok else (torch.zeros(B, dtype=torch.long), torch.ones(B, 2, S)); s.persp_kind, s.persp_Wr, s.persp_m = kind, W, smask
            s.persp_lg = 10 * (q @ s.persp_kw.T + s.persp_kb)                                     # (x 10, x 30 below: zero starts that move at a useful pace under Adam)
            if PERSP_WIT:                                                                          # witness head: who the question names (attention over its words),
                Ed = qe.shape[-1]; pv = torch.einsum("brl,ble->bre", torch.softmax((qe[:, None] * s.persp_wq(q).view(B, 2, Ed)[:, :, None]).sum(-1) / Ed ** 0.5 + lm[:, None], -1), qe)
                cs = torch.einsum("bte,bre->brt", es / (es.norm(dim=-1, keepdim=True) + 1e-6), pv / (pv.norm(dim=-1, keepdim=True) + 1e-6))   # which sentences name them,
                x = torch.cat([ssum.detach(), torch.stack([per_event(torch.exp(10 * (cs[:, r] - 1)) * mask) for r in (0, 1)], -1)], -1)       # read through the story both ways
                pk = nn.utils.rnn.pack_padded_sequence(x, smask.sum(1).long().clamp(min=1), batch_first=True, enforce_sorted=False)
                s.persp_wl = s.persp_wo(nn.utils.rnn.pad_packed_sequence(s.persp_wr(pk)[0], batch_first=True, total_length=S)[0]).transpose(1, 2)
                if PERSP_SRC == "head": W = torch.sigmoid(s.persp_wl)
            p, g = (torch.nn.functional.one_hot(kind, 3).float(), torch.full((2,), float(PERSP_FIX))) if PERSP_FIX else (torch.softmax(s.persp_lg, -1), s.persp_g)
            return 30 * (g[0] * p[:, 1:2] * (1 - W[:, 0]) + g[1] * p[:, 2:3] * (1 - W[:, 0] * W[:, 1]))

        def relate(s, objs, q):
            """Relational step: g(o_i, o_j, q) for every ordered pair of recalled facts, summed, then f."""
            o = torch.stack(objs, 1); B, K, _ = o.shape; qq = s.rel_q(q)
            pairs = torch.cat([o[:, :, None].expand(-1, -1, K, -1), o[:, None].expand(-1, K, -1, -1), qq[:, None, None].expand(-1, K, K, -1)], -1)
            return s.rel_f(s.rel_g(pairs).sum((1, 2)) / K)

        def vocab_table(s):
            """the reader's own word vectors, for every word it knows (grows when new words are met)"""
            n = len(M.itos)
            if s._vt[0] != n:
                with torch.no_grad(): t = M.m.e(torch.arange(n)[None])[0]
                s._vt = (n, t / (t.norm(dim=-1, keepdim=True) + 1e-6))
            return s._vt[1]

        def spell(s, ids):
            """Stage 120: a fixed letter-trigram code for the words the reader never learned (its Spell embedding gives them the shared <unk> unit plus
            their last 1-3 letters only, so "tavrick" = "grumwick"); scaled by a learned gain that starts at 0. Known words: nothing added."""
            V0 = getattr(M, "V", None); nov = ids >= (V0 or 10 ** 9)
            if not bool(nov.any()): return 0.0
            if "scale" not in s._sc:
                with torch.no_grad(): s._sc["scale"] = float(M.m.e(torch.arange(4, V0)[None])[0].norm(dim=-1).mean())
            u, inv = torch.unique(ids[nov], return_inverse=True); Eb = M.m.e.base.embedding_dim
            for i in u.tolist():
                if i not in s._sc: s._sc[i] = torch.from_numpy(spell_code(M.itos[i], Eb) * s._sc["scale"])
            out = torch.zeros(*ids.shape, Eb); out[nov] = torch.stack([s._sc[i] for i in u.tolist()])[inv]
            return s.cp_sg * out

        def hear(s, h):
            """attention over the question's words: what was just said to VEGA"""
            qe, lm = s.heard
            a = torch.softmax((qe * s.sp_att(h)[:, None]).sum(-1) / qe.shape[-1] ** 0.5 + lm, -1)
            return (a[..., None] * qe).sum(1)

        def speech_logits(s, h, ctx, r):
            o = s.sp_out(torch.cat([h, r], -1)); return s.sp_scale * (o / (o.norm(dim=-1, keepdim=True) + 1e-6)) @ s.vocab_table().T

        def speak_loss(s, ctx, ids, fill=None):
            """teacher-forced: ids (B, L) = <s> w1 .. wn </s>, 0 = padding (Stage 120 fill: the answer word's id, 0 = none - the copy switch is taught to fire where it is said)"""
            T = s.vocab_table(); h = torch.tanh(s.sp_init(ctx)); c = s.sp_c(ctx); loss, n = 0.0, 0; r = s.hear(h)
            for t in range(ids.shape[1] - 1):
                h = s.sp_cell(torch.cat([T[ids[:, t]], c, r], -1), h); r = s.hear(h)
                m = ids[:, t + 1] > 0
                if m.any(): loss = loss + torch.nn.functional.cross_entropy(s.speech_logits(h, ctx, r)[m], ids[m, t + 1], reduction="sum"); n += int(m.sum())
                if fill is not None and m.any(): loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(10 * s.sp_cp(torch.cat([h, r], -1))[m, 0], ((ids[:, t + 1] == fill) & (fill > 0)).float()[m], reduction="sum")
            return loss / max(1, n)

        def speak(s, ctx, max_len=14, fill=None):
            """greedy: the words VEGA says (Stage 120 fill: the id of the answer word to say where the copy switch fires, 0 = none)"""
            T = s.vocab_table(); h = torch.tanh(s.sp_init(ctx)); c = s.sp_c(ctx); w = torch.ones(ctx.shape[0], dtype=torch.long); out = []
            done = torch.zeros(ctx.shape[0], dtype=torch.bool); r = s.hear(h)
            for _ in range(max_len):
                h = s.sp_cell(torch.cat([T[w], c, r], -1), h); r = s.hear(h); lg = s.speech_logits(h, ctx, r); lg[:, :2] = -1e9   # never <pad> or <s>
                w = lg.argmax(-1)
                if fill is not None: w = torch.where((s.sp_cp(torch.cat([h, r], -1))[:, 0] > 0) & (fill > 0), fill, w)   # Stage 120: the switch fires: say the answer word
                out.append(w); done = done | (w == 2)
                if done.all(): break
            seqs = []
            for i in range(ctx.shape[0]):
                ws = []
                for t in range(len(out)):
                    k = int(out[t][i])
                    if k == 2: break
                    ws.append(M.itos[k])
                seqs.append(ws)
            return seqs

        def read_thought(s, said):
            """the reader's understanding of an inner sentence: its state after the last word"""
            ws = [w if w else ["nothing"] for w in said]
            x, ob, om = M.batch([dict(words=w) for w in ws])
            with torch.no_grad(): o, _ = M.m(x, ob, om)
            return o[torch.arange(len(ws)), torch.tensor([len(w) for w in ws])]

        def code(s, e):
            k = s.wk(e)
            for b in s._modules.get("deep_key") or (): k = b(k)                                      # Stage 117 DEEP_KEY: a function of the word alone
            a = s.pp(k); d = torch.relu(k @ s.dg); kth = d.topk(int(ACTIVE * N_DG), dim=-1).values[..., -1:]
            d = d * (d >= kth); a = a + d / (d.norm(dim=-1, keepdim=True) + 1e-6); return a / (a.norm(dim=-1, keepdim=True) + 1e-6)

        def role_pool(s, hs, es, sidc, valid, S):
            """Stage 118: the map's two role words of every event (a softmax over each event's own words), by index - the same
            numbers as the (B, 2, S, T) softmax of the dense path, without it (life batches: thousands of words, hundreds of events)"""
            lw = torch.einsum("btd,rd->brt", s.sp_h(hs), s.sp_u); B, R, T = lw.shape; ix = sidc[:, None].expand(-1, R, -1); v = valid[:, None]
            with torch.no_grad(): mx = torch.full((B, R, S), -1e30).scatter_reduce(2, ix, lw.masked_fill(v == 0, -1e30), "amax")   # for exp's sake only
            ex = torch.exp(lw - mx.gather(2, ix)) * v; wt = ex / torch.zeros(B, R, S).scatter_add(2, ix, ex).gather(2, ix).clamp(min=1e-30)
            return torch.zeros(B, R, S, es.shape[-1]).scatter_add(2, ix[..., None].expand(-1, -1, -1, es.shape[-1]), wt[..., None] * es[:, None])

        def forward(s, hs, es, mask, q, qe, qmask, sid, ends, smask, ce, age=None, lifeb=False):
            B, T, _ = hs.shape; S = ends.shape[1]; Ed = es.shape[-1]
            wid = _WID[0]; _WID[0] = None; KU = None; s.day_ta = []
            if (LIFE or not os.environ.get("SLOW_READ")) and not s.training_dropout:            # Stage 100 (Stage 116: bAbI too): a word's key depends only on the word, so code each distinct word once
                if FAST116 and wid is not None and tuple(wid.shape) == (B, T):                    # Stage 116: distinct words found by their ids, not by sorting their vectors
                    uid, inv = torch.unique(wid.reshape(-1), return_inverse=True)
                    first = torch.full((uid.shape[0],), B * T, dtype=torch.long).scatter_reduce(0, inv, torch.arange(B * T), reduce="amin")
                    u = es.reshape(-1, Ed)[first]
                else: u, inv = torch.unique(es.reshape(-1, Ed), dim=0, return_inverse=True)
                KU = s.code(u)
                if FAST116: keys = None; inv2 = inv.reshape(B, T)                                 # Stage 116: match cues against the distinct words, then spread to positions
                else: keys = KU[inv].reshape(B, T, -1)
            else: keys = s.code(es)
            kstr = torch.sigmoid(s.ksal(hs))[..., 0] * mask; imp = torch.sigmoid(s.sal(es))[..., 0] * mask
            if (LIFE and not (SPACE or ENTITIES)) or lifeb:                                     # Stage 100: long lives - word<->event by index, not a dense (S x T) matrix
                sidc = sid.clamp(min=0); valid = (sid >= 0).float(); Mh = None
                per_event = lambda v: torch.zeros(B, S).scatter_add(1, sidc, v * valid)          # = einsum("bst,bt->bs", Mh, v)
                to_words = lambda a: a.gather(1, sidc) * valid                                   # = einsum("bs,bst->bt", a, Mh)
            else:
                Mh = (sid[:, None, :] == torch.arange(S)[None, :, None]).float()                     # event x word membership
                per_event = lambda v: torch.einsum("bst,bt->bs", Mh, v); to_words = lambda a: torch.einsum("bs,bst->bt", a, Mh)
            send = torch.gather(hs, 1, ends[..., None].expand(-1, -1, hs.shape[-1])) * smask[..., None]; ssum = s.sproj(send)
            tpos = (torch.arange(S, dtype=torch.float32)[None] + 1) / smask.sum(1, keepdim=True).clamp(min=1)
            ipos = torch.arange(S, dtype=torch.float32)[None]; taui = (smask.sum(1) - 1).clamp(min=0)   # Stage 107: positions counted in events
            lsm = torch.log(smask + 1e-9); lm = torch.log(qmask + 1e-9)
            if THINK: s.heard = (qe, lm); s.think_ctx, s.think_said = [], []
            st = torch.tanh(s.pfc0(q)); hg = st; slots = torch.zeros(B, max(1, WM_SLOTS), D_SLOT); s.wm_gates = []; tau = torch.ones(B); found, rs, scs, atts, counts, rr = [], [], [], [], [], []; pol = torch.zeros(B); ent = torch.zeros(B)
            if ROLES: hrole = s.hproj(hs); lmask = torch.log(mask + 1e-9)
            objs = []; kf = []; f_at = []; sts = []; halts = []
            pen = s.perspective(q, qe, lm, es, mask, ssum, smask, per_event) if PERSPECTIVE else None   # Stage 120: what the person asked about did not see
            for k in range(max(HOPS, s.n_loop or HOPS)):                                             # Stage 110: a test may let it think past HOPS
                st_prev = st; nt = s.n_think if s.n_think is not None else (None if s.skip is None else HOPS - s.skip.long())   # Stage 108/109: how many thoughts each item may take
                skip_k = nt is not None and k > 0 and bool((k >= nt).any())
                Sq = torch.cat([qe] + [f[:, None] for f in found], 1); Sm = torch.cat([lm] + [torch.zeros(B, 1)] * len(found), 1)
                if RECENT_CUE and found: Sm = Sm + torch.cat([torch.zeros(B, lm.shape[1])] + [s.rec_bias[min(k - 1 - j, 3)].expand(B, 1) for j in f_at], 1)
                cue = (torch.softmax((Sq * s.cue_q(st)[:, None]).sum(-1) / Ed ** 0.5 + Sm, -1)[..., None] * Sq).sum(1)
                for b in s._modules.get("deep_cue") or (): cue = b(cue, st)                              # Stage 117 DEEP_CUE: what this thought looks for
                if keys is None: wm = (KU @ s.code(cue).T).T.gather(1, inv2)                            # (same numbers, without a words x 512 tensor per hop)
                else: wm = torch.einsum("btn,bn->bt", keys, s.code(cue))                             # how well each stored word matches the cue
                sm = per_event(wm * kstr)                                       # ... summed per event: any word recalls it
                tst = st                                                                             # Stage 117 DEEP_TIME: the state the time heads read
                for b in s._modules.get("deep_time") or (): tst = b(tst, q)
                tw = s.tw(tst)
                if DAYSTAMP and age is not None:                                                     # Stage 100b: recall by age in days
                    ta = 30 * torch.sigmoid(s.day_t(tst)); s.day_ta.append(ta[:, 0])                # the age asked for ("two days ago" -> 2)
                    dfe = torch.stack([age / 30, torch.sigmoid(4 * (age - ta + 0.5)),                 # how old; at least that old;
                                       torch.exp(-(age - ta) ** 2), torch.sigmoid(4 * (ta + 0.5 - age))], -1)   # exactly that old; no older
                    tsc = 10 * (dfe * s.day_w(tst)[:, None]).sum(-1)
                    if DAY_RECALL:                                                                   # Stage 119: the latest sentence at or before the day asked for
                        if k == 0: s.day_rg = []; agec = s.day_order(age, smask) if (LIFE or lifeb) else age   # (bAbI in a mix: all age 0 -> the same for every event)
                        x = agec - ta.detach(); g = tst @ s.day_rw.T + s.day_rb; s.day_rg.append(g)       # (the reading itself is taught by DAY_SUP alone)
                        tsc = tsc + 10 * (g[:, :1] * torch.nn.functional.logsigmoid(4 * (x + 0.25)) - g[:, 1:2] * torch.relu(x + 0.25) / 3)
                else: tsc = 0.0
                if SEQ:                                                                              # before / after / just before / just after the anchor
                    dlt = taui[:, None] - ipos                                                      # > 0: earlier than the event just recalled
                    sf = torch.stack([torch.sigmoid(4 * (dlt - 0.5)), torch.sigmoid(4 * (-dlt - 0.5)),
                                      torch.sigmoid(4 * (dlt - 0.5)) * torch.exp(-torch.relu(dlt - 1) / 3),
                                      torch.sigmoid(4 * (-dlt - 0.5)) * torch.exp(-torch.relu(-dlt - 1) / 3)], -1)
                    tsc = tsc + 10 * (sf * s.seq_w(tst)[:, None]).sum(-1)
                gist = torch.bmm(ssum, s.qs(st)[:, :, None])[..., 0] if FAST116 else (ssum * s.qs(st)[:, None]).sum(-1)
                sc = (tsc + s.beta * sm + gist / D ** 0.5 + 10 * tw[:, :1] * tpos
                      + 10 * tw[:, 1:2] * torch.sigmoid(20 * (tau[:, None] - tpos)) + 10 * tw[:, 2:3] * torch.sigmoid(20 * (tpos - tau[:, None])) + lsm)
                if pen is not None: sc = sc - pen                                                    # Stage 120: the perspective gate
                if s.inhibit is not None: sc = sc - 10 * s.inhibit                                   # Stage 108: memories it was told led to a wrong answer
                a = torch.softmax(sc, -1)                                                            # pattern completion over events
                if REWARD:                                                                           # commit to ONE event: explore while learning, the strongest when tested
                    jk = torch.multinomial(a, 1)[:, 0] if s.training else a.argmax(-1); lsel = torch.log_softmax(sc, -1)
                    pol = pol + lsel.gather(1, jk[:, None])[:, 0]; ent = ent - (a * lsel.clamp(min=-30)).sum(-1); a = torch.nn.functional.one_hot(jk, S).float()
                if skip_k: msk = (k >= nt).float()[:, None]; a = msk * atts[-1] + (1 - msk) * a      # skipped: no new recall, the last one stands
                ww = to_words(a) * imp * (1 - wm.clamp(0, 1))                  # the rest of the event (not the cue word itself)
                r = (torch.bmm(ww[:, None], es)[:, 0] if FAST116 else (ww[..., None] * es).sum(1)) / (ww.sum(1, keepdim=True) + 1e-3)
                tau = (a * tpos).sum(-1); taui = (a * ipos).sum(-1); counts.append((torch.sigmoid(s.beta * sm - 5) * smask).sum(-1, keepdim=True))
                extra = []
                if ROLES:                                                                            # which word of the recalled event: the one in the role asked for
                    rqv = s.rq(torch.cat([st, cue], -1))
                    wsc = (torch.bmm(hrole, rqv[:, :, None])[..., 0] if FAST116 else (hrole * rqv[:, None]).sum(-1)) / D ** 0.5
                    w2 = torch.softmax(torch.log(to_words(a) + 1e-9) + wsc + lmask, -1)
                    r2 = torch.bmm(w2[:, None], es)[:, 0] if FAST116 else (w2[..., None] * es).sum(1); extra = [r2]; rr.append(r2)
                    if COPY: s.cp_w2 = (s.cp_w2 if k else []) + [w2]                                  # Stage 120: each thought's pick over the words, for the pointer
                if REL == 3:                                                                         # a structured fact: one word per role slot
                    memb = torch.log(to_words(a) + 1e-9) + lmask
                    wsl = torch.softmax(memb[:, None] + torch.einsum("btd,kd->bkt", hrole, s.rel_u) / D ** 0.5, -1)
                    objs.append(torch.einsum("bkt,bte->bke", wsl, es).reshape(B, -1))
                elif REL: objs.append(torch.cat([r] + extra, -1))
                relin = [s.relate(objs, q)] if REL == 2 else []
                inp = torch.cat([r, cue] + extra + [torch.bmm(a[:, None], ssum)[:, 0] if FAST116 else (a[..., None] * ssum).sum(1)] + relin, -1)
                if WM_SLOTS:                                                                         # Stage 106a: control state + gated slots
                    hg = deeper(s, s.pfc(inp, hg), q); cand = torch.tanh(s.wm_in(inp))
                    g = torch.softmax(s.wm_gate(torch.cat([hg, cand], -1)), -1); s.wm_gates.append(g)  # which slot (last = keep it out)
                    slots = slots * (1 - g[:, :WM_SLOTS, None]) + g[:, :WM_SLOTS, None] * cand[:, None]
                    ra = torch.softmax(torch.einsum("bkd,bd->bk", slots, s.wm_q(hg)) / D_SLOT ** 0.5, -1)
                    st = hg + s.wm_out((ra[..., None] * slots).sum(1))
                else: st = deeper(s, s.pfc(inp, st), q)
                if THINK and k < HOPS - (0 if CONCLUDE else 1):                                                           # Stage 106b: say the recalled fact to itself
                    tctx = torch.cat([st, r, q], -1); s.think_ctx.append(tctx)
                    with torch.no_grad(): said = s.speak(tctx, max_len=10)
                    s.think_said.append(said)
                    st = st + s.think_in(s.read_thought(said))
                if skip_k: st = msk * st_prev + (1 - msk) * st                                       # ... and no new thought
                found += extra
                found.append(r + mlp(s, "reent", torch.cat([r, st], -1))); rs.append(r); scs.append(torch.log_softmax(sc, -1)); atts.append(a)
                f_at += [k] * (len(extra) + 1); sts.append(st)
                if PONDER_COST: halts.append(torch.sigmoid(s.halt(torch.cat([st, q], -1)))[:, 0])       # Stage 110: the chance it stops after this thought
                if KNOW:                                                                             # how strongly anything matched, how sharply
                    kf += [sc.max(-1).values, torch.logsumexp(sc, -1), -(a * torch.log(a + 1e-9)).sum(-1)]
            pick = lambda n, j: list(range(HOPS - 1)) + [j] if j + 1 >= HOPS else list(range(j + 1)) + [j] * (HOPS - j - 1)   # Stage 110: the thoughts the readout's
            s.all_atts, scs_all, J_all = list(atts), list(scs), len(rs)                          # HOPS slots see after thought j (later slots: the latest one)
            rs_all, rr_all, atts_all, counts_all = rs, rr, atts, counts
            if len(rs) > HOPS:                                                                   # thought past HOPS (tests only): first HOPS-1 thoughts + the latest
                assert not KNOW, "KNOW reads exactly HOPS thoughts"
                ix = pick(None, len(rs) - 1); rs, atts, scs, counts = [[x[i] for i in ix] for x in (rs, atts, scs, counts)]
                rr = [rr[i] for i in ix] if rr else rr; objs = [objs[i] for i in ix] if objs else objs
            spf = [s.relate(objs, q)] if REL else []
            if SPACE:
                if Mh is None: kc = s.code(s.role_pool(hs, es, sidc, valid, S))                     # Stage 118: a life batch, by index
                else:
                    wr = torch.softmax(torch.einsum("btd,rd->brt", s.sp_h(hs), s.sp_u)[:, :, None, :] + torch.log(Mh + 1e-9)[:, None], -1)   # (B, 2, S, T)
                    kc = s.code(torch.einsum("brst,bte->brse", wr, es))
                d = s.sp_d(send); g = torch.sigmoid(s.sp_g(send)) * smask[..., None]
                Pm = torch.zeros(B, N_DG, 2)                                                         # the map: a position for every dentate code
                for _ in range(8):                                                                   # settle: every relation pulls its two things into place
                    err = g * (torch.einsum("bsn,bnk->bsk", kc[:, 0], Pm) - torch.einsum("bsn,bnk->bsk", kc[:, 1], Pm) - d)
                    Pm = (Pm - 0.3 * torch.einsum("bsn,bsk->bnk", kc[:, 0], err) + 0.3 * torch.einsum("bsn,bsk->bnk", kc[:, 1], err)).clamp(-8, 8)
                allp = torch.cat([torch.einsum("bsn,bnk->bsk", kc[:, 0], Pm), torch.einsum("bsn,bnk->bsk", kc[:, 1], Pm)], 1); allg = torch.cat([g, g], 1)[..., 0]
                aq = torch.softmax((qe[:, None] * s.sp_q(q).view(B, 2, Ed)[:, :, None]).sum(-1) / Ed ** 0.5 + lm[:, None], -1)
                pq = torch.einsum("brn,bnk->brk", s.code(torch.einsum("brl,ble->bre", aq, qe)), Pm)  # where the two things asked about are
                occ = [torch.tanh((torch.exp(-((pq[:, r, None, None, :] + s.dirs[None, :, None, :] - allp[:, None]) ** 2).sum(-1) / 0.25) * allg[:, None]).sum(-1)) for r in (0, 1)]   # is something one step away, in each direction?
                spf = spf + [s.map_out(torch.cat([pq[:, 1] - pq[:, 0]] + occ, -1))]; s.space = dict(delta=pq[:, 1] - pq[:, 0], gate=g[..., 0], d=d)
            if ENTITIES:
                bag = torch.einsum("bst,bte->bse", Mh * imp[:, None], es) / (torch.einsum("bst,bt->bs", Mh, imp)[..., None] + 1e-3)
                sv = s.en_s(torch.cat([send, bag], -1)); hc = torch.zeros(B, N_CELLS, D_ENT); wk = s.en_keys[None].expand(B, -1, -1)
                for j in range(S):                                                                  # read on: each cell decides whether this sentence concerns it
                    sj = sv[:, j, None]; gt = torch.sigmoid((sj * hc).sum(-1) + (sj * wk).sum(-1))[..., None] * smask[:, j, None, None]
                    hn = hc + gt * s.en_a(s.en_U(hc) + s.en_V(wk) + s.en_W(sj)); hc = hn / (hn.norm(dim=-1, keepdim=True).clamp(min=1.0))
                qd = s.en_q(q); pe = torch.softmax((hc * qd[:, None]).sum(-1), -1); ue = s.en_o(torch.cat([(pe[..., None] * hc).sum(1), qd], -1)); spf = spf + [ue]
            if REWARD: s.rl = dict(pol=pol, ent=ent, value=torch.sigmoid(s.critic(q))[:, 0])
            w = torch.softmax(s.mix(q), -1)
            outs = rs + rr
            recalled = list(outs)
            if ENTITIES: outs = outs + [s.en_e(ue)]
            z = sum(w[:, k:k + 1] * outs[k] for k in range(len(outs))) + w[:, len(outs):] * mlp(s, "dec", torch.cat([st, q] + recalled + counts + [rs[0].norm(dim=-1, keepdim=True)] + spf, -1))
            if QK_AGE and DAYSTAMP and age is not None: oh_ = torch.nn.functional.one_hot(age.long().clamp(0, 29), 30).float() * smask[..., None]; z = z + s.age_read(torch.cat([torch.bmm(a_[:, None], oh_)[:, 0] for a_ in atts], -1))   # Stage 120: days ago of what each thought recalled
            if SPEAK: s.ctx = torch.cat([st, z, q], -1); s.heard = (qe, lm)
            s.heard_all = (qe, lm)
            if KNOW: s.know_logit = s.know(torch.cat([torch.stack(kf, -1) / 10, torch.tanh(s.know_q(q))], -1))[:, 0]                                            # what the speech network starts from
            lg = s.temp * torch.einsum("be,bce->bc", z / (z.norm(dim=-1, keepdim=True) + 1e-6), ce / (ce.norm(dim=-1, keepdim=True) + 1e-6))
            if keys is None:                                                                     # Stage 116: recognition at the distinct words, then spread to positions
                CC = s.code(ce); Cn = CC.shape[1]; KC = (KU @ CC.reshape(-1, CC.shape[-1]).T).reshape(-1, B, Cn)
                wraw = KC.permute(1, 2, 0).gather(2, inv2[:, None, :].expand(-1, Cn, -1))
            else: wraw = torch.einsum("btn,bcn->bct", keys, s.code(ce))
            wmc = torch.sigmoid(s.beta * wraw - 5) * kstr[:, None]                                # recognition: each candidate as a cue
            if pen is not None: wmc = wmc * to_words(torch.exp(-pen.clamp(min=0)))[:, None]                # Stage 120: familiarity, too, from what the person saw (x 1 while the gains are 0)
            g = s.recw(q); lg = lg + g[:, :1] * wmc.sum(-1)
            for k in range(HOPS): lg = lg + g[:, k + 1:k + 2] * torch.einsum("bct,bt->bc", wmc, to_words(atts[k]))
            if (PONDER_COST or TRIAL) and (s.training or s.want_steps):                          # Stage 110: the answer it would give after each thought
                assert not (ENTITIES or CONCLUDE), "the per-thought answer reads recalls only"
                if PONDER_COST: s.halts = torch.stack(halts, 1)
                s.step_lg = []; ce_n = ce / (ce.norm(dim=-1, keepdim=True) + 1e-6); wsum = g[:, :1] * wmc.sum(-1)
                recog = [torch.einsum("bct,bt->bc", wmc, to_words(x)) for x in atts_all]
                for j in range(J_all):
                    ix = pick(None, j); o_j = [rs_all[i] for i in ix] + ([rr_all[i] for i in ix] if rr_all else [])
                    z_j = sum(w[:, k:k + 1] * o_j[k] for k in range(len(o_j))) + w[:, len(o_j):] * mlp(s, "dec", torch.cat([sts[j], q] + o_j + [counts_all[i] for i in ix] + [rs_all[0].norm(dim=-1, keepdim=True)] + spf, -1))
                    s.step_lg.append(s.temp * torch.einsum("be,bce->bc", z_j / (z_j.norm(dim=-1, keepdim=True) + 1e-6), ce_n) + wsum + sum(g[:, k + 1:k + 2] * recog[i] for k, i in enumerate(ix)))
                if TRIAL:                                                                       # Stage 111: test each try - how sure, how clear a winner, whether
                    ck = []                                                                     # this thought changed the answer, how cleanly its recall landed,
                    for j in range(J_all):                                                      # and whether recall moved on (a chain still being followed)
                        with torch.no_grad():
                            pr = torch.softmax(s.step_lg[j], -1); top = pr.topk(2, -1).values; ent_ = -(pr * torch.log(pr + 1e-9)).sum(-1, keepdim=True)
                            same = (s.step_lg[j].argmax(-1) == s.step_lg[j - 1].argmax(-1)).float()[:, None] if j else torch.zeros(B, 1)
                            land = scs_all[j].max(-1).values[:, None] / 10; moved = 1 - (atts_all[j] * atts_all[j - 1]).sum(-1, keepdim=True) if j else torch.ones(B, 1)
                        ck.append(s.trial_chk(torch.cat([sts[j], q, top[:, :1], top[:, :1] - top[:, 1:2], ent_, same, land, moved], -1))[:, 0])
                    s.checks = torch.stack(ck, 1)
            if CONCLUDE:                                                                         # Stage 106c: conclude from its own thoughts
                T_ = s.vocab_table(); tw_ = [[w for k_ in range(len(s.think_said)) for w in s.think_said[k_][i]] for i in range(B)]
                Lt = max(1, max(len(w) for w in tw_)); te = torch.zeros(B, Lt, T_.shape[1]); tm = torch.zeros(B, Lt)
                for i, ws in enumerate(tw_):
                    if ws: ids_ = torch.tensor(M.enc(ws)[1:-1]); te[i, :len(ids_)] = T_[ids_]; tm[i, :len(ids_)] = 1
                qeT = torch.cat([qe / (qe.norm(dim=-1, keepdim=True) + 1e-6), te], 1); lmT = torch.cat([lm, torch.log(tm + 1e-9)], 1)
                s.conc_ctx = torch.cat([st, z, q], -1); s.conc_heard = (qeT, lmT); s.heard = (qeT, lmT)
                with torch.no_grad(): s.conc_said = s.speak(s.conc_ctx, max_len=14)
                zc = s.conc_proj(s.read_thought(s.conc_said))
                lg = lg + s.conc_gain * s.temp * torch.einsum("be,bce->bc", zc / (zc.norm(dim=-1, keepdim=True) + 1e-6), ce / (ce.norm(dim=-1, keepdim=True) + 1e-6))
                s.heard = (qe, lm)
            if CHECK:                                                                            # Stage 108b: test the answer, not just how sure it feels
                with torch.no_grad():
                    pr = torch.softmax(lg, -1); top = pr.topk(2, -1).values; cs = lg.argmax(-1)
                    rec = wmc[torch.arange(B), cs]                                                   # each stored word: does it match the answer?
                    f = [top[:, :1], top[:, :1] - top[:, 1:2], -(pr * torch.log(pr + 1e-9)).sum(-1, keepdim=True), rec.max(-1).values[:, None]]
                    f += [(to_words(atts[k]) * rec).sum(-1, keepdim=True) for k in range(HOPS)]       # was the answer in what it recalled?
                    f += [scs[k].max(-1).values[:, None] for k in range(HOPS)]                       # how cleanly each recall landed
                    fq = q.detach()
                s.check_logit = s.chk(torch.cat(f + [torch.tanh(s.chk_q(fq))], -1))[:, 0]
            if COPY:                                                                             # Stage 120: point at one stored word (its place in memory), or answer from the list
                cwid, cinl = _CP[0]                                                              # (set by batch(); a batch may be thought over more than once)
                qk = s.cp_q(torch.cat([st, z, q], -1)); Wk = s.cp_k.weight; Hh = hs.shape[-1]          # learned: the word asked for, in its context (= cp_k([hs, es]) . qk, without a words x D tensor)
                u = (torch.bmm(hs, (qk @ Wk[:, :Hh])[:, :, None]) + torch.bmm(es, (qk @ Wk[:, Hh:])[:, :, None]))[..., 0] / D ** 0.5 + (qk @ s.cp_k.bias)[:, None] / D ** 0.5
                pri = [sum(to_words(x) for x in atts_all) / len(atts_all)] + ([sum(s.cp_w2) / len(s.cp_w2)] if ROLES else [])   # priors: the recalled events; the role picked
                cosz = torch.bmm(es, (z / (z.norm(dim=-1, keepdim=True) + 1e-6))[:, :, None])[..., 0] / (es.norm(dim=-1) + 1e-6)
                u = u + sum(s.cp_r[i] * torch.log(p_ + 1e-4) for i, p_ in enumerate(pri)) + s.cp_r[2] * s.temp * cosz
                if COPY_QIN:                                                                     # Stage 143: repetition - is this stored word one the question itself says? (same
                    cq_ = torch.bmm(es / (es.norm(dim=-1, keepdim=True) + 1e-6), (qe / (qe.norm(dim=-1, keepdim=True) + 1e-6)).transpose(1, 2))   # embedding; the gain is learned)
                    u = u + s.cp_qg * ((cq_ > 0.999).float() * (lm[:, None, :] > -1).float()).amax(-1)
                pc = torch.softmax(u.masked_fill(mask == 0, -1e9), -1); pe = torch.bmm(pc[:, None], es)[:, 0]   # (the answer vector's own word, as the list would score it)
                gl = 10 * s.cp_g(torch.cat([st, q, pe, (pc * cinl).sum(-1, keepdim=True), torch.softmax(lg, -1).max(-1, keepdim=True).values.detach()], -1))[:, 0]
                s.cp = dict(p=pc, g=torch.sigmoid(gl), wid=cwid)                                 # the gate reads: state, question, the word pointed at, is it on the list, how sure the list is
            return lg, scs_all

    def deeper(s, h, q):                                                                         # Stage 117: the prefrontal state after a thought, DEEP_PFC layers deeper (off: h itself)
        for b in s._modules.get("deep_pfc") or (): h = h + b(torch.cat([h, q], -1))
        return h

    def mlp(s, name, x):                                                                         # Stage 117: s.<name> (Linear-Tanh-Linear), with residual layers on its hidden units if switched on
        blocks, f = s._modules.get("deep_" + name), getattr(s, name)
        if blocks is None: return f(x)
        h = f[1](f[0](x))
        for b in blocks: h = h + b(h)
        return f[2](h)
    net = EventMemory(); net.inhibit = None; net.skip = None; net.n_think = None; net.n_loop = None; net.want_steps = False
    for nm, k, din, dout in (("deep_pfc", DEEP_PFC, P + H, P), ("deep_dec", DEEP_DEC, HID, HID), ("deep_reent", DEEP_REENT, HID, HID)):   # Stage 117 (created
        if k:                                                                                    # after everything else: all else starts as before)
            setattr(net, nm, nn.ModuleList([nn.Sequential(nn.Linear(din, 256), nn.Tanh(), nn.Linear(256, dout)) for _ in range(k)]))
            with torch.no_grad():
                for b in getattr(net, nm): b[2].weight.zero_(); b[2].bias.zero_()          # adds nothing until learned
    return net


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sup", type=int, default=1); ap.add_argument("--roles", action="store_true"); ap.add_argument("--sem", action="store_true"); ap.add_argument("--space", action="store_true"); ap.add_argument("--space-sup", action="store_true"); ap.add_argument("--entities", action="store_true"); ap.add_argument("--reward", action="store_true"); ap.add_argument("--hindsight", action="store_true")
    # Stage 99: how VEGA is taught (all off by default; earlier stages reproduce unchanged)
    ap.add_argument("--wd", type=float, default=0.0); ap.add_argument("--sched", default=""); ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--mix", action="store_true"); ap.add_argument("--prio", action="store_true"); ap.add_argument("--fade", type=float, default=0.0)
    ap.add_argument("--aug", type=float, default=0.0); ap.add_argument("--val", action="store_true")
    ap.add_argument("--rel", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--daystamp", action="store_true"); ap.add_argument("--speak", action="store_true")
    ap.add_argument("--wm", type=int, default=0); ap.add_argument("--think", action="store_true"); ap.add_argument("--conclude", action="store_true"); ap.add_argument("--seq", action="store_true"); ap.add_argument("--know", action="store_true"); ap.add_argument("--monitor", action="store_true"); ap.add_argument("--ponder", action="store_true"); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    global ROLES, SEM, SPACE, SPACE_SUP, ENTITIES, REWARD, HINDSIGHT, REL, DAYSTAMP, SPEAK, KNOW, MONITOR, WM_SLOTS, THINK, CONCLUDE, SEQ, CHECK; SEQ = a.seq; CHECK = a.check; WM_SLOTS = a.wm; THINK = a.think; CONCLUDE = a.conclude; REL = a.rel; DAYSTAMP = a.daystamp; SPEAK = a.speak; KNOW = a.know; MONITOR = a.monitor
    if CONCLUDE and not THINK: ap.error("--conclude reasons over its own thoughts: it needs --think")
    if THINK and not SPEAK: ap.error("--think forms inner sentences with the speech network: it needs --speak")
    if MONITOR and not SPEAK: ap.error("--monitor reads back what VEGA says: it needs --speak")
    if DAYSTAMP and not (LIFE or LIFE_MIX): ap.error("--daystamp needs LIFE=floor or LIFE=store (bAbI stories have no days)")   # (with LIFE_MIX a bAbI story is all "today")
    if DAY_RECALL and not DAYSTAMP: ap.error("DAY_RECALL steers recall by the sentences' days: it needs --daystamp")
    if LIFE_MIX and (LIFE or a.entities): ap.error("LIFE_MIX joins life to bAbI: not with LIFE, and not with --entities (its cells read the dense word x event matrix)")
    if REL == 3 and not a.roles: ap.error("--rel 3 reads facts by role: it needs --roles")
    ENTITIES = a.entities; REWARD = a.reward; HINDSIGHT = a.hindsight; ROLES = a.roles; SEM = a.sem; SPACE_SUP = a.space_sup; SPACE = a.space or a.space_sup
    os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True); tag = f"events_sup{a.sup}_" + ("roles_" if a.roles else "") + ("sem_" if a.sem else "") + ("spacesup_" if a.space_sup else "space_" if a.space else "") + ("entities_" if a.entities else "") + ("reward_" if a.reward else "") + ("hindsight_" if a.hindsight else "") + ("bigreader_" if os.environ.get("BIG_READER") else "") + ("val_" if a.val else "") + (f"wd{a.wd:g}_" if a.wd else "") + (f"{a.sched}_" if a.sched else "") + (f"drop{a.drop:g}_" if a.drop else "") + ("mix_" if a.mix else "") + ("prio_" if a.prio else "") + (f"fade{a.fade:g}_" if a.fade else "") + (f"aug{a.aug:g}_" if a.aug else "") + (f"rel{a.rel}_" if a.rel else "") + (f"life{LIFE}_" if LIFE else "") + (f"lifemix{LIFE_MIX}_" if LIFE_MIX else "") + ("daysup_" if DAY_SUP else "") + ("dayrec_" if DAY_RECALL else "") + ("day_" if a.daystamp else "") + ("speak_" if a.speak else "") + ("know_" if a.know else "") + ("monitor_" if a.monitor else "") + (f"wm{a.wm}_" if a.wm else "") + ("think_" if a.think else "") + ("conclude_" if a.conclude else "") + ("seq_" if a.seq else "") + ("ponder_" if a.ponder else "") + ("chain_" if os.environ.get("CHAIN_DIR") else "") + (f"h{HOPS}_" if HOPS != 3 else "") + ("wiki_" if WIKI_QA else "") + (f"small{SMALL:g}_" if SMALL else "") + os.environ.get("EV_TAG", "")

    def run(M, C, tok, seed, res):
        torch = M.torch; torch.set_num_threads(int(os.environ.get("THREADS", 2)))
        if os.environ.get("BIG_READER"):                                                      # Stage 95: a Stage 94 reading network in the old one's place
            import reader_adapter as RA
            M = RA.BigM(torch, os.environ["BIG_READER"]); print("reading network:", M.name, "width", M.H, flush=True)
        if os.environ.get("STORY_READER"): M.m.load_state_dict(torch.load(os.environ["STORY_READER"]), strict=False); print("reading network:", os.environ["STORY_READER"], flush=True)   # Stage 91
        if os.environ.get("LONG_READER"):                                                    # Stage 134: the reader taught on whole passages (scripts/long_reader.py), same shape
            M.m.load_state_dict({k: v for k, v in torch.load(os.environ["LONG_READER"]).items() if not k.startswith("e.grown.")}); print("reading network:", os.environ["LONG_READER"], flush=True)
        if os.environ.get("BIG_VOCAB"): import grow_vocab as GV; GV.attach(M, os.environ["BIG_VOCAB"], strict=bool(os.environ.get("BIG_VOCAB_STRICT")))   # Stage 119 VOCAB_GROW: new words' rows (known text reads bit-identically)
        M.m.eval(); READER_GRU = [None]
        if not os.environ.get("SLOW_READ") and hasattr(M.m, "cell") and hasattr(M.m, "null"):   # Stage 116: the same reading in one fused GRU call
            m_ = M.m; _orig = m_.forward                                                        # (no picture: attention always lands on the null slot,
            gru = torch.nn.GRU(m_.cell.input_size, m_.cell.hidden_size, batch_first=True)      #  so the step-by-step loop is a plain GRU)
            with torch.no_grad():
                gru.weight_ih_l0.copy_(m_.cell.weight_ih); gru.weight_hh_l0.copy_(m_.cell.weight_hh); gru.bias_ih_l0.copy_(m_.cell.bias_ih); gru.bias_hh_l0.copy_(m_.cell.bias_hh)
            for p_ in gru.parameters(): p_.requires_grad_(False)
            READER_GRU[0] = gru                                                                 # (Stage 132: refreshed after each night)

            def fused(x, objs, omask):
                if bool(omask.any()) or m_.training: return _orig(x, objs, omask)
                B, T = x.shape; e = m_.e(x); nl = m_.null.reshape(1, 1, -1)
                r = nl.expand(B, T, -1).clone(); r[:, 0] = 0                                   # before the first word the slot is empty
                h, _ = gru(torch.cat([e, r], -1))
                atts = torch.zeros(B, T, objs.shape[1] + 1); atts[..., 0] = 1
                return torch.cat([h, nl.expand(B, T, -1)], -1), atts
            m_.forward = fused
        for p in M.m.parameters(): p.requires_grad_(False)
        net = build(M, a.seed); cache = {}; net.training_dropout = bool(a.drop)
        LR0 = float(os.environ.get("LR0", 5e-4))                                            # Stage 112: a gentler rate for fine-tuning trained networks
        if a.wd:                                                                              # decay weight matrices only: biases and single-number settings (attention sharpness) are left alone
            dec = [p for p in net.parameters() if p.requires_grad and p.dim() >= 2]; keep = [p for p in net.parameters() if p.requires_grad and p.dim() < 2]
            opt = torch.optim.AdamW([dict(params=dec, weight_decay=a.wd), dict(params=keep, weight_decay=0.0)], lr=LR0)
        else: opt = torch.optim.Adam(net.parameters(), lr=LR0)
        if SEM:
            import semantic_cortex as SC
            SV = SC.load(); scale = float(M.m.e.base.weight.norm(dim=1).mean()); zero = np.zeros(D_SEM, np.float32)     # meaning vectors at the size of the reader's own
            sem = lambda ws: torch.tensor(np.stack([SV.get(str(w), zero) for w in ws]) * scale) if len(ws) else torch.zeros(0, D_SEM)

        VEC = {}

        def reader_vec(its):
            """Stage 132: what each story is about, as VEGA's own reader sees it - the mean word vector of its content
            words (3+ letters, not a function word), for shelving pages by subject (scripts/study.py, STUDY_READ)"""
            n = len(M.itos)
            if VEC.get("n") != n:
                import wiki_qa as WQ_
                with torch.no_grad(): VEC["t"] = torch.cat([M.m.e(torch.arange(k, min(n, k + 8192))[None])[0] for k in range(0, n, 8192)]).numpy()
                VEC["ok"] = np.array([len(w) >= 3 and w not in WQ_.STOP and w.isalpha() for w in M.itos]); VEC["n"] = n
            out = np.zeros((len(its), VEC["t"].shape[1]), np.float32)
            for i, it in enumerate(its):
                ids = np.fromiter((M.stoi.get(w, 3) for sn in it["sents"] for w in sn), np.int64); ids = ids[VEC["ok"][ids]]
                if len(ids): out[i] = VEC["t"][ids].mean(0)
            return out

        def vec_words():                                                                      # the reader's own content words and their vectors (shelf labels)
            reader_vec([]); ok = np.nonzero(VEC["ok"][:M.V])[0]; return VEC["t"][ok], [M.itos[i] for i in ok]
        reader_vec.words = vec_words

        def emb(c):                                                                           # an answer of several words: all of them, earlier words weigh more
            if c not in cache:
                with torch.no_grad(): e = M.word_emb(c) if hasattr(M, "word_emb") else M.m.e(torch.tensor([[M.enc([w])[1] for w in c]]))[0]
                if SEM: e = torch.cat([e, sem(list(c))], -1)
                cache[c] = sum(e[i] * 0.5 ** i for i in range(len(c)))
            return cache[c]

        cid_cache = {}                                                                        # Stage 120: copying (COPY=1)

        def cand_ids(c):                                                                      # the reader's ids of an answer list's one-word answers
            if id(c) in cid_cache and cid_cache[id(c)][0] is c: return cid_cache[id(c)][1]
            v = torch.tensor([M.stoi[x[0]] for x in c if len(x) == 1 and x[0] in M.stoi], dtype=torch.long)
            if len(c) > 16: cid_cache[id(c)] = (c, v)                                         # (long lists are shared; a world item's four are not)
            return v

        def tgt(it): return tuple(it["ans"]) if "ans" in it else tuple(it["cands"][it["y"]])   # the right answer, as words

        def copy_pick(lg, its):
            """the list's best answer, or the stored word the copy head holds more likely (the gate's share times the pointer's mass on it, against
            the list's share times its best answer's probability): (answers as word tuples, copied?)"""
            c = net.cp; pf = torch.softmax(lg, -1).max(1); w_ = c["wid"]
            wm = torch.zeros(len(its), int(w_.max()) + 1).scatter_add(1, w_, c["p"] * (w_ > 0)).max(1)   # the pointer's mass per distinct word
            cp_ = c["g"] * wm.values > (1 - c["g"]) * pf.values
            return [(M.itos[int(wm.indices[i])],) if bool(cp_[i]) else tuple(it["cands"][int(pf.indices[i])]) for i, it in enumerate(its)], cp_

        def copy_loss(lg, items, w=None):
            """the list's loss where the list holds the answer; with COPY also the mixture's (list or copy: -log((1-g) p_list + g p_copy)), and
            the pointer taught to land on the places where the answer word is stored. w: per-lesson weights (Stage 137 dopamine), mean 1"""
            y = torch.tensor([i["y"] for i in items]); ok = y >= 0; w = torch.ones(len(items)) if w is None else w
            loss = (torch.nn.functional.cross_entropy(lg[ok], y[ok], reduction="none") * w[ok]).mean() if bool(ok.any()) else lg.sum() * 0
            if not COPY: return loss
            c = net.cp; aw = torch.tensor([M.enc([tgt(i)[0]])[1] if len(tgt(i)) == 1 else -5 for i in items])   # the answer word's id (-5: several words, never copied)
            at = ((c["wid"] == aw[:, None]) & (c["wid"] > 0)).float(); pcy = (c["p"] * at).sum(1); has = at.sum(1) > 0
            pfy = torch.softmax(lg, -1).gather(1, y.clamp(min=0)[:, None])[:, 0] * ok
            if bool((ok | has).any()): loss = loss - (torch.log((1 - c["g"]) * pfy + c["g"] * pcy + 1e-9) * w)[ok | has].mean()
            if bool(has.any()): loss = loss - (torch.log(pcy[has] + 1e-9) * w[has]).mean()
            return loss

        def right_nll(lg, items):
            """Stage 139: each lesson's loss on the right answer (list, or list and copy mixed), and which lessons have a reachable answer"""
            y = torch.tensor([i["y"] for i in items]); ok = y >= 0; pf = torch.softmax(lg, -1).gather(1, y.clamp(min=0)[:, None])[:, 0] * ok
            if not COPY: return -torch.log(pf + 1e-9), ok.float()
            c = net.cp; aw = torch.tensor([M.enc([tgt(i)[0]])[1] if len(tgt(i)) == 1 else -5 for i in items])
            pcy = (c["p"] * ((c["wid"] == aw[:, None]) & (c["wid"] > 0)).float()).sum(1); has = pcy > 0
            return -torch.log((1 - c["g"]) * pf + c["g"] * pcy + 1e-9), (ok | has).float()

        def said_logp(lg, its):
            """Stage 137: log-probability of the answer VEGA says (the tests' choice), by the route it was said by (list or copy), with gradient"""
            if not COPY: return torch.log_softmax(lg, -1).gather(1, lg.detach().argmax(1)[:, None])[:, 0]
            c = net.cp; w_ = c["wid"]; pl = torch.softmax(lg, -1)
            with torch.no_grad():
                jl = pl.argmax(1); wm = torch.zeros(len(its), int(w_.max()) + 1).scatter_add(1, w_, c["p"] * (w_ > 0)).max(1)
                cp_ = c["g"] * wm.values > (1 - c["g"]) * pl.gather(1, jl[:, None])[:, 0]
            p_list = (1 - c["g"]) * pl.gather(1, jl[:, None])[:, 0]; p_copy = c["g"] * (c["p"] * ((w_ == wm.indices[:, None]) & (w_ > 0))).sum(1)
            return torch.log(torch.where(cp_, p_copy, p_list) + 1e-9)

        def word_index(it):                                                                   # Stage 127: the item's words in reading order (story, then question), each
            ix = {}                                                                           # once - a taught copied answer is saved as its place here (a number, not the word)
            for w in [w for s_ in it["sents"] for w in s_] + list(it["q"]): ix.setdefault(w, len(ix))
            return ix

        def cands_crc():                                                                      # Stage 127: the answer list's fingerprint (teacher and student must share it)
            import zlib
            return zlib.crc32("\n".join(" ".join(c) for c in allc).encode())

        def dump_copy(t_):
            """Stage 127: a teacher's answers on task t_'s training items when answers are copied: its DUMP_K (8) likeliest answers under the
            copy mixture ((1 - g) p_list + g p_copy), each saved as a number - its place in word_index(item) (>= 0) or -(answer-list index + 1) -
            with its probability, and the sentence its first thought landed on. Plus each item's fingerprint. No text."""
            K = int(os.environ.get("DUMP_K", 8)); its = tasks[t_]["train"][:int(os.environ.get("DUMP_N", 10 ** 9))]
            ki = np.zeros((len(its), K), np.int32); kp = np.zeros((len(its), K), np.float16); kf = np.zeros(len(its), np.int16); right = []; mass = []
            for k0 in range(0, len(its), 32):
                ch = its[k0:k0 + 32]; lg_, scs_ = net(*batch(ch)); pl_ = torch.softmax(lg_, -1); c = net.cp; said, _ = copy_pick(lg_, ch)
                for b, it in enumerate(ch):
                    wi = word_index(it); g = float(c["g"][b]); wid = c["wid"][b]; pr = {}
                    pm = torch.zeros(int(wid.max()) + 1).scatter_add(0, wid, c["p"][b] * (wid > 0))
                    for j in torch.nonzero(pm > 1e-6)[:, 0].tolist():
                        if M.itos[j] in wi: pr[wi[M.itos[j]]] = pr.get(wi[M.itos[j]], 0.0) + g * float(pm[j])
                    tv, ti = pl_[b].topk(min(K, pl_.shape[1]))
                    for v, i in zip(tv.tolist(), ti.tolist()):
                        a_ = allc[i]; code = wi[a_[0]] if len(a_) == 1 and a_[0] in wi else -(i + 1); pr[code] = pr.get(code, 0.0) + (1 - g) * v
                    best = sorted(pr.items(), key=lambda x: -x[1])[:K]; r = k0 + b
                    ki[r, :len(best)] = [x for x, _ in best]; kp[r, :len(best)] = [v for _, v in best]; kf[r] = int(scs_[0][b].argmax())
                    right.append(said[b] == tgt(it)); mass.append(sum(v for _, v in best))
            print("teacher answers (copied), task", t_, len(its), "items, right:", round(float(np.mean(right)), 4), "top-K mass:", round(float(np.mean(mass)), 3),
                  "first thought on the source:", round(float(np.mean([kf[k] == it["supp"][0] for k, it in enumerate(its)])), 4), flush=True)
            return {f"id_{t_}": item_ids(its), f"ki_{t_}": ki, f"kp_{t_}": kp, f"kf_{t_}": kf}

        def teach_copy(lg, items, loss):
            """Stage 127: items a small brain taught learn ITS answers (dump_copy): -sum_k q_k log((1 - g) p_list(w_k) + g p_copy(w_k)) over its
            K answers (q renormalised), weight DISTILL_W. TEACH_GOLD=0 (default): the page's own answer is not used for those items."""
            tj = [j for j, it in enumerate(items) if id(it) in TCOPY]
            if not tj: return loss
            c = net.cp; pl_ = torch.softmax(lg, -1); terms = []; zero = lg.sum() * 0
            if not TEACH_GOLD:
                rest = [j for j in range(len(items)) if id(items[j]) not in TCOPY]
                if rest: net.cp = {k: v[rest] for k, v in c.items()}; loss = copy_loss(lg[rest], [items[j] for j in rest]) * len(rest) / len(items); net.cp = c
                else: loss = zero
            for j in tj:
                it = items[j]; codes, q = TCOPY[id(it)]; words = list(word_index(it)); pj = []
                for code in codes[q > 0]:
                    if code >= 0: w = words[code]; li = AIX.get((w,))
                    else: li = -int(code) - 1; w = allc[li][0] if len(allc[li]) == 1 else None
                    wd = M.enc([w])[1] if w is not None and w in M.stoi else -5
                    pc = (c["p"][j] * ((c["wid"][j] == wd) & (c["wid"][j] > 0))).sum()
                    pj.append((1 - c["g"][j]) * (pl_[j, li] if li is not None else zero) + c["g"][j] * pc)
                if pj: qq = torch.from_numpy(q[q > 0]); terms.append(-(qq * torch.log(torch.stack(pj) + 1e-9)).sum() / qq.sum())
            return loss + D_W * torch.stack(terms).sum() / len(items) if terms else loss

        def fill_of(lg, its):                                                                 # the chosen answer word's id for the speech switch (0: an answer of several words)
            return torch.tensor([M.enc([a_[0]])[1] if len(a_) == 1 else 0 for a_ in copy_pick(lg, its)[0]])

        life_read = {}                                                                         # Stage 100: each life read once by the frozen reader

        def read_fast(items, spos, ql):
            """The reader's outputs for (whole life so far + question) without re-reading the life: the reader is a
            causal GRU, so its outputs on the story are the same whatever comes after; only the question is read on."""
            m = M.m; L = max(spos[i] + ql[i] for i in range(len(items))) + 2
            o = torch.zeros(len(items), L, m.cell.hidden_size + m.null.shape[-1]); e = torch.zeros(len(items), L, m.e.base.embedding_dim); ids = torch.zeros(len(items), L, dtype=torch.long)
            with torch.no_grad():
                for i, it in enumerate(items):
                    lid = it["lref"]
                    if lid not in life_read:
                        ws = [w for sn in it["life"] for w in sn]
                        x1, ob, omk = M.batch([dict(words=ws)]); x1 = x1[:, :-1]                     # BOS + the whole life (no end mark)
                        oo, _ = m(x1, ob, omk); life_read[lid] = (oo[0], m.e(x1)[0], x1[0])
                    of, ef, xf = life_read[lid]; P = spos[i]
                    if it.get("lsents") is not None:                                         # Stage 118 (DIALOG): the conversation after the life is read on
                        tl = [w for sn in it["sents"][it["lsents"]:] for w in sn]; P -= len(tl); it = dict(it, q=tl + list(it["q"])); ql = list(ql); ql[i] += len(tl)   # like the question
                    o[i, :P + 1] = of[:P + 1]; e[i, :P + 1] = ef[:P + 1]; ids[i, :P + 1] = xf[:P + 1]
                    qx = torch.tensor([M.enc(it["q"])[1:-1]]); qe1 = m.e(qx)[0]; ids[i, P + 1:P + 1 + ql[i]] = qx[0]
                    h = of[P, :m.cell.hidden_size][None]; r = m.null.reshape(1, -1)              # no picture: attention always on the null slot
                    for j in range(ql[i]):
                        h = m.cell(torch.cat([qe1[j:j + 1], r], 1), h); o[i, P + 1 + j] = torch.cat([h, r], 1)[0]
                    e[i, P + 1:P + 1 + ql[i]] = qe1
            return o, e, ids

        def batch(items, fast=True):
            flat = [[w for s in it["sents"] for w in s] for it in items]; spos = [len(f) for f in flat]; ql = [len(it["q"]) for it in items]
            if fast and all("lref" in it for it in items) and not SEM and not os.environ.get("BIG_READER") and not os.environ.get("STORY_READER"):
                o, e, ids = read_fast(items, spos, ql)
            else:
                x, objs, om = M.batch([dict(words=f + it["q"], ends=[int(v) - 1 for v in np.cumsum([len(sn) for sn in it["sents"]])]) for f, it in zip(flat, items)])
                with torch.no_grad(): o, _ = M.m(x, objs, om); e = M.m.e(x)
                ids = x
            if COPY: e = e + net.spell(ids)                                                   # Stage 120: words the reader never learned get their spelling code
            if SEM:
                sv = torch.zeros(e.shape[0], e.shape[1], D_SEM)
                for i, (f, it) in enumerate(zip(flat, items)): ws = f + it["q"]; sv[i, 1:1 + len(ws)] = sem(ws)[:e.shape[1] - 1]
                e = torch.cat([e, sv], -1)
            T = max(spos); L = max(ql); B = len(items); S = max(len(it["sents"]) for it in items)
            mask = torch.zeros(B, T); qmask = torch.zeros(B, L); qe = torch.zeros(B, L, e.shape[-1]); sid = torch.full((B, T), -1, dtype=torch.long)
            ends = torch.zeros(B, S, dtype=torch.long); smask = torch.zeros(B, S)
            for i, it in enumerate(items):
                mask[i, :spos[i]] = 1; qmask[i, :ql[i]] = 1; qe[i, :ql[i]] = e[i, spos[i] + 1:spos[i] + 1 + ql[i]]; p = 0
                for j, sn in enumerate(it["sents"]): sid[i, p:p + len(sn)] = j; p += len(sn); ends[i, j] = p - 1; smask[i, j] = 1
            q = o[torch.arange(B), torch.tensor([spos[i] + ql[i] for i in range(B)])]
            hs = o[:, 1:T + 1]; es = e[:, 1:T + 1]
            if hs.shape[1] < T: hs = torch.nn.functional.pad(hs, (0, 0, 0, T - hs.shape[1])); es = torch.nn.functional.pad(es, (0, 0, 0, T - es.shape[1]))
            ce = torch.stack([torch.stack([emb(c) for c in it["cands"]]) for it in items])
            if a.drop and net.training:                                                       # Stage 99: dropout (DMN+, robust DNC)
                D = torch.nn.functional.dropout; hs, es, q, qe = D(hs, a.drop), D(es, a.drop), D(q, a.drop), D(qe, a.drop)
            out = (hs * mask[..., None], es * mask[..., None], mask, q, qe, qmask, sid, ends, smask, ce)
            if FAST116 and not SEM:                                                           # Stage 116: the ids behind es (0 where masked), for forward's distinct words
                wid = ids[:, 1:T + 1]
                if wid.shape[1] < T: wid = torch.nn.functional.pad(wid, (0, T - wid.shape[1]))
                _WID[0] = wid * mask.long()
            else: _WID[0] = None
            if COPY:                                                                          # Stage 120: the stored words' ids (what a copy says), and which the item's list holds
                cw = ids[:, 1:T + 1]
                if cw.shape[1] < T: cw = torch.nn.functional.pad(cw, (0, T - cw.shape[1]))
                cw = cw * mask.long(); _CP[0] = (cw, torch.stack([torch.isin(cw[i], cand_ids(it["cands"])) for i, it in enumerate(items)]).float() * mask)
            if PERSPECTIVE:                                                                       # Stage 120: who saw each sentence (scripts/witness.py)
                import witness as WI; K_ = torch.zeros(B, dtype=torch.long); W_ = torch.ones(B, 2, S)
                for i, it in enumerate(items): k_, w1_, w2_ = WI.witness(it["sents"], it["q"]); K_[i] = k_; W_[i, :, :len(w1_)] = torch.tensor([w1_, w2_])
                _PSP[0] = (K_, W_)
            if DAYSTAMP:
                age = torch.zeros(B, S)
                for i, it in enumerate(items):                                                    # world and passage stories have no days: all ages 0, a constant that recall ignores
                    if "age" in it: age[i, :len(it["age"])] = torch.from_numpy(np.asarray(it["age"], np.float32))
                out = out + (age,)
            if LIFE_MIX: out = out + ((None,) if not DAYSTAMP else ()) + (all("age" in it for it in items),)   # Stage 118: a life batch (its stories carry days)
            return out

        def sup_loss(scs, items, nt=None):
            tot, n = 0.0, 0
            for i, it in enumerate(items):
                sp = it.get("supp")
                if not sp: continue
                K = len(scs) if TRIAL else HOPS                                                 # Stage 111: every thought taken is taught, past HOPS too
                for k in range(K):
                    if len(sp) <= K:
                        if k < len(sp): tot = tot - scs[k][i, sp[k]]; n += 1                        # step k lands on supporting sentence k
                        elif STAY and k < (K if nt is None else int(nt[i])): tot = tot - scs[k][i, sp[-1]]; n += 1   # Stage 110: then stays on the last one
                    else: tot = tot - torch.logsumexp(scs[k][i, sp], 0); n += 1                     # many supports: any of them
            return tot / max(n, 1)

        def hind_loss(scs, items):                                                            # hindsight: some recall step should land on a sentence that mentions the answer
            tot, n = 0.0, 0
            for i, it in enumerate(items):
                aw = set(it["cands"][it["y"]]); Hs = [j for j, sn in enumerate(it["sents"]) if aw & set(sn)]
                if Hs: tot = tot - torch.stack([torch.logsumexp(scs[k][i, Hs], 0) for k in range(HOPS)]).max(); n += 1
            return tot / max(n, 1)

        def accuracy(items, hops=None):
            net.eval(); hit = []
            with torch.no_grad():
                for k in range(0, len(items), 32):
                    it = items[k:k + 32]; lg, scs = net(*batch(it)); hit.append(lg.argmax(1).numpy() == np.array([i["y"] for i in it]))
                    if COPY: hit[-1] = np.array([p_ == tgt(i) for p_, i in zip(copy_pick(lg, it)[0], it)])   # Stage 120: the list's answer or a copied word
                    if hops is not None:
                        for i, x in enumerate(it):
                            sp = x.get("supp")
                            if sp and len(sp) <= HOPS: hops.append([int(scs[j][i].argmax()) == sp[j] for j in range(len(sp))])
            net.train(); return float(np.concatenate(hit).mean())

        if os.environ.get("CHAT"):                                                              # Stage 128b: talk to VEGA (scripts/vega_chat.py) - no lessons, no tests
            sd0 = fix_keys(torch.load(os.environ["CHAT"], map_location="cpu")); own = net.state_dict()
            miss = [k for k in own if k not in sd0]; bad = [k for k in sd0 if k in own and sd0[k].shape != own[k].shape]
            if miss or bad: raise SystemExit(f"CHAT: this network does not match its settings (missing {miss[:5]}, size changed {bad[:5]})")
            net.load_state_dict(sd0, strict=False); net.eval()
            if os.environ.get("CHAT_READER"):                                                  # a network trained with nights reads with the reader the nights made
                import night as NG_; NG_.load_reader(M, os.environ["CHAT_READER"]); cache.clear(); life_read.clear()
                if READER_GRU[0] is not None:
                    with torch.no_grad(): c_ = M.m.cell; g_ = READER_GRU[0]; g_.weight_ih_l0.copy_(c_.weight_ih); g_.weight_hh_l0.copy_(c_.weight_hh); g_.bias_ih_l0.copy_(c_.bias_ih); g_.bias_hh_l0.copy_(c_.bias_hh)
            import vega_chat as VC
            VC.serve(dict(net=net, M=M, torch=torch, batch=batch, copy_pick=copy_pick if COPY else None, fill_of=fill_of if COPY else None, speak=SPEAK)); raise SystemExit
        NT = int(os.environ.get("EV_NTEST", 0)) or None                                        # smoke tests: fewer test items
        if LIFE:                                                                              # Stage 100: VEGA's life (scripts/stage100.py)
            import stage100 as S100
            tasks, allc = S100.load(LIFE)
        else: tasks, allc = load_all()
        T = sorted(tasks); rng = np.random.default_rng(890 + a.seed + 1000 * TRAIN_SEED)
        if TRAIN_SEED: torch.manual_seed(8900 + a.seed + 1000 * TRAIN_SEED)                      # Stage 145: another training draw of the same VEGA
        if os.environ.get("ONLY_TASKS"): T = [int(x) for x in os.environ["ONLY_TASKS"].split(",")]   # Stage 110: train / test these tasks only (quick checks)
        def noise_pool(part):                                                                   # Stage 112/113: unrelated children's-book sentences, split in two by a hash
            import zlib                                                                         # (part 0 for training with clutter, part 1 for the haystack test)
            STOP = set("the a an and is was to of in on at that this with for as by from be are were had has have not no".split())   # pronouns stay out: they could join a story
            bw = {w for t_ in tasks if t_ < 31 for it in tasks[t_]["train"][:3000] for s_ in it["sents"] + [it["q"]] for w in s_}   # every word the bAbI stories use (31+: life)
            src = json.load(gzip.open(os.environ.get("PASSAGES", "data/passages.json.gz"), "rt"))["train"]; out = []
            for g_ in src:
                for it in src[g_]:
                    e0 = 0
                    for e in it["ends"]:
                        s_ = it["story"][e0:e + 1]; e0 = e + 1
                        if 3 <= len(s_) <= 14 and not ((set(s_) - STOP) & bw) and zlib.crc32(" ".join(s_).encode()) % 2 == part: out.append(s_)
            return out

        def pad_story(it, HN, r_, pool):                                                        # hide a story among HN - len(story) filler sentences; its own sentences keep their order
            n0 = len(it["sents"]); k = HN - n0
            if k <= 0: return it
            slots = np.sort(r_.choice(n0 + k, n0, replace=False)); new = [None] * (n0 + k)
            for j_, sl in enumerate(slots): new[sl] = it["sents"][j_]
            fill = iter(r_.integers(len(pool), size=k)); out = dict(it, sents=[x if x is not None else pool[next(fill)] for x in new])
            if it.get("supp") is not None: out["supp"] = [int(slots[x]) for x in it["supp"]]
            return out

        if os.environ.get("DIALOG"):                                                            # Stage 118: practice conversations about each life (scripts/dialog.py)
            import dialog as DLG; tasks, allc = DLG.add(tasks, allc, LIFE); T = T if os.environ.get("ONLY_TASKS") else sorted(tasks)
        if os.environ.get("QKINDS"): import qkinds as QK; tasks, allc = QK.add(tasks, allc, LIFE); T = T if os.environ.get("ONLY_TASKS") else sorted(tasks)   # Stage 120: kinds 51-57
        if WIKI_QA: import wiki_qa as WQ; tasks, allc = WQ.add(tasks, allc, M); T = T if os.environ.get("ONLY_TASKS") else sorted(tasks)   # Stage 126: kinds 61-62
        if os.environ.get("CHAT_EXPORT"):                                                       # Stage 128b: the answer list, for vega_chat (WIKI_QA does not change it)
            json.dump([list(c) for c in allc], open(os.environ["CHAT_EXPORT"], "w")); print("answer list:", len(allc), "->", os.environ["CHAT_EXPORT"], flush=True); raise SystemExit
        if NOVEL:                                                                               # Stage 120: made-up names for people and pets
            import zlib, life as LF
            NV = [novel_names(400, 0, set(M.itos)), novel_names(200, 1, set(M.itos))]          # training names, test names (the reader read none of them)
            NV_OLD = list(dict.fromkeys(LF.PEOPLE + LF.PET_NAMES + AUG_WOMEN + AUG_MEN)); NV_C = {}; aix = {c: i for i, c in enumerate(allc)}   # the names they stand in for
            print("made-up names, e.g.", NV[0][:6], "(training)", NV[1][:6], "(test)", flush=True)

            def novel(it, part, key, keep=True):
                """the item with its people and pets renamed (None: it names none), one made-up name each, the same all through one life (key);
                keep: remember the renamed sentences (a life's are shared by all its questions)"""
                r_ = np.random.default_rng([zlib.crc32(repr(key).encode()), part]); mp = dict(zip(NV_OLD, r_.choice(NV[part], len(NV_OLD), replace=False)))
                sub = lambda ws: [mp.get(w, w) for w in ws]; sc = NV_C.setdefault((key, part), {}) if keep else {}
                if not any(w in mp for w in list(it["q"]) + list(it["ans"])) and not any(w in mp for s_ in it["sents"] for w in s_): return None
                ms = lambda s_: sc[id(s_)] if id(s_) in sc else sc.setdefault(id(s_), sub(s_))
                new = dict(it, sents=[ms(s_) for s_ in it["sents"]], q=sub(it["q"]), ans=tuple(sub(it["ans"])))
                if it.get("say"): new["say"] = sub(it["say"])
                if isinstance(it.get("lref"), (int, np.integer)):                                # a life read once per renaming (hippo_events read_fast)
                    if "life" not in sc: sc["life"] = [ms(s_) for s_ in it["life"]]
                    new["life"] = sc["life"]; new["lref"] = f"novel{part}_{it['lref']}"
                if it.get("cands") is allc: new["y"] = aix.get(new["ans"], -1)
                return new

            def nov_train(it):                                                                  # a training life (all its questions) or story renamed, NOVEL_SHARE of them
                lr_ = it.get("lref")
                if isinstance(lr_, (int, np.integer)): go = zlib.crc32(str(lr_).encode()) % 1000 < 1000 * NOVEL_SHARE; key = lr_
                else: go = rng.random() < NOVEL_SHARE; key = int(rng.integers(1 << 30))
                return (novel(it, 0, key, keep=isinstance(lr_, (int, np.integer))) or it) if go else it
        if os.environ.get("HAYSTACK"):                                                          # Stage 112 test: BABILong-style - each test story hidden among unrelated book sentences
            HN = int(os.environ["HAYSTACK"]); hr = np.random.default_rng(1212); noise = noise_pool(1)
            for t_ in [t for t in tasks if t < 31]: tasks[t_]["test"] = [pad_story(it, HN, hr, noise) for it in tasks[t_]["test"]]   # (Stage 118: not the lives)
            print("haystack:", HN, "sentences per story; filler sentences to draw from:", len(noise), "e.g.", [" ".join(x) for x in noise[:3]], flush=True)
        HAY_TRAIN = int(os.environ.get("HAY_TRAIN", 0)); HAY_POOL = noise_pool(0) if HAY_TRAIN else None; hay_now = [0]   # Stage 113: practise with clutter
        if HAY_TRAIN: print("training with clutter up to", HAY_TRAIN, "sentences; filler to draw from:", len(HAY_POOL), flush=True)
        TL = [t for t in T if t > 30 and LIFE_MIX]                                            # Stage 118: the life tasks of a joint run
        if LIFE == "store" or (LIFE_MIX == "store" and TL):                                   # the fast reading must match reading it all again
            chk = [tasks[t]["test"][k] for t in (TL or T) for k in (0, 7)]
            with torch.no_grad():
                f1 = batch(chk); f0 = batch(chk, fast=False)
            diff = max(float((u - v).abs().max()) for u, v in zip(f1, f0) if hasattr(u, "shape") and u.shape == v.shape)
            print("fast life reading vs full re-read, largest difference:", diff, flush=True)
            assert diff < 1e-4, diff
        if TL:                                                                                # Stage 118: recall by index (the map too) must match the dense path
            net.eval()
            with torch.no_grad(): fb = batch([tasks[TL[0]]["test"][0], tasks[TL[-1]]["test"][-1]]); l1, _ = net(*fb); l0, _ = net(*fb[:-1], False)
            net.train(); dm = float((l1 - l0).abs().max()); print("life batch read by index vs dense (map included), largest logit difference:", dm, flush=True); assert dm < 1e-3, dm
        if a.val:                                                                             # Stage 99: last 10 % of each task's training stories held out
            for t in T:
                tr = tasks[t]["train"]; k = len(tr) // 10; tasks[t]["val"] = tr[-k:]; tasks[t]["train"] = tr[:-k]
        ans_words = {w for c in allc for w in c}
        CLASSES = [AUG_WOMEN, AUG_MEN, AUG_PLACES, AUG_OBJECTS, AUG_COLOURS]

        def augment(it, t):                                                                  # Stage 99: the same story with its people, places, things renamed
            if not a.aug or t in AUG_SKIP or rng.random() >= a.aug: return it
            mp = {}
            for cl in CLASSES:
                for part in ([w for w in cl if w in ans_words], [w for w in cl if w not in ans_words]):   # answers stay answers
                    if len(part) > 1: mp.update(zip(part, [part[i] for i in rng.permutation(len(part))]))
            sub = lambda ws: [mp.get(w, w) for w in ws]
            ans = tuple(sub(it["ans"]))
            if ans not in allc: return it                                                    # a list answer in an order never seen: keep the original
            new = dict(it, sents=[sub(sn) for sn in it["sents"]], q=sub(it["q"]), ans=ans, y=allc.index(ans))
            if os.environ.get("AUG_SHOW") and rng.random() < 0.02: print("AUG", t, " | ".join(" ".join(x) for x in it["sents"][-3:]), "?", " ".join(it["q"]), it["ans"], "=>", " | ".join(" ".join(x) for x in new["sents"][-3:]), "?", " ".join(new["q"]), new["ans"], flush=True)
            return new

        tw = np.ones(len(T)) / len(T)                                                         # how often each task is practised (--prio changes this)

        def task_items(n):
            if STUDY is not None:                                                             # Stage 130: VEGA chose this block's lessons (scripts/study.py)
                g_ = STUDY.tasks_now()
                if g_ is None: return STUDY.review(n)                                         # review its own recent mistakes
                out = []
                for k in rng.choice(g_, n):
                    tr = tasks[T[k]]["train"]; out.append(clutter(augment(tr[STUDY.draw(int(k), len(tr)) if STUDY.K else int(rng.integers(len(tr)))], T[k])))   # (Stage 132: the chosen shelf)
                    if NOVEL: out[-1] = nov_train(out[-1])
                return out
            if a.mix:                                                                         # interleaved: every question from its own task
                if TL:                                                                        # Stage 118: all life or all bAbI, each task still drawn at its weight
                    lf = np.array([t > 30 for t in T]); pk = lf if rng.random() < (LIFE_SHARE if LIFE_SHARE and 0 < lf.sum() < len(T) else tw[lf].sum()) else ~lf
                    ts = rng.choice(np.nonzero(pk)[0], n, p=tw[pk] / tw[pk].sum())
                elif WIKI_SHARE and WIKI_QA and 0 < sum(t in WQ.KINDS for t in T) < len(T):    # Stage 127: this share of task batches is reading (the subject's pages)
                    wk = np.array([t in WQ.KINDS for t in T]); pk = wk if rng.random() < WIKI_SHARE else ~wk
                    ts = rng.choice(np.nonzero(pk)[0], n, p=tw[pk] / tw[pk].sum())
                else: ts = rng.choice(len(T), n, p=tw)
                out = []
                for k in ts:
                    tr = tasks[T[k]]["train"]; out.append(clutter(augment(tr[int(rng.integers(len(tr)))], T[k])))
                    if NOVEL: out[-1] = nov_train(out[-1])
                return out
            k = int(rng.choice(len(T), p=tw)) if a.prio else int(rng.integers(len(T))); tr = tasks[T[k]]["train"]   # uniform draw kept bit-identical to earlier stages
            return [clutter(augment(tr[i], T[k])) if not NOVEL else nov_train(clutter(augment(tr[i], T[k]))) for i in rng.choice(len(tr), n, replace=False)]

        def clutter(it):                                                                      # Stage 113: 3 in 4 stories hidden among filler, up to the current length
            if (LIFE_MIX and "age" in it) or not HAY_TRAIN or hay_now[0] <= len(it["sents"]) or rng.random() < 0.25: return it   # (Stage 118: lives as they are)
            return pad_story(it, int(rng.integers(len(it["sents"]) + 1, hay_now[0] + 1)), rng, HAY_POOL)

        def reprioritise():                                                                   # spaced repetition by error: practise what is still wrong
            nonlocal tw
            src = "val" if a.val else "train"
            err = np.array([1 - accuracy(tasks[t][src][:64]) for t in T])
            tw = 0.5 / len(T) + 0.5 * (err + 0.02) / (err + 0.02).sum()
            return err
        PASS = None; STUDY = None
        if os.environ.get("PASSAGES"):
            raw = json.load(gzip.open(os.environ["PASSAGES"], "rt")); PASS = {sp: {b: [passage_item(it) for it in raw[sp][b]] for b in raw[sp]} for sp in raw}
        path = os.path.join(DATA, f"{tag}s{a.seed}.pt"); ck = path + ".ckpt"; start = 0; log = []; t0 = time.time(); last = time.time(); used = 0.0; CK_NIGHT = None; NIGHT = None; CK_DOPA = None; DOPA = [None]; CK_LP = None; LPROG = [None]
        if os.path.exists(ck):
            z = torch.load(ck, weights_only=False); net.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); start = z["step"]; log = z["log"]; rng.bit_generator.state = z["rng"]; used = z.get("used", 0.0); CK_NIGHT = z.get("night"); CK_DOPA = z.get("dopa"); CK_LP = z.get("lprog")
            print("resumed at step", start, flush=True)
        if start == 0 and os.environ.get("INIT_PT") and not os.path.exists(path):
            sd0 = fix_keys(torch.load(os.environ["INIT_PT"])); own = net.state_dict(); bad = [k for k in sd0 if k in own and sd0[k].shape != own[k].shape]
            if SMALL and bad: sd0, bad = narrow_init(sd0, own, bad)
            if os.environ.get("WIDEN_HOPS") and bad: sd0, bad = widen_hops(sd0, own, bad, int(os.environ["WIDEN_HOPS"]))   # Stage 140: more thought slots                       # Stage 127: the small brain starts from the full one's leading units
            print("not carried over (size changed):", bad); print(net.load_state_dict({k: v for k, v in sd0.items() if k not in bad}, strict=False)); print("warm start from", os.environ["INIT_PT"], flush=True)
            rd_ = os.environ["INIT_PT"][:-3] + "_reader.pt"                                        # a network trained with nights carries the reader they made
            if os.path.exists(rd_) and getattr(M, "grown", None) is not None:
                import night as NG_; NG_.load_reader(M, rd_); cache.clear(); life_read.clear()
                if READER_GRU[0] is not None:
                    with torch.no_grad(): c_ = M.m.cell; g_ = READER_GRU[0]; g_.weight_ih_l0.copy_(c_.weight_ih); g_.weight_hh_l0.copy_(c_.weight_hh); g_.bias_ih_l0.copy_(c_.bias_ih); g_.bias_hh_l0.copy_(c_.bias_hh)
        if not os.path.exists(path):
            TEACH = None; TFILE = None; TCOPY = None
            if os.environ.get("TEACH_FILE"):                                                   # Stage 112b: the teacher's saved answers (made with its own reader)
                z_ = np.load(os.environ["TEACH_FILE"]); tc_ = [" ".join(c) for c in allc]; TFILE = {}; off_ = int(os.environ.get("TEACH_OFFSET", 0))   # Stage 118: its task t is my t + off
                same_ = list(z_["cands"]) == tc_ if "cands" in z_.files else int(z_["cands_crc"][0]) == cands_crc(); assert same_ or LIFE_MIX, "teacher and student answer lists differ"
                if not same_: ok_ = np.array([c in tc_ for c in z_["cands"]]); ci_ = np.array([tc_.index(c) for c in z_["cands"][ok_]]); print("teacher's answers placed in this list:", int(ok_.sum()), "of", len(ok_), flush=True)
                for t_ in [f_ for f_ in z_.files if f_ not in ("cands", "cands_crc") and not f_.startswith(("id_", "ki_", "kp_", "kf_"))]:
                    arr_ = z_[t_]; its_ = tasks[int(t_) + off_]["train"][:len(arr_)]
                    if "id_" + t_ in z_.files: assert np.array_equal(z_["id_" + t_], item_ids(its_)), f"teacher's task {t_} stories are not this run's task {int(t_) + off_}"
                    if not same_: full_ = np.full((len(arr_), len(tc_)), -1e4, np.float32); full_[:, ci_] = arr_[:, ok_]; arr_ = full_   # Stage 118: other answers: never
                    TFILE.update({id(it): arr_[k] for k, it in enumerate(its_)})                  # read each array once
                D_T, D_W = float(os.environ.get("DISTILL_T", 2)), float(os.environ.get("DISTILL_W", 1)); print("teacher answers for", len(TFILE), "stories", flush=True)
                if any(f_.startswith("ki_") for f_ in z_.files):                                # Stage 127: copied answers, lined up by fingerprint (a page dump read again may differ a little)
                    assert same_, "copied answers need the same answer list"; TCOPY = {}; AIX = {c: i for i, c in enumerate(allc)}
                    for f_ in [f_ for f_ in z_.files if f_.startswith("ki_")]:
                        t_ = int(f_[3:]) + off_; ki_, kp_, kf_ = z_[f_], z_["kp_" + f_[3:]].astype(np.float32), z_["kf_" + f_[3:]]
                        row_ = {int(x): r for r, x in enumerate(z_["id_" + f_[3:]])}; its_ = tasks[t_]["train"]; keep_ = []
                        for it, fp in zip(its_, item_ids(its_)):
                            r = row_.get(int(fp))
                            if r is None: continue
                            TCOPY[id(it)] = (ki_[r], kp_[r]); keep_.append(it)
                            if not TEACH_GOLD: it["supp"] = [int(kf_[r])]                       # its source sentence: where the teacher's first thought landed
                        if not TEACH_GOLD: tasks[t_]["train"] = keep_                             # the student reads only the taught items of the subject
                        print("taught by a small brain (copied answers): task", t_, len(keep_), "of", len(its_), "items line up;", len(row_), "in the file", flush=True)
            if os.environ.get("TEACHER"):                                                      # Stage 112: learn from another network live - ONLY valid if it was trained with the same seed (same reader); else use TEACH_FILE (112b)
                TEACH = build(M, a.seed); r_ = TEACH.load_state_dict(fix_keys(torch.load(os.environ["TEACHER"])), strict=False); TEACH.eval(); TEACH.training_dropout = False
                assert not r_.unexpected_keys and all(k.startswith(("deep_", "cp_", "sp_cp", "persp_")) for k in r_.missing_keys), r_   # Stage 117: only absent new layers (they add nothing) may be missing
                for p_ in TEACH.parameters(): p_.requires_grad_(False)
                D_IDS = {id(it) for t_ in [int(x) for x in os.environ.get("DISTILL_TASKS", "17").split(",")] if t_ in tasks for it in tasks[t_]["train"]}
                D_T, D_W = float(os.environ.get("DISTILL_T", 2)), float(os.environ.get("DISTILL_W", 1))
                print("teacher:", os.environ["TEACHER"], "stories it teaches:", len(D_IDS), flush=True)
            STUDY = None

            def judge_lg(lg_, its):                                                            # right or wrong, as the tests mark it
                with torch.no_grad():
                    if COPY: return np.array([p_ == tgt(i) for p_, i in zip(copy_pick(lg_, its)[0], its)])
                    return lg_.argmax(1).numpy() == np.array([i["y"] for i in its])

            def judge(its):
                net.eval(); r_ = []
                with torch.no_grad():
                    for k0 in range(0, len(its), 32): ch = its[k0:k0 + 32]; lg_, _ = net(*batch(ch)); r_.append(judge_lg(lg_, ch))
                net.train(); return np.concatenate(r_)
            if os.environ.get("STUDY"):                                                        # Stage 130: VEGA chooses its own lessons
                import study as SD
                STUDY = SD.Study(os.environ["STUDY"], T, tasks, judge, np.random.default_rng(1300 + a.seed), os.path.join(OUT, f"study_{tag}s{a.seed}.json"), a.seed,
                                 vec=reader_vec)
            if os.environ.get("NIGHT"):                                                        # Stage 132: nights - the day replayed into the reader
                import night as NG_

                def refresh_reader():                                                          # the copies of the reader that the memory networks use
                    g_ = READER_GRU[0]; c_ = M.m.cell
                    if g_ is not None:
                        with torch.no_grad(): g_.weight_ih_l0.copy_(c_.weight_ih); g_.weight_hh_l0.copy_(c_.weight_hh); g_.bias_ih_l0.copy_(c_.bias_ih); g_.bias_hh_l0.copy_(c_.bias_hh)
                    cache.clear(); life_read.clear()
                if STUDY is not None: nq_ = [it for v in STUDY.quiz.values() for it in v]
                else:
                    nr_ = np.random.default_rng(1321); nq_ = []
                    for t_ in T:
                        src_ = tasks[t_].get("val") or tasks[t_]["test"]; nq_ += [src_[i] for i in nr_.choice(len(src_), min(len(src_), 12), replace=False)]
                held_ = [it for t_ in T if WIKI_QA and t_ in WQ.KINDS for it in tasks[t_]["test"][:200]]
                NIGHT = NG_.Night(M, os.environ["NIGHT"], nq_, judge, held_, refresh_reader, a.seed)
                if CK_NIGHT: NIGHT.load(CK_NIGHT); print("night state resumed:", len(NIGHT.log["nights"]), "nights so far", flush=True)
            if DOPA_ON or DOPA_LP: import dopamine as DP
            for step in range(start, QUESTIONS // BS):
                if STUDY is not None: STUDY.decide(step, step / max(1, QUESTIONS // BS))
                hay_now[0] = int(HAY_TRAIN * min(1.0, step / max(1, QUESTIONS // BS) / float(os.environ.get("HAY_RAMP", 0.5))))   # Stage 113: clutter grows over the first half
                if time.time() - last > 600:
                    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, log=log, rng=rng.bit_generator.state, used=used + time.time() - t0,
                                    **(dict(night=NIGHT.state()) if NIGHT is not None else {}), **(dict(dopa=DOPA[0].state()) if DOPA[0] is not None else {}), **(dict(lprog=LPROG[0].state()) if LPROG[0] is not None else {})), ck + ".tmp"); os.replace(ck + ".tmp", ck); last = time.time()
                u = rng.random() if STUDY is None else 2.0                                        # (Stage 130: every lesson is the planner's)
                if u < P_WORLD: items = world_batch(rng, BS) if not NOVEL else world_batch(rng, BS, NV[0] if rng.random() < NOVEL_SHARE else None)
                elif PASS and u < P_WORLD + P_PASS:
                    bd = list(PASS["train"])[int(rng.integers(len(PASS["train"])))]; tr = PASS["train"][bd]; items = [tr[i] for i in rng.choice(len(tr), BS, replace=False)]
                else:
                    items = task_items(BS)
                nsteps = QUESTIONS // BS; frac = step / nsteps
                if a.sched == "cos":                                                              # Stage 99: 2 % warm-up, then cosine down to 5 %
                    lr = LR0 * (frac / 0.02 if frac < 0.02 else 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (frac - 0.02) / 0.98)))
                    for g in opt.param_groups: g["lr"] = lr
                if a.prio and step % PRIO_EVERY == 0 and step > 0: print("task weights", np.round(tw, 3).tolist(), "errors", np.round(reprioritise(), 2).tolist(), flush=True)
                if a.ponder and HOPS == 3: net.skip = torch.from_numpy(rng.random(len(items)) < 0.5)   # half the time: answer after two thoughts
                elif a.ponder and PONDER_RANGE:                                                  # Stage 110: every lesson its own thought limit, lo .. hi
                    lo, hi = [int(x) for x in PONDER_RANGE.split(",")]; net.n_think = torch.from_numpy(rng.integers(lo, min(hi, HOPS) + 1, len(items))); net.skip = net.n_think < HOPS
                elif a.ponder:                                                                   # Stage 109: half the time all thoughts, else 2 .. HOPS-1
                    net.n_think = torch.from_numpy(np.where(rng.random(len(items)) < 0.5, HOPS, rng.integers(2, HOPS, len(items)))); net.skip = net.n_think < HOPS
                if TRIAL: net.n_loop = min(TRIAL, max([HOPS] + [len(i.get("supp") or []) + 2 for i in items]))   # Stage 111: room for the longest chain and a retry
                lg, scs = net(*batch(items)); net.n_loop = None; skipped = net.skip; limit = net.n_think; net.skip = None; net.n_think = None
                dw_, dact_ = None, None
                lp_now = DOPA_LP and step % DP.LP_EVERY == 0
                if lp_now:                                                                       # Stage 139: the lesson's loss before learning from it
                    nll0_, val_ = right_nll(lg.detach(), items); nll0_ = nll0_.detach(); lp_set = (skipped, limit)
                    f_lp = DP.Mesolimbic.features(net.ctx if SPEAK else torch.zeros(len(items), 0), lg, net.cp["g"] if COPY else None)
                if DOPA_ON:                                                                      # Stage 137: reward and punishment (scripts/dopamine.py)
                    rt_ = judge_lg(lg.detach(), items); ctx_ = net.ctx if SPEAK else torch.zeros(len(items), 0)
                    f_ = DP.Mesolimbic.features(ctx_, lg, net.cp["g"] if COPY else None)
                    if DOPA[0] is None: DOPA[0] = DP.Mesolimbic(f_.shape[1] - 3, a.seed); CK_DOPA and DOPA[0].load(CK_DOPA)
                    dw_, dact_, _ = DOPA[0].step(f_, rt_, said_logp(lg, items))
                loss = (torch.nn.functional.cross_entropy(lg, torch.tensor([i["y"] for i in items]), reduction="none") * (dw_ if dw_ is not None else 1.0)).mean() if not (COPY or NOVEL) else copy_loss(lg, items, dw_)
                if dact_ is not None: loss = loss + dact_
                if STUDY is not None or NIGHT is not None:
                    rt_ = judge_lg(lg.detach(), items)
                    if STUDY is not None: STUDY.saw(items, rt_)
                    if NIGHT is not None: NIGHT.saw(items, rt_)
                if TCOPY: loss = teach_copy(lg, items, loss)                                     # Stage 127: the subject, as the small brain answered it
                if TFILE is not None:                                                            # Stage 112b: same, from the saved answers
                    dix = [j for j, it in enumerate(items) if id(it) in TFILE and (skipped is None or not bool(skipped[j]))]
                    if dix:
                        lt = torch.tensor(np.stack([TFILE[id(items[j])] for j in dix]))
                        kd = torch.nn.functional.kl_div(torch.log_softmax(lg[dix] / D_T, -1), torch.softmax(lt / D_T, -1), reduction="batchmean")
                        loss = loss + D_W * D_T * D_T * kd * len(dix) / len(items)
                if TEACH is not None:                                                            # Stage 112: match the teacher's answer, softened (Hinton et al. 2015), on its task's stories
                    dix = [j for j, it in enumerate(items) if id(it) in D_IDS and (skipped is None or not bool(skipped[j]))]
                    if dix:
                        with torch.no_grad(): lt, _ = TEACH(*batch([items[j] for j in dix]))
                        kd = torch.nn.functional.kl_div(torch.log_softmax(lg[dix] / D_T, -1), torch.softmax(lt / D_T, -1), reduction="batchmean")
                        loss = loss + D_W * D_T * D_T * kd * len(dix) / len(items)
                if PONDER_COST:                                                                  # Stage 110: PonderNet - the answer after each thought, weighted by the chance of stopping there
                    yt_ = torch.tensor([i["y"] for i in items]); J = len(net.step_lg); lim = limit if limit is not None else torch.full((len(items),), HOPS, dtype=torch.long)
                    jj = torch.arange(J)[None]; valid = (jj < lim[:, None]).float(); lam = torch.where(jj == lim[:, None] - 1, torch.ones(()), net.halts)   # must stop at the limit
                    go_on = torch.cumprod(torch.cat([torch.ones(len(items), 1), 1 - lam[:, :-1]], 1), 1); p_stop = lam * go_on * valid
                    ce_j = torch.stack([torch.nn.functional.cross_entropy(l_, yt_, reduction="none") for l_ in net.step_lg], 1)
                    prior = PONDER_COST * (1 - PONDER_COST) ** jj.float() * valid; prior = prior / prior.sum(1, keepdim=True)
                    kl = (p_stop * (torch.log(p_stop + 1e-9) - torch.log(prior + 1e-9))).sum(1)
                    loss = loss + (p_stop * ce_j).sum(1).mean() + PONDER_BETA * kl.mean()
                if TRIAL:                                                                        # Stage 111: mark every try up to the first right one; the check learns the marks
                    yt_ = torch.tensor([i["y"] for i in items]); SL = torch.stack(net.step_lg, 1); J = SL.shape[1]
                    ce_j = torch.nn.functional.cross_entropy(SL.reshape(-1, SL.shape[-1]), yt_.repeat_interleave(J), reduction="none").view(-1, J)
                    right = (SL.argmax(-1) == yt_[:, None]).float(); first = torch.where(right.any(1), right.argmax(1), torch.full_like(yt_, J - 1))
                    tried = (torch.arange(J)[None] <= first[:, None]).float()
                    loss = loss + TRIAL_W * ((ce_j * tried).sum(1) / tried.sum(1)).mean() + TRIAL_W * torch.nn.functional.binary_cross_entropy_with_logits(net.checks, right)
                sw = SUP_W * (1 - (1 - a.fade) * min(1.0, frac / 0.8) if a.fade else 1.0)          # Stage 99: step teaching fades to --fade of its weight by 80 % of training
                if a.sup: loss = loss + sw * sup_loss(scs, items, limit)
                if PERSPECTIVE and PERSP_SUP: loss = loss + PERSP_SUP * torch.nn.functional.cross_entropy(net.persp_lg, net.persp_kind)   # Stage 120: about what 0 / 1 / 2 people saw?
                if PERSPECTIVE and PERSP_WIT and bool((net.persp_kind > 0).any()):              # Stage 120: who saw each sentence (belief questions' stories)
                    wit_m = (net.persp_kind > 0).float()[:, None, None] * net.persp_m[:, None]   # (not m_: the fused reader's own name)
                    loss = loss + PERSP_WIT * (torch.nn.functional.binary_cross_entropy_with_logits(net.persp_wl, net.persp_Wr, reduction="none") * wit_m).sum() / wit_m.sum()
                if DAY_SUP and DAYSTAMP:                                                          # Stage 118: every thought's day head is told the age asked for (in days, Huber)
                    dx = [j for j, it in enumerate(items) if it.get("days_back") is not None]
                    if dx: ta_ = torch.stack(net.day_ta, 1)[dx]; loss = loss + DAY_SUP * torch.nn.functional.smooth_l1_loss(ta_, torch.tensor([float(items[j]["days_back"]) for j in dx])[:, None].expand_as(ta_))
                if CHECK and skipped is not None and bool(skipped.any()):                          # Stage 108b: learn whether the two-thought answer was right
                    yt = torch.tensor([i["y"] for i in items]); ok2 = (lg.argmax(1) == yt).float()
                    loss = loss + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(net.check_logit[skipped], ok2[skipped])
                if HINDSIGHT: loss = loss + hind_loss(scs, items)
                if SPEAK:                                                                         # Stage 105: say the answer as a sentence
                    ix = [i for i, it in enumerate(items) if it.get("say")]
                    if ix:
                        seqs = [M.enc(items[i]["say"]) for i in ix]; L_ = max(map(len, seqs))
                        ids = torch.zeros(len(ix), L_, dtype=torch.long)
                        for r, sq in enumerate(seqs): ids[r, :len(sq)] = torch.tensor(sq)
                        qe_, lm_ = net.heard; net.heard = (qe_[ix], lm_[ix]); loss = loss + net.speak_loss(net.ctx[ix], ids, **(dict(fill=torch.tensor([M.enc([tgt(items[i])[0]])[1] if len(tgt(items[i])) == 1 else 0 for i in ix])) if COPY else {}))
                if THINK:                                                                         # Stage 106b: inner steps taught from the facts the answer rests on
                    tl = []
                    for k_, tctx in enumerate(net.think_ctx):
                        tx = [i for i, it in enumerate(items) if it.get("supp") and len(it["supp"]) > k_]
                        if not tx: continue
                        seqs = [M.enc(items[i]["sents"][items[i]["supp"][k_]]) for i in tx]; L_ = max(map(len, seqs))
                        tids = torch.zeros(len(tx), L_, dtype=torch.long)
                        for r_, sq in enumerate(seqs): tids[r_, :len(sq)] = torch.tensor(sq)
                        qe0, lm0 = net.heard_all; net.heard = (qe0[tx], lm0[tx]); tl.append(net.speak_loss(tctx[tx], tids))
                    if tl: loss = loss + sum(tl) / len(tl)
                if CONCLUDE:                                                                      # Stage 106c: the conclusion it should draw
                    cx = [i for i, it in enumerate(items) if "ans" in it]                        # world and passage stories have no answer words
                    if cx:
                        seqs = [M.enc(list(items[i].get("say") or conclusion(items[i]["q"], items[i]["ans"]))) for i in cx]; L_ = max(map(len, seqs))
                        cids = torch.zeros(len(cx), L_, dtype=torch.long)
                        for r_, sq in enumerate(seqs): cids[r_, :len(sq)] = torch.tensor(sq)
                        net.heard = (net.conc_heard[0][cx], net.conc_heard[1][cx]); loss = loss + net.speak_loss(net.conc_ctx[cx], cids)
                if KNOW:                                                                          # was anything ever said about this?
                    kx = [i for i, it in enumerate(items) if it.get("kind")]
                    if kx: loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(net.know_logit[kx], torch.tensor([0.0 if items[i]["ans"] == ("unknown",) else 1.0 for i in kx]))
                if MONITOR and SPEAK and ix:                                                      # inner speech: hear what it said, understand what it meant
                    meant = lg.detach().argmax(1)[ix]
                    with torch.no_grad():
                        net.heard = (qe_[ix], lm_[ix]); said = net.speak(net.ctx[ix])
                    back = [dict(sents=[w if w else ["nothing"]], q=items[i]["q"], cands=items[i]["cands"], y=int(meant[r]), supp=None) for r, (i, w) in enumerate(zip(ix, said))]
                    lg2, _ = net(*batch(back)); loss = loss + 0.5 * torch.nn.functional.cross_entropy(lg2, meant)
                if REWARD:
                    rwd = (lg.argmax(1) == torch.tensor([i["y"] for i in items])).float(); rl = net.rl; rpe = rwd - rl["value"].detach()   # better or worse than expected
                    loss = loss - (rpe * rl["pol"]).mean() + ((rl["value"] - rwd) ** 2).mean() - 0.01 * rl["ent"].mean()
                if SPACE_SUP:
                    ix = [i for i, it in enumerate(items) if it.get("ans") and all(w in MOVES for w in it["ans"])]
                    if ix: loss = loss + ((net.space["delta"][ix] - torch.tensor([np.sum([MOVES[w] for w in items[i]["ans"]], 0) for i in ix], dtype=torch.float32)) ** 2).sum(-1).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                if lp_now:                                                                       # Stage 139: progress = loss before - after; a burst consolidates
                    net.skip, net.n_think = lp_set; lg_a, _ = net(*batch(items)); net.skip = None; net.n_think = None
                    nll1_, _ = right_nll(lg_a, items)
                    if LPROG[0] is None: LPROG[0] = DP.Progress(f_lp.shape[1] - 3, a.seed); CK_LP and LPROG[0].load(CK_LP)
                    c_ = LPROG[0].step(f_lp, nll0_, nll1_.detach(), val_)
                    if bool((c_ > 0).any()):
                        opt.zero_grad(); (DP.LP_W * (c_ * nll1_).sum() / val_.sum().clamp(min=1)).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                if NIGHT is not None and NIGHT.due(step + 1): NIGHT.sleep(step + 1)                # Stage 132: a night
                if (step + 1) % 1000 == 0 or step + 1 == QUESTIONS // BS:
                    log.append(dict(questions=(step + 1) * BS, minutes=round((used + time.time() - t0) / 60, 1), loss=round(float(loss.detach()), 3))); print(log[-1], flush=True)
                    if DOPA[0] is not None: DOPA[0].block((step + 1) * BS); print("dopamine", DOPA[0].log["blocks"][-1], flush=True)
                    if LPROG[0] is not None: LPROG[0].block((step + 1) * BS); print("progress dopamine", LPROG[0].log["blocks"][-1], flush=True)
            torch.save(net.state_dict(), path)
            if DOPA[0] is not None or LPROG[0] is not None:                                   # Stage 137 / 139
                json.dump(dict(**(DOPA[0].summary() if DOPA[0] is not None else {}), **(dict(progress=LPROG[0].log, progress_settings=dict(every=DP.LP_EVERY, w=DP.LP_W)) if LPROG[0] is not None else {})),
                          open(path[:-3] + "_dopamine.json", "w"), indent=1)
            if NIGHT is not None: NG_.save_reader(M, path[:-3] + "_reader.pt")                  # Stage 132: the reader as the nights left it
            if STUDY is not None: STUDY.finish()
            if os.path.exists(ck): os.remove(ck)
        else:
            net.load_state_dict(fix_keys(torch.load(path)))
            if os.environ.get("NIGHT") and os.path.exists(path[:-3] + "_reader.pt"):          # Stage 132: test with the reader the nights made
                import night as NG_; NG_.load_reader(M, path[:-3] + "_reader.pt"); cache.clear(); life_read.clear()
                if READER_GRU[0] is not None:
                    with torch.no_grad(): c_ = M.m.cell; g_ = READER_GRU[0]; g_.weight_ih_l0.copy_(c_.weight_ih); g_.weight_hh_l0.copy_(c_.weight_hh); g_.bias_ih_l0.copy_(c_.bias_ih); g_.bias_hh_l0.copy_(c_.bias_hh)
        if os.environ.get("EXPORT_MEM"):                                                       # Stage 114: write a life network out for RASPUTIN (numpy, no PyTorch)
            xd = os.environ["EXPORT_MEM"]; os.makedirs(xd, exist_ok=True)
            np.savez_compressed(os.path.join(xd, "memory.npz"), **{k: v.detach().numpy().astype(np.float32) for k, v in net.state_dict().items()})
            np.savez_compressed(os.path.join(xd, "reader_small.npz"), **{k: v.detach().numpy().astype(np.float32) for k, v in M.m.state_dict().items()})
            open(os.path.join(xd, "structure.txt"), "w").write(repr(M.m) + "\n\n" + repr(net) + "\n\nreader class: " + type(M).__module__ + "." + type(M).__name__)
            json.dump(dict(itos=list(M.itos), answers=[" ".join(c) for c in allc], hops=HOPS, flags=dict(roles=ROLES, seq=SEQ, daystamp=DAYSTAMP, speak=SPEAK, know=KNOW, life=LIFE, **(dict(life_mix=LIFE_MIX, space=SPACE, wm=WM_SLOTS) if LIFE_MIX else {}), **(dict(day_recall=1) if DAY_RECALL else {}), **(dict(copy=1) if COPY else {}))),
                      open(os.path.join(xd, "memory.json"), "w"))
            print("exported to", xd, flush=True)
        if os.environ.get("VEGA_CHAT"):                                                        # Stage 114: talk to VEGA - tell it things, ask about them (its own networks only)
            import re, sys as _sys
            KNOWN = set(M.itos); mem, mday, day = [], [], [0]
            PLACES_, PEOPLE_ = set(), set()
            try:
                import life as LF; PLACES_, PEOPLE_ = set(LF.PLACES), set(LF.PEOPLE)
            except Exception: pass
            def words(t): return re.sub(r"[^a-z0-9 ]", " ", t.lower().replace("'s", " s").replace("’s", " s")).split()
            def shape(q):                                                                       # the question forms VEGA learned (Stage 100)
                if q[:2] == ["where", "is"] and len(q) == 4: q = q + ["now"]                    # "where is the cup" = "where is the cup now"
                ok = (q[:2] == ["where", "is"] and q[-1] == "now") or q[:2] == ["where", "was"] or (q[:2] == ["what", "is"] and q[-1] == "called") or q[:2] == ["where", "does"]
                return q, ok
            def reply(line):
                t = line.strip()
                if not t: return ""
                if t.lower() in ("/day", "next day", "a new day", "the next day"): day[0] += 1; return f"(day {day[0]} begins)"
                if t.lower() in ("/forget", "/reset"): mem.clear(); mday.clear(); day[0] = 0; return "(memory cleared)"
                if t.lower() == "/memory": return "\n".join(f"  day {d}: {' '.join(w)}" for w, d in zip(mem, mday)) or "(nothing yet)"
                is_q = t.endswith("?") or words(t)[:1] in (["where"], ["what"], ["who"], ["when"], ["how"], ["why"], ["is"], ["does"], ["did"])
                if not is_q:
                    new = [words(x) for x in re.split(r"[.!;]", t) if words(x)]
                    for w in new: mem.append(w); mday.append(day[0])
                    unk = sorted({x for w in new for x in w if x not in KNOWN})
                    return "(stored" + (f"; words VEGA has never read: {', '.join(unk)}" if unk else "") + ")"
                q, ok = shape(words(t))
                if not ok: return "(VEGA has not learned to answer that kind of question yet; it knows: where is the X now, where was the X N days ago, what is P s pet called, where does P live)"
                it = dict(sents=[list(w) for w in mem] or [["nothing"]], q=q, cands=allc, y=0, supp=None, age=np.asarray([day[0] - d for d in mday] or [0], np.int8))
                net.eval()
                with torch.no_grad():
                    lg_, _ = net(*batch([it], fast=False)); said = net.speak(net.ctx, **(dict(fill=fill_of(lg_, [it])) if COPY else {}))[0] if SPEAK else None
                    kp = float(torch.sigmoid(net.know_logit)[0]) if KNOW else None
                ans = " ".join(allc[int(lg_.argmax(1)[0])]) if not COPY else " ".join(copy_pick(lg_, [it])[0][0])   # Stage 120: or a word copied from what it was told
                if os.environ.get("PARITY_OUT"): parity.append(dict(sents=it["sents"], q=q, age=[int(x) for x in it["age"]], lg=[float(x) for x in lg_[0]], know=kp, said=said, **(dict(copy_gate=float(net.cp["g"][0]), copy_p=[float(x) for x in net.cp["p"][0]], answer=ans) if COPY else {})))
                return (" ".join(said) if said else ans) + f"    [answer word: {ans}" + (f"; sure it was told: {kp:.0%}" if kp is not None else "") + "]"
            parity = []; src = open(os.environ["CHAT_SCRIPT"]) if os.environ.get("CHAT_SCRIPT") else _sys.stdin
            print("VEGA is listening (its own networks; no borrowed language model). /day = next day, /memory, /forget.", flush=True)
            for line in src:
                if os.environ.get("CHAT_SCRIPT"): print("you :", line.rstrip(), flush=True)
                r = reply(line)
                if r: print("vega:", r, flush=True)
            if os.environ.get("PARITY_OUT"): json.dump(parity, open(os.environ["PARITY_OUT"], "w"))
            raise SystemExit
        if os.environ.get("DUMP_TEACH"):                                                       # Stage 112b: save this network's answers on the training stories of some tasks
            net.eval(); dump = {}                                                                # (each seed's VEGA reads with its own reader, so a teacher must answer with its own)
            with torch.no_grad():
                for t_ in [int(x) for x in os.environ.get("DISTILL_TASKS", "17").split(",")]:
                    if COPY and WIKI_QA and t_ in WQ.KINDS: dump.update(dump_copy(t_)); continue     # Stage 127: copied answers (the pointer), numbers only
                    its = tasks[t_]["train"][:int(os.environ.get("DUMP_N", 10 ** 9))]; L_ = []
                    for k0 in range(0, len(its), 32): lg_, _ = net(*batch(its[k0:k0 + 32])); L_.append(lg_.numpy().astype(np.float32))
                    dump[str(t_)] = np.concatenate(L_); dump["id_" + str(t_)] = item_ids(its); y_ = np.array([i["y"] for i in its]); print("teacher answers, task", t_, len(its), "stories, right:", float((dump[str(t_)].argmax(1) == y_).mean()), flush=True)   # (Stage 118: + id_: which stories)
            if WIKI_QA:                                                                          # Stage 127: no text in the file - the answer list by its fingerprint
                os.makedirs(os.path.dirname(os.path.abspath(os.environ["DUMP_TEACH"])), exist_ok=True)
                np.savez_compressed(os.environ["DUMP_TEACH"], cands_crc=np.array([cands_crc()], np.int64), **dump); raise SystemExit
            np.savez_compressed(os.environ["DUMP_TEACH"], cands=np.array([" ".join(c) for c in allc]), **dump); raise SystemExit
        if os.environ.get("HYBRID_DUMP"):                                                      # Stage 122: what the fast networks know about each question, for the spiking cortex to act on
            net.eval(); hd = {}                                                                  # per item: answer probabilities' top, margin, spread; the know head; right or wrong; never told
            with torch.no_grad():
                for part in ("train", "test"):
                    F, R, U, K = [], [], [], []
                    for t_ in [int(x) for x in os.environ.get("HYB_TASKS", "1,2,3,4,5").split(",")]:
                        if t_ not in tasks: continue
                        its = tasks[t_][part][:int(os.environ.get("HYB_N", 400))]
                        for k0 in range(0, len(its), 32):
                            ch = its[k0:k0 + 32]; lg_, _ = net(*batch(ch)); p_ = torch.softmax(lg_, -1); top = p_.topk(2, -1).values
                            ent = -(p_ * p_.clamp_min(1e-9).log()).sum(-1) / np.log(p_.shape[-1])
                            kn = torch.sigmoid(net.know_logit) if KNOW else torch.ones(len(ch))
                            F.append(torch.stack([top[:, 0], top[:, 0] - top[:, 1], ent, kn], 1).numpy())
                            y_ = torch.tensor([i["y"] for i in ch]); R.append((lg_.argmax(-1) == y_).numpy())
                            U.append(np.array([1 if i["ans"] == ("unknown",) else 0 for i in ch])); K.append(np.full(len(ch), t_))
                    hd[part + "_x"] = np.concatenate(F).astype(np.float32); hd[part + "_right"] = np.concatenate(R); hd[part + "_never"] = np.concatenate(U); hd[part + "_kind"] = np.concatenate(K)
                    print("hybrid dump", part, len(hd[part + "_x"]), "items, fast networks right:", float(hd[part + "_right"].mean()), "never told:", float(hd[part + "_never"].mean()), flush=True)
            np.savez_compressed(os.environ["HYBRID_DUMP"], **hd); raise SystemExit
        if os.environ.get("THINK_EVAL"):                                                       # Stage 109: think until sure, up to HOPS thoughts (Stage 110: up to THINK_MAX)
            net.eval(); res = {}; ths = [0.9, 0.99]; NM = max(HOPS, THINK_MAX)
            ET = [int(x) for x in os.environ["EVAL_TASKS"].split(",")] if os.environ.get("EVAL_TASKS") else T   # Stage 111: quick checks test these tasks only
            with torch.no_grad():
                for t in ET:
                    if WIKI_QA and t in WQ.KINDS: continue                                      # (Stage 126: copied answers have no list index)
                    its = tasks[t]["test"][:NT]; L = {n: [] for n in range(1, NM + 1)}; Y = []; HIT = []; HS = []
                    for k0 in range(0, len(its), 32):
                        ch = its[k0:k0 + 32]; bt = batch(ch); Y.append(np.array([i["y"] for i in ch]))
                        for n in range(1, NM + 1):
                            net.n_loop = n if n > HOPS else None; net.n_think = torch.full((len(ch),), n, dtype=torch.long) if n < HOPS else None
                            net.want_steps = n == NM; lg_, _ = net(*bt); L[n].append(torch.softmax(lg_, -1).numpy())
                            if n == NM:                                                         # did thought k land on link k? where would it stop?
                                for i, x in enumerate(ch):
                                    sp = x.get("supp") or []; HIT.append([int(net.all_atts[j][i].argmax()) == sp[j] for j in range(min(len(sp), NM))])
                                if TRIAL:                                                       # Stage 111: think, check, think again only if the check says wrong
                                    ok = torch.sigmoid(net.checks) >= CHECK_TH; hj = torch.where(ok.any(1), ok.float().argmax(1), torch.full((len(ch),), NM - 1, dtype=torch.long))
                                    SL = torch.stack(net.step_lg, 1); sl = SL[torch.arange(len(ch)), hj]; yy = torch.tensor([i["y"] for i in ch])
                                    HS.append(np.stack([sl.argmax(1).numpy(), hj.numpy() + 1, (SL.argmax(-1) == yy[:, None]).any(1).numpy(),
                                                        (ok == (SL.argmax(-1) == yy[:, None])).float().mean(1).numpy()], 1))
                                elif PONDER_COST:
                                    stopped = 1 - torch.cumprod(1 - net.halts, 1); hj = (stopped >= 0.5).float().argmax(1); hj = torch.where((stopped >= 0.5).any(1), hj, torch.full_like(hj, NM - 1))
                                    sl = torch.stack(net.step_lg, 1)[torch.arange(len(ch)), hj]; HS.append(np.stack([sl.argmax(1).numpy(), hj.numpy() + 1], 1))
                        net.n_think = None; net.n_loop = None; net.want_steps = False
                    Y = np.concatenate(Y); P = {n: np.concatenate(L[n]) for n in L}; pred = {n: P[n].argmax(1) for n in P}; conf = {n: P[n].max(1) for n in P}
                    dep = np.array([len(i["supp"]) if i.get("supp") else 0 for i in its])
                    def adaptive(th, start=2):
                        out = pred[NM].copy(); used = np.full(len(Y), NM); done = np.zeros(len(Y), bool)
                        for n in range(start, NM + 1):
                            ok = ~done & ((conf[n] >= th) | (n == NM)); out[ok] = pred[n][ok]; used[ok] = n; done |= ok
                        return out, used
                    r = {f"after_{n}": round(float((pred[n] == Y).mean()), 4) for n in pred}
                    for th in ths:
                        o, u = adaptive(th); r[f"sure{th}"] = dict(acc=round(float((o == Y).mean()), 4), mean_thoughts=round(float(u.mean()), 2))
                    o, u = adaptive(0.99); wr = o != Y                                                  # told "wrong": try the next-best answer of the thought it stopped at
                    if wr.any():
                        Pu = np.stack([P[int(n)][i] for i, n in enumerate(u)]); Pu[np.arange(len(Y)), o] = -1
                        r["second_try"] = dict(wrong=int(wr.sum()), right_on_second=round(float((Pu.argmax(1)[wr] == Y[wr]).mean()), 4), after_two_tries=round(float(1 - (wr & (Pu.argmax(1) != Y)).mean()), 4))
                    if HS: HS = np.concatenate(HS); r["halt"] = dict(acc=round(float((HS[:, 0] == Y).mean()), 4), mean_thoughts=round(float(HS[:, 1].mean()), 2))   # Stage 110: its own stop
                    if TRIAL and len(HS): r["halt"].update(any_try_right=round(float(HS[:, 2].mean()), 4), check_agrees=round(float(HS[:, 3].mean()), 4))   # Stage 111
                    if t == 21:                                                                 # by the number of recalls the question needs
                        o, u = adaptive(0.99); r["by_recalls"] = {int(d): dict(n=int((dep == d).sum()), **{f"after_{n}": round(float((pred[n][dep == d] == Y[dep == d]).mean()), 3) for n in pred},
                                                                     sure=round(float((o[dep == d] == Y[dep == d]).mean()), 3), thoughts=round(float(u[dep == d].mean()), 2),
                                                                     **(dict(halt=round(float((HS[dep == d, 0] == Y[dep == d]).mean()), 3), halt_thoughts=round(float(HS[dep == d, 1].mean()), 2)) if len(HS) else {}),
                                                                     **(dict(any_try_right=round(float(HS[dep == d, 2].mean()), 3)) if TRIAL and len(HS) else {}),
                                                                     links_all_right=round(float(np.mean([all(h) for h, dd in zip(HIT, dep) if dd == d])), 3),
                                                                     link_right=[round(float(np.mean([h[j] for h, dd in zip(HIT, dep) if dd == d])), 3) for j in range(min(int(d), NM))]) for d in sorted(set(dep))}
                    res[tasks[t]["name"]] = r; print(tasks[t]["name"], r, flush=True)
            os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "think_" + os.path.basename(path).replace(".pt", ".json")), "w"), indent=1)
            net.train()                                                                         # Stage 110: carry on to the full test (speech, time, ...) as well
        if os.environ.get("PONDER_EVAL"):                                                      # Stage 108: two thoughts, check, a third only if unsure
            net.eval(); res = {}; thr = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
            with torch.no_grad():
                for t in T:
                    its = tasks[t]["test"][:NT]; P2, Y2, Y3, Y, C2 = [], [], [], [], []; Q2, Q3, C3 = [], [], []
                    for k0 in range(0, len(its), 32):
                        ch = its[k0:k0 + 32]; bt = batch(ch)
                        net.skip = torch.ones(len(ch), dtype=torch.bool); lg2, _ = net(*bt); net.skip = None
                        if CHECK: C2.append(torch.sigmoid(net.check_logit).numpy())
                        lg3, _ = net(*bt); Q2.append(torch.softmax(lg2, -1).numpy()); Q3.append(torch.softmax(lg3, -1).numpy())
                        if CHECK: C3.append(torch.sigmoid(net.check_logit).numpy())
                        pr = torch.softmax(lg2, -1); P2.append(pr.max(1).values.numpy()); Y2.append(pr.argmax(1).numpy()); Y3.append(lg3.argmax(1).numpy()); Y.append(np.array([i["y"] for i in ch]))
                    P2, Y2, Y3, Y = map(np.concatenate, (P2, Y2, Y3, Y))
                    r = dict(two=round(float((Y2 == Y).mean()), 4), three=round(float((Y3 == Y).mean()), 4),
                             perfect_check=round(float(np.where(Y2 == Y, True, Y3 == Y).mean()), 4),
                             check_says_wrong_when_wrong=round(float((P2[Y2 != Y] < 0.9).mean()), 4) if (Y2 != Y).any() else None)
                    for th in thr: ok = P2 >= th; r[f"check{th}"] = dict(acc=round(float(np.where(ok, Y2 == Y, Y3 == Y).mean()), 4), stopped_at_two=round(float(ok.mean()), 4))
                    Q2, Q3 = np.concatenate(Q2), np.concatenate(Q3); ix = np.arange(len(Y)); stop = P2 >= 0.99; dis = Y2 != Y3   # Stage 108c: a second opinion when the third thought disagrees
                    pick = dict(third=Y3, surer=np.where(Q2[ix, Y2] >= Q3[ix, Y3], Y2, Y3), both=(Q2 + Q3).argmax(1),
                                fits_after_three=np.where(Q3[ix, Y2] >= Q3[ix, Y3], Y2, Y3))       # last: the third-thought view of both answers (= third)
                    if CHECK: C3_ = np.concatenate(C3); C2_ = np.concatenate(C2); pick["check"] = np.where(C2_ >= C3_, Y2, Y3)
                    r["disagree"] = round(float(dis.mean()), 4); r["disagree_two_right"] = round(float(((Y2 == Y) & dis).mean()), 4); r["disagree_three_right"] = round(float(((Y3 == Y) & dis).mean()), 4)
                    for nm, pk in pick.items():
                        fin = np.where(stop, Y2, pk); r[f"second_opinion_{nm}"] = dict(acc=round(float((fin == Y).mean()), 4), always_three_then_judge=round(float((pk == Y).mean()), 4))
                    if CHECK:
                        C2 = np.concatenate(C2)
                        for th in thr: ok = C2 >= th; r[f"learned{th}"] = dict(acc=round(float(np.where(ok, Y2 == Y, Y3 == Y).mean()), 4), stopped_at_two=round(float(ok.mean()), 4))
                    res[tasks[t]["name"]] = r; print(tasks[t]["name"], r, flush=True)
            os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "ponder_" + os.path.basename(path).replace(".pt", ".json")), "w"), indent=1)
            return res
        if os.environ.get("TRYAGAIN"):                                                         # Stage 108: told "wrong", VEGA tries again
            net.eval(); res, exs = {}, {}
            with torch.no_grad():
                for t in T:
                    its = tasks[t]["test"][:NT]; aset = {i["cands"][i["y"]] for i in tasks[t]["test"]}; n_w, s_ans, s_mem, s_both, chance = 0, 0, 0, 0, []
                    for k0 in range(0, len(its), 32):
                        ch = its[k0:k0 + 32]; y = np.array([i["y"] for i in ch]); bt = batch(ch)
                        net.inhibit = None; lg1, scs = net(*bt); p1 = lg1.argmax(1).numpy()
                        th1 = [list(x) for x in getattr(net, "think_said", [])]
                        lga = lg1.clone(); lga[torch.arange(len(ch)), torch.tensor(p1)] = -1e9; pa = lga.argmax(1).numpy()   # just avoid the same answer
                        inh = torch.zeros(len(ch), scs[0].shape[1])
                        for sc_ in scs: inh[torch.arange(len(ch)), sc_.argmax(1)] = 1.0                                       # the memories it leaned on
                        net.inhibit = inh; lg2, _ = net(*bt); pm = lg2.argmax(1).numpy()                                  # look again, elsewhere in memory
                        th2 = [list(x) for x in getattr(net, "think_said", [])]
                        lgb = lg2.clone(); lgb[torch.arange(len(ch)), torch.tensor(p1)] = -1e9; pb = lgb.argmax(1).numpy()
                        net.inhibit = None
                        wrong = p1 != y; n_w += int(wrong.sum())
                        s_ans += int((wrong & (pa == y)).sum()); s_mem += int((wrong & (pm == y)).sum()); s_both += int((wrong & (pb == y)).sum())
                        chance += [1 / max(1, len(aset) - 1) for i, w_ in zip(ch, wrong) if w_]                   # chance among the answers this task ever uses
                        for i in np.nonzero(wrong)[0][:2]:
                            if len(exs.get(tasks[t]["name"], [])) < 2 and th1:
                                exs.setdefault(tasks[t]["name"], []).append(dict(q=" ".join(ch[i]["q"]), first=[" ".join(x[i]) for x in th1], answer1=ch[i]["cands"][p1[i]],
                                                                                 second=[" ".join(x[i]) for x in th2], answer2=ch[i]["cands"][pb[i]], right=ch[i]["cands"][y[i]]))
                    res[tasks[t]["name"]] = dict(first_try=round(1 - n_w / len(its), 4), wrong=n_w,
                                                 retry_other_answer=round(s_ans / max(1, n_w), 4), retry_look_again=round(s_mem / max(1, n_w), 4),
                                                 retry_both=round(s_both / max(1, n_w), 4), chance=round(float(np.mean(chance)) if chance else 0, 4))
                    print(tasks[t]["name"], res[tasks[t]["name"]], flush=True)
            os.makedirs(OUT, exist_ok=True)
            json.dump(dict(model=os.path.basename(path), tryagain=res, examples=exs), open(os.path.join(OUT, "tryagain_" + os.path.basename(path).replace(".pt", ".json")), "w"), indent=1)
            return res
        if os.environ.get("PROBE_SPACE") and SPACE:                                          # what the map made of each sentence
            net.eval()
            err = []
            for k in range(0, 400, 32):                                                       # does the map read the path's displacement?
                its = tasks[19]["test"][k:k + 32]
                with torch.no_grad(): net(*batch(its))
                err += ((net.space["delta"] - torch.tensor([np.sum([MOVES[w] for w in it["ans"]], 0) for it in its], dtype=torch.float32)).abs() < 0.5).all(-1).tolist()
            print("path questions where the map's displacement is within half a step of the true one:", round(float(np.mean(err)), 3))
            for t in (17, 19, 1):
                for it in tasks[t]["test"][:2]:
                    with torch.no_grad(): lg, _ = net(*batch([it]))
                    print(f"\n{tasks[t]['name']} Q: {' '.join(it['q'])} | answer {it['ans']} | said {it['cands'][int(lg.argmax())]} | delta {[round(x, 2) for x in net.space['delta'][0].tolist()]}")
                    for sn, g, d in zip(it["sents"], net.space["gate"][0].tolist(), net.space["d"][0].tolist()): print(f"    gate {g:.2f} d ({d[0]:+.2f}, {d[1]:+.2f})  {' '.join(sn)}")
            raise SystemExit
        out = dict(seed=a.seed, questions=QUESTIONS, training=log, tasks={}, step_hits={}, **(dict(nights=NIGHT.log) if NIGHT is not None else {}),
                   **(dict(dopamine=json.load(open(path[:-3] + "_dopamine.json"))) if (DOPA_ON or DOPA_LP) and os.path.exists(path[:-3] + "_dopamine.json") else {}),
                   config=dict(reader=os.path.basename(os.environ.get("BIG_READER", "") or os.environ.get("STORY_READER", "")) or "stage 73", sup=a.sup, roles=ROLES, sem=SEM, space=SPACE, space_sup=SPACE_SUP, entities=ENTITIES, reward=REWARD, hindsight=HINDSIGHT, passages=bool(PASS), one_answer_list=len(allc), hops=HOPS, tag=tag, n_params=sum(p.numel() for p in net.parameters()), **(dict(life_mix=LIFE_MIX, day_sup=DAY_SUP) if LIFE_MIX or DAY_SUP else {}), **(dict(day_recall=1) if DAY_RECALL else {}), **(dict(copy=int(COPY), novel=int(NOVEL)) if COPY or NOVEL else {}), **(dict(wiki_qa=1) if WIKI_QA else {}), **(dict(small=SMALL) if SMALL else {}), **(dict(wiki_topic=len(WQ.TOPIC)) if WIKI_QA and WQ.TOPIC else {})))
        for t in T:
            hops = []; acc = accuracy(tasks[t]["test"][:NT], hops); out["tasks"][tasks[t]["name"]] = round(acc, 4)
            if hops: out["step_hits"][tasks[t]["name"]] = [round(float(np.mean([h[j] for h in hops if len(h) > j])), 3) for j in range(max(map(len, hops)))]   # does recall step j land on supporting sentence j?
            print(tasks[t]["name"], round(acc, 4), out["step_hits"].get(tasks[t]["name"]), flush=True)
        if WIKI_QA:                                                                           # Stage 126: reading real pages - right, source right, right page
            def wq_run(ch):
                lg_, scs_ = net(*batch(ch)); p_, c_ = copy_pick(lg_, ch); w_ = net.cp["wid"]; g_ = net.cp["g"].reshape(-1)
                pk = torch.zeros(len(ch), int(w_.max()) + 1).scatter_add(1, w_, net.cp["p"] * (w_ > 0)).argmax(1)
                return [dict(right=a_ == tgt(i), copied=bool(c), first=int(scs_[0][k].argmax()), gate=float(g_[k]), pointer=(M.itos[int(j)],) == tgt(i),
                             oov=M.stoi[i["ans"][0]] >= M.V) for k, (a_, c, i, j) in enumerate(zip(p_, c_.tolist(), ch, pk))]
            out["wiki"] = WQ.evaluate({**{tasks[t]["name"]: tasks[t]["test"][:NT] for t in T if t in WQ.KINDS}, **{g_: v_[:NT] for g_, v_ in WQ.GENERAL.items()}}, wq_run, net); out["wiki"]["build"] = WQ.STATS   # (Stage 127: + other topics' pages)
        if LIFE or TL:                                                                        # Stage 100: how recall holds up with time
            import stage100 as S100
            allt = [it for t in (TL or T) for it in tasks[t]["test"][:NT] if it["kind"] != "never"]
            out["life_by_delay"] = {k: dict(n=len(g), acc=round(accuracy(g), 4)) for k, g in S100.by_delay(allt).items()}
            print("by delay (days):", out["life_by_delay"], flush=True)
            if DAYSTAMP and (DAY_SUP or os.environ.get("DAY_EVAL")):                         # Stage 118: the age the day head reads off "N days ago" (first thought)
                its = [it for t in (TL or T) for it in tasks[t]["test"][:NT] if it.get("days_back")]; ta_ = []; net.eval()
                with torch.no_grad():
                    for k0 in range(0, len(its), 32): net(*batch(its[k0:k0 + 32])); ta_ += net.day_ta[0].tolist()
                net.train(); ta_, db_ = np.array(ta_), np.array([it["days_back"] for it in its])
                out["day_head"] = {f"{lo}-{hi}": dict(n=int(m.sum()), read=round(float(ta_[m].mean()), 2), abs_err=round(float(np.abs(ta_ - db_)[m].mean()), 2))
                                   for lo, hi in ((1, 1), (2, 3), (4, 7), (8, 14), (15, 29)) for m in [(db_ >= lo) & (db_ <= hi)] if m.any()}
                print("day head, days asked -> read:", out["day_head"], flush=True)
                if DAY_RECALL:                                                                  # Stage 119: how hard the day steers recall (first thought, these questions)
                    net.eval()
                    with torch.no_grad(): gs = torch.cat([(net(*batch(its[k0:k0 + 32])), net.day_rg[0])[1] for k0 in range(0, len(its), 32)]) if its else torch.zeros(1, 2)
                    net.train()
                    out["day_recall_gain"] = dict(shut_younger=round(float(gs[:, 0].mean()), 3), prefer_closest=round(float(gs[:, 1].mean()), 3)); print("day recall gains:", out["day_recall_gain"], flush=True)
        if THINK:                                                                             # Stage 106b: are VEGA's inner steps true?
            out["thoughts"], out["thought_examples"] = {}, {}
            net.eval()
            for t in T:
                its = [it for it in tasks[t]["test"][:NT][:320] if it.get("supp") and not (WIKI_QA and t in WQ.KINDS)]   # (Stage 126: no page text in the outputs)
                if not its: continue
                right = [[] for _ in range(HOPS)]; ex = []; cright = []
                with torch.no_grad():
                    for k0 in range(0, len(its), 32):
                        ch = its[k0:k0 + 32]; net(*batch(ch))
                        if CONCLUDE: cright += [w == list(it.get("say") or conclusion(it["q"], it["ans"])) for w, it in zip(net.conc_said, ch)]
                        for k_, said in enumerate(net.think_said):
                            for i, it in enumerate(ch):
                                if len(it["supp"]) > k_: right[k_].append(said[i] == list(it["sents"][it["supp"][k_]]))
                        if not ex: ex = [dict(q=" ".join(it["q"]), thoughts=[" ".join(net.think_said[k_][i]) for k_ in range(len(net.think_said))],
                                              conclusion=" ".join(net.conc_said[i]) if CONCLUDE else None, answer=" ".join(it["ans"])) for i, it in enumerate(ch[:3])]
                out["thoughts"][tasks[t]["name"]] = [round(float(np.mean(x)), 3) if x else None for x in right]; out["thought_examples"][tasks[t]["name"]] = ex
                if CONCLUDE: out.setdefault("conclusions", {})[tasks[t]["name"]] = round(float(np.mean(cright)), 3)
            net.train(); print("inner steps true (per step):", out["thoughts"], flush=True)
        if SPEAK:                                                                             # Stage 105: what VEGA says, and whether it understands it
            out["speech"], out["speech_examples"] = {}, {}
            for t in T:
                its = [it for it in tasks[t]["test"][:NT] if it.get("say")]
                if not its: continue
                said, kp = [], []
                net.eval()
                with torch.no_grad():
                    for k0 in range(0, len(its), 32):
                        ch = its[k0:k0 + 32]; lg_, _ = net(*batch(ch)); said += net.speak(net.ctx, **(dict(fill=fill_of(lg_, ch)) if COPY else {}))
                        if KNOW: kp += torch.sigmoid(net.know_logit).tolist()
                net.train()
                exact = np.mean([w == list(it["say"]) for w, it in zip(said, its)])
                has = np.mean([all(x in w for x in it["ans"]) for w, it in zip(said, its)])
                back = [dict(sents=[w if w else ["nothing"]], q=it["q"], cands=it["cands"], y=it["y"], supp=None) for w, it in zip(said, its)]
                selfr = accuracy(back)                                                        # inner speech: answer the question from its own sentence alone
                out["speech"][tasks[t]["name"]] = dict(exact=round(float(exact), 4), answer_in_sentence=round(float(has), 4), self_read=round(selfr, 4))
                if KNOW:                                                                      # the "i do not know" self-check
                    told = [it["ans"] != ("unknown",) for it in its]; idk = [w == ["i", "do", "not", "know"] for w in said]
                    out["speech"][tasks[t]["name"]].update(
                        check_right=round(float(np.mean([(p > 0.5) == k for p, k in zip(kp, told)])), 4),           # memory check agrees with the truth
                        consistent=round(float(np.mean([(p <= 0.5) == d for p, d in zip(kp, idk)])), 4))            # what it said agrees with its own check
                out["speech_examples"][tasks[t]["name"]] = [dict(q=" ".join(it["q"]), said=" ".join(w), want=" ".join(it["say"])) for w, it in list(zip(said, its))[:4]]
            print("speech:", out["speech"], flush=True); print("examples:", out["speech_examples"], flush=True)
        out["passed_95"] = int(sum(v >= 0.95 for v in out["tasks"].values())); out["mean_error"] = round(100 * (1 - np.mean(list(out["tasks"].values()))), 2)
        for nm_, ts_ in ((("babi", [t for t in T if t < 31]), ("life", TL)) if TL else ()):    # Stage 118: the two halves apart
            v_ = [out["tasks"][tasks[t]["name"]] for t in ts_]
            if v_: out[nm_ + "_passed_95"] = int(sum(x >= 0.95 for x in v_)); out[nm_ + "_mean_error"] = round(100 * (1 - np.mean(v_)), 2); print(nm_, "mean error", out[nm_ + "_mean_error"], "passed", out[nm_ + "_passed_95"], "of", len(v_), flush=True)
        out["recipe"] = dict(wd=a.wd, sched=a.sched, drop=a.drop, mix=a.mix, prio=a.prio, fade=a.fade, aug=a.aug, val=a.val, rel=a.rel, daystamp=a.daystamp, speak=a.speak, know=a.know, monitor=a.monitor, wm=a.wm, think=a.think, conclude=a.conclude, seq=a.seq)
        if a.val:
            out["val"] = {tasks[t]["name"]: round(accuracy(tasks[t]["val"][:NT]), 4) for t in T}
            out["val_mean_error"] = round(100 * (1 - np.mean(list(out["val"].values()))), 2)
            for nm_, ts_ in ((("babi", [t for t in T if t < 31]), ("life", TL)) if TL else ()):
                if ts_: out[nm_ + "_val_mean_error"] = round(100 * (1 - np.mean([out["val"][tasks[t]["name"]] for t in ts_])), 2)
        out["train_sample"] = {tasks[t]["name"]: round(accuracy(tasks[t]["train"][:300]), 4) for t in T}       # how well it knows what it practised
        if a.prio: out["task_weights"] = {tasks[t]["name"]: round(float(w), 4) for t, w in zip(T, tw)}
        out["world"] = {k: round(accuracy([world_item(it) for it in v]), 4) for k, v in W.test_sets(seed=0).items() for v in [v[:NT]]}
        if PASS:
            out["passages"], out["passages_reader"], out["passages_both"], out["passages_most_frequent"] = {}, {}, {}, {}
            for bd, its in PASS["test"].items():
                its = its[:NT]; y = np.array([it["y"] for it in its]); net.eval(); hz = []
                with torch.no_grad():
                    for k0 in range(0, len(its), 32): hz.append(torch.log_softmax(net(*batch(its[k0:k0 + 32]))[0], -1).numpy())
                net.train(); hz = np.concatenate(hz)
                lp = np.array(M.logp([it["sent"][:it["pos"]] + [c[0]] + it["sent"][it["pos"] + 1:] for it in its for c in it["cands"]])).reshape(len(its), -1)
                flat = [[w for s in it["sents"] for w in s] for it in its]
                out["passages"][bd] = round(float(np.mean(hz.argmax(1) == y)), 4); out["passages_reader"][bd] = round(float(np.mean(lp.argmax(1) == y)), 4)
                out["passages_both"][bd] = round(float(np.mean((hz + lp - lp.max(1, keepdims=True)).argmax(1) == y)), 4)
                if hasattr(M, "score"):                                                           # Stage 95: the big reader after reading the passage (sentences end-marked)
                    ctx = []
                    for it in its: ctx += [[w for sn in it["sents"] for w in sn + ["</s>"]]] * len(it["cands"])
                    lc = M.score(ctx, [it["sent"][:it["pos"]] + [c[0]] + it["sent"][it["pos"] + 1:] for it in its for c in it["cands"]]).reshape(len(its), -1)
                    out.setdefault("passages_reader_context", {})[bd] = round(float(np.mean(lc.argmax(1) == y)), 4)
                    out.setdefault("passages_both_context", {})[bd] = round(float(np.mean((hz + lc - lc.max(1, keepdims=True)).argmax(1) == y)), 4)
                if os.environ.get("STORY_READER"):                                                # the reading network after reading the passage (Stage 91)
                    import story_reader as SR
                    lc = SR.context_logp(M, [f for f, it in zip(flat, its) for _ in it["cands"]], [it["sent"][:it["pos"]] + [c[0]] + it["sent"][it["pos"] + 1:] for it in its for c in it["cands"]]).reshape(len(its), -1)
                    out.setdefault("passages_reader_context", {})[bd] = round(float(np.mean(lc.argmax(1) == y)), 4)
                    out.setdefault("passages_both_context", {})[bd] = round(float(np.mean((hz + lc - lc.max(1, keepdims=True)).argmax(1) == y)), 4)
                out["passages_most_frequent"][bd] = round(float(np.mean([max(range(len(it["cands"])), key=lambda j: (f.count(it["cands"][j][0]), -j)) == it["y"] for it, f in zip(its, flat)])), 4)
            print({k: out[k] for k in out if k.startswith("passages")}, flush=True)
        if 22 in tasks and any("tomi" in it for it in tasks[22]["test"]):                     # Stage 115: ToMi by question type, story type, and belief
            grp = {}
            for it in tasks[22]["test"]:
                qk, sk = it["tomi"]
                fb = qk.endswith("_tom") and not qk.endswith("no_tom")
                g = qk if qk in ("reality", "memory") else ("first order" if qk.startswith("first") else "second order") + (", false belief" if fb else ", true belief")
                for key in (qk, "story: " + sk, "group: " + g): grp.setdefault(key, []).append(it)
            out["tomi"] = {k: dict(n=len(v), acc=round(accuracy(v), 4)) for k, v in sorted(grp.items())}
            print("tomi", {k: v["acc"] for k, v in out["tomi"].items() if k.startswith("group")}, flush=True)
        if PERSPECTIVE:                                                                       # Stage 120: the gate's gains; how well the kind head (and the witness head) read the tests
            net.eval(); pr = dict(gains=[round(float(x), 3) for x in net.persp_g], fixed=PERSP_FIX or None, source=PERSP_SRC); st_ = {}
            with torch.no_grad():
                for t in T:
                    its = tasks[t]["test"][:NT if t == 22 else min(NT or 200, 200)]
                    for k0 in range(0, len(its), 32):
                        net(*batch(its[k0:k0 + 32])); kd = net.persp_kind; pk = torch.softmax(net.persp_lg, -1)
                        for j in range(len(kd)):                                               # gate = how hard an unseen sentence is held back
                            st_.setdefault(f"tomi kind {int(kd[j])}" if t == 22 else "other tasks", []).append([float(pk[j].argmax() == kd[j]), float(30 * (net.persp_g * pk[j, 1:]).sum())]
                                + ([float(((net.persp_wl[j] > 0).float() == net.persp_Wr[j]).float()[:, net.persp_m[j] > 0].mean())] if PERSP_WIT and kd[j] > 0 else []))
            pr.update({k: dict(n=len(v), kind_right=round(float(np.mean([x[0] for x in v])), 4), gate=round(float(np.mean([x[1] for x in v])), 3),
                               **({"witness_right": round(float(np.mean([x[2] for x in v])), 4)} if len(v[0]) > 2 else {})) for k, v in sorted(st_.items())})
            net.train(); out["perspective"] = pr; print("perspective:", pr, flush=True)
        if os.environ.get("HAY_EVAL"):                                                          # Stage 113: the haystack test, built the same way for every network
            pool1 = noise_pool(1); out["haystack"] = {}; NH = int(os.environ.get("HAY_NTEST", 300))
            for HN in [int(x) for x in os.environ["HAY_EVAL"].split(",")]:
                hr = np.random.default_rng(1212); out["haystack"][str(HN)] = {}
                for t_ in [t for t in T if t < 31]:                                              # (Stage 118: bAbI only)
                    its = [pad_story(it, HN, hr, pool1) for it in tasks[t_]["test"][:NH]]
                    out["haystack"][str(HN)][tasks[t_]["name"]] = round(accuracy(its), 4)
                print("haystack", HN, "mean", round(float(np.mean(list(out["haystack"][str(HN)].values()))), 4), out["haystack"][str(HN)], flush=True)
        if NOVEL:                                                                               # Stage 120: the same test questions, people and pets renamed with made-up names
            def nov_eval(its):                                                                  # right; answered by copying; right where the list lacks the answer; speech
                hit, cop, ex, has, gt, pr = [], [], [], [], [], []; net.eval()
                with torch.no_grad():
                    for k0 in range(0, len(its), 32):
                        ch = its[k0:k0 + 32]; lg_, _ = net(*batch(ch)); p_, c_ = copy_pick(lg_, ch) if COPY else ([tuple(i["cands"][int(j)]) for j, i in zip(lg_.argmax(1), ch)], torch.zeros(len(ch), dtype=torch.bool))
                        hit += [a_ == tgt(i) for a_, i in zip(p_, ch)]; cop += c_.tolist()
                        if COPY:                                                                # the gate; the pointer's own pick (its most likely stored word) right?
                            w_ = net.cp["wid"]; pk = torch.zeros(len(ch), int(w_.max()) + 1).scatter_add(1, w_, net.cp["p"] * (w_ > 0)).argmax(1)
                            gt += net.cp["g"].tolist(); pr += [(M.itos[int(j)],) == tgt(i) for j, i in zip(pk, ch)]
                        if SPEAK and all(i.get("say") for i in ch):
                            said = net.speak(net.ctx, **(dict(fill=fill_of(lg_, ch)) if COPY else {})); ex += [w == list(i["say"]) for w, i in zip(said, ch)]; has += [all(x in w for x in i["ans"]) for w, i in zip(said, ch)]
                net.train(); hit, off = np.array(hit), np.array([i["y"] < 0 for i in its]); r = dict(n=len(its), acc=round(float(hit.mean()), 4), copied=round(float(np.mean(cop)), 4))
                if COPY: r.update(gate=round(float(np.mean(gt)), 4), pointer_right=round(float(np.mean(pr)), 4))
                if off.any(): r.update(n_off_list=int(off.sum()), acc_off_list=round(float(hit[off].mean()), 4))
                if ex: r.update(speech_exact=round(float(np.mean(ex)), 4), answer_in_sentence=round(float(np.mean(has)), 4), example=[" ".join(its[0]["q"]), " ".join(its[0]["say"]), " ".join(said[0]) if len(its) <= 32 else None])
                return r
            out["novel"] = {}
            for t in T:
                nv = [x for k, x in enumerate(tasks[t]["test"][:NT]) for x in [novel(x, 1, x["lref"] if isinstance(x.get("lref"), (int, np.integer)) else ("test", t, k))] if x is not None]
                if nv: out["novel"][tasks[t]["name"]] = nov_eval(nv); print("novel names:", tasks[t]["name"], out["novel"][tasks[t]["name"]], flush=True)
            wr = np.random.default_rng(12_000); wn = {}; nw = NT or 1000                       # the small world's stories (Stage 74) with made-up names
            for want, k in (("carried", nw // 2), ("who_has", nw // 4), ("where_person", nw - nw // 2 - nw // 4)):
                while len(wn.setdefault(want, [])) < k:
                    x = W.question(wr, *W.story(wr, NV[1], W.OBJECTS, W.PLACES, int(wr.integers(4, 11))), W.PLACES, want)
                    if x: wn[want].append(world_item(x))
            for want in wn: out["novel"]["world_" + want] = nov_eval(wn[want])
            print("novel names, world:", {k: v for k, v in out["novel"].items() if k.startswith("world")}, flush=True)
            v_ = [v["acc"] for k, v in out["novel"].items() if not k.startswith("world")]; out["novel_mean_acc"] = round(float(np.mean(v_)), 4) if v_ else None
        json.dump(out, open(os.path.join(OUT, f"{tag}s{a.seed}.json"), "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "training"})[:3000], flush=True)
        raise SystemExit

    if os.environ.get("CHAT") or os.environ.get("CHAT_EXPORT"):                                  # Stage 128b: the reader straight from its word list (no books needed)
        import grow_vocab as GV_; run(GV_.load_reader(a.seed), None, None, a.seed, {}); return
    GM.evaluate = run; OO.DATA = "/home/claude/models/day_night/year4_cycle"; OO.OUT = "/tmp/hippo_scratch"; os.makedirs(OO.OUT, exist_ok=True)
    OO.run(argparse.Namespace(cond="books", seed=a.seed))


if __name__ == "__main__":
    main()
