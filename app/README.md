# The VEGA app

A desktop window for talking to VEGA's trained networks. Every answer comes from VEGA's own networks (reader,
hippocampal memory, prefrontal loop, speech), run on your computer's processor. No language model is used; the internet
is used only to look pages up on Simple English Wikipedia (Read a page tab).

## Get it

Download the newest **VEGA app** release of this repository (Releases, tag `vega-app-...`):

| System | File | Start it |
|---|---|---|
| Windows 10 / 11 | `VEGA-windows.zip` | Unzip, open the `VEGA` folder, run `VEGA.exe`. If Windows SmartScreen warns about an unknown publisher: More info, then Run anyway. |
| Linux | `VEGA-linux.tar.gz` | `tar xzf VEGA-linux.tar.gz && ./VEGA/VEGA` |

Each network takes a few seconds to wake the first time its tab is opened. It needs about 1 GB of memory per tab
in use. What you tell VEGA is kept in `.vega/memory.json` in your home folder (Forget all / New story clears it).

## The three tabs

| Tab | Network | What it can do |
|---|---|---|
| Conversation | the conversation network (newest: `runs/r145_s1_conv`, 8 thoughts per question) | Talk about its small world: people, places, things and pets. Tell it facts, ask where things are, who has them, follow up with "it" / "she", correct it ("no, the cup is in the barn"), ask about yesterday (**Next day** moves the calendar on). It answers in its own sentences. |
| Stories | the understanding network (`runs/r145_s2_stories`, 8 thoughts per question) | bAbI-style stories: type sentences, then ask questions. Made-up names work, and stories hidden among unrelated sentences (6% wrong with 400 of them). It answers with a word and shows the sentence its first thought landed on. Its speech was never taught, so it does not speak sentences yet. |
| Read a page | the reading network (`runs/r146_s4_read`, 8 thoughts per question) | Look a topic up on Simple English Wikipedia (the box on the right, or type `look up lighthouse`; needs an internet connection) or paste any page, then ask about it. It answers with one word copied from the page and shows the sentence it used. On questions people wrote about Wikipedia paragraphs it has not seen (SQuAD, one-word answers): 34% right with one paragraph, 30% with two (a simple word-matching rule: 20%); it finds the right sentence 60% of the time. Fill-in-the-blank on unseen Wikipedia pages: 89%; with two pages to choose between: 91%. Long pages are read in parts of up to 30 sentences and the answer it is surest of is kept. |

## Ears and eyes (Stories and Read a page tabs)

| Button | Networks | What it does |
|---|---|---|
| Hear a sound file | VEGA's ears (`runs/senses_ears`, Stage 143): a fixed cochlea, a learned A1 sound code, a word recogniser and a letter speller (trained on 100 h of read books) | Cuts the sound at pauses, hears words, and adds what it heard to the story or page, so you can ask about it. On 30 s of a held-out story it hears about 56 of every 100 words said; asked about heard stories it is right 2.5% of the time (36.9% when it reads the text). |
| Listen (microphone) | the same ears | Records from your microphone until you press Stop, then hears it like a sound file. Most words will be misheard. |
| Look at a picture | VEGA's eyes (`runs/senses_eyes`, Stage 144 + seed batches): a visual-stream network trained on COCO photos to match VEGA's own reading of their descriptions | Adds "in the picture ..." with the 8 words it sees most. On held-out photos the right photo is in its top 5 of 1,000 30% of the time; a question's answer is among its 8 words 34% of the time. |

The ears and eyes are early. Write-ups: `synthetic-connectome/results/ears/README.md`, `synthetic-connectome/results/eyes_coco/README.md`.

**Details** shows the answer word, how sure the networks are, whether the word was copied from what it was told,
and (conversation) how sure it is that it was told anything about the question.

## How it is built

* `synthetic-connectome/scripts/vega_chat.py`: the worker. It runs a network exactly as `hippo_events.py` built and
  trained it (same code, same switches: `CHAT=<network>` stops before any lessons or tests) and answers requests.
* `app/vega_app.py`: the window. Each tab's network runs in its own process, because each was trained with its own switches.
* `app/assemble.py`: gathers the networks, the reader, the answer lists (`app/answers_*.json`, made with `CHAT_EXPORT`) and the code.
* `app/build.py`: PyInstaller, one folder per system.
* `.github/workflows/vega-app.yml`: builds Windows and Linux packages (a Mac build is in the file's history; GitHub gave it no machine), checks each by asking every network one
  question, takes screenshots of the window, and publishes a release. It runs when anything under `app/` changes.

To use a newer network, change its `run` in `vega_chat.NETS` and push a change under `app/`.

Run without building: `python app/vega_app.py --data vega` (needs Python 3.10+, torch, numpy, tkinter; for the ears and eyes also scipy, soundfile, rapidfuzz, sounddevice, pillow; `vega` from `assemble.py`).

## What is hand-written (scaffolds, not VEGA)

These parts of the app are rules, not learned; each is meant to be replaced by VEGA's own choices (VEGA charter, rule 3):

* **Where to look**: Simple English Wikipedia's own search picks the page. Later VEGA chooses what to read (rung 5 of the charter's ladder).
* **Long pages**: the app cuts a page into parts and keeps the answer VEGA is surest of. The network has learned to choose between two pages (98.5%), not yet to read a whole article.
* **Stories tab**: whether a line is a question is decided by "?" or a question word.
* **Ears**: where an utterance ends (a pause of 0.2 s) and whether to trust the whole-word guess or the spelling (a fixed threshold picked on held-out speech).
* **Eyes**: the 8 words shown are the highest scores minus each word's usual score; a picture is cut to its centre square.

Pages looked up are shown with their source (Simple English Wikipedia, CC BY-SA 4.0) and stay on your computer.
