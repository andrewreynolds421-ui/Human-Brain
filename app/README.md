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
| Conversation | the conversation network (newest: `runs/m129_conv_copy`) | Talk about its small world: people, places, things and pets. Tell it facts, ask where things are, who has them, follow up with "it" / "she", correct it ("no, the cup is in the barn"), ask about yesterday (**Next day** moves the calendar on). It answers in its own sentences. |
| Stories | the understanding network (`runs/b129_understanding`) | bAbI-style stories: type sentences, then ask questions. Made-up names work, and stories hidden among unrelated sentences (8% wrong with 400 of them). It answers with a word and shows the sentence its first thought landed on. Its speech was never taught, so it does not speak sentences yet. |
| Read a page | the reading network (`runs/o133_read`) | Look a topic up on Simple English Wikipedia (the box on the right, or type `look up lighthouse`; needs an internet connection) or paste any page, then ask about it. It answers with one word copied from the page and shows the sentence it used. On questions people wrote about Wikipedia paragraphs it has not seen (SQuAD, one-word answers): 28% right with one paragraph, 26% with two (a simple word-matching rule: 20%); it finds the right sentence 55% of the time. Fill-in-the-blank: 56%. Long pages are read in parts of up to 30 sentences and the answer it is surest of is kept. |

## The HUD

The panel at the top right is an animated visualizer (`app/hud.py`): rotating rings, a glowing core, a bar ring and a
confidence gauge. It shows what the app is doing: a network waking up, a question being worked on (radar sweep),
an answer arriving (the bars move with its letters, the caption types it out, the orange gauge shows how sure the
networks were) and standing by. **Look** switches between two styles, JARVIS (cyan) and RASPUTIN (red and amber),
and the choice is remembered. It is decoration around the networks, not a view inside them.
Preview it alone: `python app/hud.py`.

![VEGA with the HUD](hud_preview.png)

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

Run without building: `python app/vega_app.py --data vega` (needs Python 3.10+, torch, numpy, tkinter; `vega` from `assemble.py`).

## What is hand-written (scaffolds, not VEGA)

These parts of the app are rules, not learned; each is meant to be replaced by VEGA's own choices (VEGA charter, rule 3):

* **Where to look**: Simple English Wikipedia's own search picks the page. Later VEGA chooses what to read (rung 5 of the charter's ladder).
* **Long pages**: the app cuts a page into parts and keeps the answer VEGA is surest of. The network has learned to choose between two pages (98.5%), not yet to read a whole article.
* **Stories tab**: whether a line is a question is decided by "?" or a question word.

Pages looked up are shown with their source (Simple English Wikipedia, CC BY-SA 4.0) and stay on your computer.
