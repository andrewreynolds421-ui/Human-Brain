# The VEGA app

A desktop window for talking to VEGA's trained networks. Every answer comes from VEGA's own networks (reader,
hippocampal memory, prefrontal loop, speech), run on your computer's processor. No language model and no internet
connection is used.

## Get it

Download the newest **VEGA app** release of this repository (Releases, tag `vega-app-...`):

| System | File | Start it |
|---|---|---|
| Windows 10 / 11 | `VEGA-windows.zip` | Unzip, open the `VEGA` folder, run `VEGA.exe`. If Windows SmartScreen warns about an unknown publisher: More info, then Run anyway. |
| Mac (Apple silicon) | `VEGA-macos-apple-silicon.zip` | Unzip, right-click `VEGA.app`, Open, then Open again (the app is not signed by Apple). |
| Linux | `VEGA-linux.tar.gz` | `tar xzf VEGA-linux.tar.gz && ./VEGA/VEGA` |

Each network takes a few seconds to wake the first time its tab is opened. It needs about 1 GB of memory per tab
in use. What you tell VEGA is kept in `.vega/memory.json` in your home folder (Forget all / New story clears it).

## The three tabs

| Tab | Network | What it can do |
|---|---|---|
| Conversation | the conversation network (newest: `runs/m129_conv_copy`) | Talk about its small world: people, places, things and pets. Tell it facts, ask where things are, who has them, follow up with "it" / "she", correct it ("no, the cup is in the barn"), ask about yesterday (**Next day** moves the calendar on). It answers in its own sentences. |
| Stories | the understanding network (`runs/b125_understanding`) | bAbI-style stories: type sentences, then ask questions. Made-up names work. It answers with a word and shows the sentence its first thought landed on. Its speech was never taught, so it does not speak sentences yet. |
| Read a page | the reading network (`runs/w130_wiki_read`) | Paste a page, then give a sentence from the page with one word replaced by "what" (or `___`). It finds the sentence and copies the word: about 55% right on new Wikipedia pages, the right sentence about 93% of the time. |

**Details** shows the answer word, how sure the networks are, whether the word was copied from what it was told,
and (conversation) how sure it is that it was told anything about the question.

## How it is built

* `synthetic-connectome/scripts/vega_chat.py`: the worker. It runs a network exactly as `hippo_events.py` built and
  trained it (same code, same switches: `CHAT=<network>` stops before any lessons or tests) and answers requests.
* `app/vega_app.py`: the window. Each tab's network runs in its own process, because each was trained with its own switches.
* `app/assemble.py`: gathers the networks, the reader, the answer lists (`app/answers_*.json`, made with `CHAT_EXPORT`) and the code.
* `app/build.py`: PyInstaller, one folder per system.
* `.github/workflows/vega-app.yml`: builds Windows, Mac and Linux packages, checks each by asking every network one
  question, takes screenshots of the window, and publishes a release. It runs when anything under `app/` changes.

To use a newer network, change its `run` in `vega_chat.NETS` and push a change under `app/`.

Run without building: `python app/vega_app.py --data vega` (needs Python 3.10+, torch, numpy, tkinter; `vega` from `assemble.py`).
