# Music Store Support — Multi-Agent Customer Support

Capstone Project 4: a supervisor-based multi-agent assistant for a digital music store,
built on LangGraph over the Chinook sample database.

> Status: skeleton. Sections marked TODO get filled in during week 4.

## What it does
- **Supervisor** routes each question to the right specialist, rejects off-topic requests,
  and handles mixed questions by calling both agents in sequence.
- **Music Catalog agent** (5 tools): albums by artist, tracks by artist, songs by genre,
  song search by title, track details.
- **Invoice agent** (4 tools): invoices by date, purchased tracks by price, support rep,
  invoice line items.
- **Identity verification** with a human-in-the-loop interrupt before any account data.
- **Preference memory** per customer, merged with set-union (never overwritten).
- **Safety**: parameterized SQL only, anti-hallucination grounding rules in every prompt.

## Setup
Requires **Python 3.12** (not 3.13).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env   # then add your OpenAI key to .env
```

## Run
```bash
python cli.py     # command-line chat (weeks 1–2)
python app.py     # Gradio web UI (week 3)
pytest            # run the tests
```

## Project layout
```
music_support/
  config.py          settings loaded from .env
  db.py              Chinook loader (in-memory SQLite via SQLAlchemy)
  state.py           LangGraph state schema
  tools/catalog.py   5 music catalog tools
  tools/invoice.py   4 invoice tools
  agents/            catalog agent, invoice agent, supervisor
  verification.py    identity verification node (interrupt)
  memory.py          preference extraction + set-union merge
  graph.py           assembles the full graph
cli.py               command-line runner
app.py               Gradio UI
tests/               pytest suite
docs/architecture.md design notes and diagram
```

## Architecture
TODO — diagram and design decisions (see docs/architecture.md).

## Demo
TODO — link to demo video.
