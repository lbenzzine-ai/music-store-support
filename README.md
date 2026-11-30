# Music Store Support: Multi-Agent Customer Support

Capstone Project 4: a supervisor-based multi-agent assistant for a digital music store,
built with LangGraph over the Chinook sample database.

> Status: weeks 1–2 in progress. Verification, routing and both specialist agents work
> end to end from the command line. Preference memory and the Gradio UI are next.

## What it does

- **Identity verification first.** Before answering, the graph pauses (LangGraph interrupt)
  and asks for a customer ID, email or phone number. Phone numbers match in any format;
  emails ignore case. What the customer types to verify is never sent to the model.
- **Supervisor routing.** A supervisor LLM hands each question to the right specialist:
  music questions → catalog agent, account questions → invoice agent, mixed questions →
  both in turn. Off-topic questions and music questions the store has no data for
  (e.g. "most listened to album") are answered honestly without inventing anything.
- **Music Catalog agent** (5 tools): albums by artist, tracks by artist, songs by genre
  (one per artist, for variety), song search by title, track details.
- **Invoice agent** (4 tools): invoices, purchased tracks by price, support rep,
  invoice line items. The verified `customer_id` reaches the tools through graph state
  (`InjectedState`), so the model can never choose or change whose data is read.
- **Model-call tracker.** Every model call, handoff and database query is recorded
  (agent, tokens, estimated cost, latency) and shown live in a browser viewer.
  Message text is never logged.

## Safety by design

| Risk | How it's handled |
|---|---|
| Hallucinated albums, prices, names | Agents answer only from tool results; "no results" is explicit (`count: 0`) |
| SQL injection | Every query uses `sqlalchemy.text()` with bound parameters; tested with injection strings |
| Seeing another customer's data | `customer_id` comes only from verification and is injected into tools, never an LLM argument; line items check invoice ownership |
| Leaking identity details | Verification input never enters the conversation; the tracker never logs message text |
| Unverified access | Nothing reaches the model before verification; invoice tools refuse without it |

## Setup

Requires **Python 3.12** (3.13 breaks Gradio).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env   # then add your OpenAI key to .env
```

The Chinook database downloads automatically on first run and is cached in `data/`.

## Run

```bash
python cli.py chat                    # the full app: verify, then ask anything
python cli.py catalog                 # catalog agent on its own
python cli.py invoice --customer 1    # invoice agent on its own, verification skipped
```

Try verifying with `1`, `luisg@embraer.com.br` or `+55 (12) 3923-5555` (customer Luís Gonçalves).

**Live model-call viewer** (optional, second terminal):

```bash
python -m http.server 8765 --bind 127.0.0.1 -d trace_viewer
```

Then open http://127.0.0.1:8765 and chat in the first terminal.

## Testing and quality

```bash
pytest -q                           # 56 tests, no API key needed
python scripts/routing_check.py     # 16 real-model routing checks, writes docs/routing-check.md
```

- **Unit and wiring tests** use the real Chinook data and a scripted stand-in for the model,
  so they run free and give the same result every time. They cover every tool, SQL-injection
  attempts, verification, routing through the supervisor, and the tracker.
- **Routing check** sends 16 questions through the real supervisor and scores the route.
  It has caught two real problems so far:
  1. "What's the most expensive track **I've bought**?" was routed to the catalog agent.
     Fixed with a rule that the customer's own purchases always go to the invoice agent.
  2. A rule added for "no data" questions made the supervisor refuse normal catalog
     questions (3 failures). Fixed by narrowing the rule and adding "if unsure, send it to
     the catalog agent"; question 16 now guards against this.
- **Smoke test** of each agent with the real model: see `docs/smoke-test.md`.

## Project layout

```
music_support/
  config.py              settings from .env, get_llm()
  db.py                  Chinook loader (in-memory SQLite), run_query()
  state.py               shared graph state
  verification.py        find_customer() + the verify node (interrupt)
  graph.py               the full graph: verify -> supervisor
  tracing.py             model-call tracker (callback handler)
  tools/catalog.py       5 catalog tools
  tools/invoice.py       4 invoice tools
  agents/prompts.py      shared grounding rules
  agents/catalog_agent.py, agents/invoice_agent.py, agents/supervisor.py
cli.py                   command-line chat
scripts/                 explore_schema.py, routing_check.py
trace_viewer/            live model-call viewer
tests/                   pytest suite
docs/                    architecture, schema, smoke test, routing check
```

## Documentation

- [Architecture and design decisions](docs/architecture.md)
- [Database schema](docs/schema.md)
- [Agent smoke test](docs/smoke-test.md)
- [Supervisor routing check](docs/routing-check.md)
- [Model-call viewer](trace_viewer/README.md)

## Still to come

- Preference memory per customer (set-union merge, never overwritten)
- Gradio chat UI with per-session threads and the tracker panel
- Demo video
