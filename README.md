# Music Store Support: Multi-Agent Customer Support

Capstone Project 4: a supervisor-based multi-agent assistant for a digital music store,
built with LangGraph over the Chinook sample database.

> Status: weeks 1–2 complete, plus the best-selling albums extra. Verification, routing,
> both specialist agents and preference memory work end to end (14/14 real-model check).
> Next: a RAG music-knowledge agent, then the Gradio UI.

## What it does

- **Identity verification first.** Before answering, the graph pauses (LangGraph interrupt)
  and asks for a customer ID, email or phone number. Phone numbers match in any format;
  emails ignore case. What the customer types to verify is never sent to the model. Once
  verified, the reply opens with "Thanks <name>, you're verified." and answers the question
  they asked before verifying.
- **Supervisor routing.** A supervisor LLM hands each question to the right specialist:
  music questions → catalog agent, account questions → invoice agent, mixed questions →
  both in turn. Before replying it checks every part of the question was answered.
  Off-topic questions, and music questions the store has no data for (reviews, lyrics,
  concerts), are answered honestly without inventing anything.
- **Music Catalog agent** (6 tools): albums by artist, tracks by artist, songs by genre
  (one per artist, for variety), song search by title, track details, and
  **best-selling albums** (see extras below).
- **Invoice agent** (4 tools): invoices, purchased tracks by price, support rep,
  invoice line items. The verified `customer_id` reaches the tools through graph state
  (`InjectedState`), so the model can never choose or change whose data is read.
  Invoice answers always include the invoice number, date and total.
- **Preference memory.** "I love jazz" is remembered per customer; "Do you have jazz?" is
  not. A Pydantic-structured model call decides, new preferences are merged (never
  overwritten) into a small SQLite file, and they survive new chats and restarts. The
  catalog agent receives them in its system prompt and uses them for "recommend something".
- **Model-call tracker.** Every model call, handoff and database query is recorded
  (agent, tokens, estimated cost, latency) and shown live in a browser viewer.
  Message text is never logged.

## How a message flows

```
START → verify → load_preferences → supervisor ⇄ catalog / invoice agents → save_preferences → greet → END
```

## Safety by design

| Risk | How it's handled |
|---|---|
| Hallucinated albums, prices, names | Agents answer only from tool results; "no results" is explicit (`count: 0`); the supervisor must relay answers in full, never summarize them away |
| Invented customer preferences | Preferences go into the catalog agent's system prompt; with none saved, it is told so and must not claim any |
| SQL injection | Every query uses bound parameters; tested with injection strings |
| Seeing another customer's data | `customer_id` comes only from verification and is injected into tools, never an LLM argument; line items check invoice ownership; preferences are stored per customer |
| Leaking identity details | Verification input never enters the conversation; the tracker never logs message text; `data/` (incl. `preferences.db`) is git-ignored |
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

Try verifying with `1`, `luisg@embraer.com.br` or `+55 (12) 3923-5555` (customer Luís
Gonçalves), or `3` / `+1 (514) 721-4711` (François Tremblay).

**Live model-call viewer** (optional, second terminal):

```bash
python -m http.server 8765 --bind 127.0.0.1 -d trace_viewer
```

Then open http://127.0.0.1:8765 and chat in the first terminal.

## Testing and quality

```bash
pytest -q                           # 74 tests, no API key needed
python scripts/routing_check.py     # 18 routing questions, real model -> docs/routing-check.md
python scripts/memory_check.py      # 10 preference sentences, real model -> docs/memory-check.md
python scripts/end_to_end.py        # 3 customer journeys, 14 steps, real model -> docs/end-to-end.md
```

- **Unit and wiring tests** use the real Chinook data and a scripted stand-in for the model,
  so they run free and give the same result every time. They cover every tool, SQL-injection
  attempts, verification, routing through the supervisor, preference memory and the tracker.
- **Real-model checks** score the parts unit tests can't: routing decisions, preference
  extraction and whole conversations, including a restart and a second customer.

### Bugs the checks caught

Each one was found by a check, fixed, and is now guarded by a test or a check question.

| Found by | Problem | Fix |
|---|---|---|
| Routing check | "Most expensive track **I've bought**?" went to the catalog agent | Rule: the customer's own purchases always go to the invoice agent |
| Routing check | A new "no data" rule made the supervisor refuse normal catalog questions (3 failures) | Narrowed the rule; "if unsure, send it to the catalog agent" |
| Manual chat | "Recommend something" replied "I have great recommendations!" with no songs | Supervisor must relay specialist answers in full |
| Manual chat | The bot claimed Luís liked "Rock and Pop"; he had said jazz and Miles Davis | Preferences moved into the catalog agent's system prompt; without any, it is told not to claim them; tests check both cases |
| End-to-end check | A mixed question late in a conversation dropped its invoice part | Supervisor re-checks every part of the latest message before replying |
| End-to-end check | Asked for the most listened-to album, the catalog agent said there was no listening data and only *offered* best-sellers | Rule: call `get_best_selling_albums` straight away, never just offer it |
| End-to-end check (**bug in the check itself**) | The privacy step failed because François's reply contained "$8.91", but that was his own invoice #165, which has the same total as Luís's #382. No data leaked. | The check now looks for Luís's invoice **numbers** (unique), not amounts (shared) |

## Extras beyond the spec, and why

While testing, a customer asked **"What is the most listened to album?"** Chinook has no
listening data, so no tool could answer it and the bot must not invent one. That question
exposed two gaps, and each extra closes one with a different technique.

### 1. Best-selling albums tool (structured data, SQL) — built

**Why:** "most listened to" can't be answered, but the closest *real* question can: which
albums sell the most. Chinook records every purchase in `InvoiceLine`, so a parameterized
SQL tool counts tracks sold per album, optionally within one genre.

**What it shows:** telling apart what the data *can* and *can't* answer. Asked for the most
listened-to album, the bot says there is no listening data, then answers with best-sellers
**by purchases**, clearly labelled as such, instead of refusing or guessing.

**The real answers are a strong hallucination test** because no model would guess them:

| Question | Answer from the store's own data |
|---|---|
| Best-selling album overall | *Minha Historia*, Chico Buarque (27 tracks sold) |
| Best-selling jazz album | *Up An' Atom*, Gene Krupa (17 tracks sold) |

### 2. RAG music-knowledge agent over Wikipedia artist pages (unstructured data) — next

**Why:** the database is structured: it knows *which* albums exist and who bought them, but
nothing *about* the music. Questions like "Tell me about Miles Davis", "Where are Iron Maiden
from?" or "What is Queen known for?" need text, not tables. That's what Retrieval-Augmented
Generation (RAG) is for.

**How:** a script fetches the Wikipedia pages of the ~50 artists the store stocks most. The
text is split into chunks, embedded (OpenAI `text-embedding-3-small`) and searched by cosine
similarity. A third specialist, the music-knowledge agent, answers only from the retrieved
chunks.

**What it will show:**

- The full RAG pipeline: chunking, embeddings, similarity search, grounded generation.
- **Confidence handling:** if no chunk is similar enough, the agent says it doesn't know
  instead of guessing, which carries the anti-hallucination design over to RAG.
- **Citations:** every answer links to its Wikipedia source. Wikipedia text is CC BY-SA,
  so attribution is required anyway.
- **Keeping sources apart:** Wikipedia calls *Paranoid* a Black Sabbath song, but this store's
  catalog lists it under Ozzy Osbourne. The bot must say which source says what, never blend them.

**Why Wikipedia and not other sources:** we also considered the Bitext customer-support dataset
(it's intent-training data with placeholder answers and physical-shipping topics, a poor fit for a
download store) and writing our own store policies (fine, but synthetic). Wikipedia is real,
openly licensed, and about the same artists already in the database.

### Structured vs unstructured: when to use which

| Question | Technique | Why |
|---|---|---|
| "What AC/DC albums do you have?" | SQL tool | Exact facts that live in tables |
| "What sells best?" / "Most popular?" | SQL tool | A count over purchase records |
| "Tell me about Miles Davis" | RAG | Free text that no table holds |
| "What's the most listened to album?" | Say there's no listening data, then offer best-sellers | Honest about what the data can answer |
| "Any reviews of this album?" | Neither: say so | The data doesn't exist |

## Project layout

```
music_support/
  config.py              settings from .env, get_llm()
  db.py                  Chinook loader (in-memory SQLite), run_query()
  state.py               shared graph state
  verification.py        find_customer(), the verify step (interrupt) and the greeting
  memory.py              preference store (SQLite), extraction, load/save steps
  graph.py               the full graph
  tracing.py             model-call tracker (callback handler)
  tools/catalog.py       6 catalog tools
  tools/invoice.py       4 invoice tools
  agents/prompts.py      shared grounding rules
  agents/catalog_agent.py, agents/invoice_agent.py, agents/supervisor.py
cli.py                   command-line chat
scripts/                 explore_schema.py, routing_check.py, memory_check.py, end_to_end.py
trace_viewer/            live model-call viewer
tests/                   pytest suite
docs/                    architecture, schema and check results
```

## Documentation

- [Architecture and design decisions](docs/architecture.md)
- [Database schema](docs/schema.md)
- [Agent smoke test](docs/smoke-test.md)
- [Supervisor routing check](docs/routing-check.md)
- [Preference memory check](docs/memory-check.md)
- [End-to-end check](docs/end-to-end.md)
- [Model-call viewer](trace_viewer/README.md)

## Still to come

- RAG music-knowledge agent (above)
- Gradio chat UI with per-session threads and the tracker panel
- Demo video
