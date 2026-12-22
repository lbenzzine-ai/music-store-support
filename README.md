# Music Store Support: Multi-Agent Customer Support

[![CI](https://github.com/lbenzzine-ai/music-store-support/actions/workflows/ci.yml/badge.svg)](https://github.com/lbenzzine-ai/music-store-support/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Capstone Project 4: a supervisor-based multi-agent assistant for a digital music store,
built with LangGraph over the Chinook sample database, with a Gradio web UI.

Customers verify who they are, then ask about the catalog, their purchases or the artists
themselves. Three specialist agents answer from the store's own data or from Wikipedia, and
never make anything up. A live console shows which agent, model call and lookup handled
each question.

> **Status:** complete. 120 tests pass with no API key; the real-model checks pass
> 20/20 routing, 10/10 memory, 9/9 knowledge, 10/10 grounding and 15/15 end to end.

## What it does

- **Identity verification first.** Before answering, the graph pauses (a LangGraph
  interrupt) and asks for a customer ID, email or phone number. Phone numbers match in any
  format, with or without the country code; emails ignore case. What the customer types to
  verify is **never sent to the model** and is hidden in the chat. Once verified, the reply
  opens with "Thanks <name>, you're verified." and answers the question asked before.
- **Routing, in code first, then by a supervisor.** Clear-cut questions are routed by
  rules in code (fast, free and predictable); everything else goes to a supervisor LLM,
  which hands each part of the question to the right specialist and checks every part was
  answered. Off-topic questions, and music questions the store has no data for (reviews,
  lyrics, ratings, play counts), are answered honestly without inventing anything.
- **Music Catalog agent** (6 tools): albums by artist, tracks by artist, songs by genre
  (one per artist, for variety), song search by title, track details, and
  **best-selling albums** (an extra, see below).
- **Invoice agent** (4 tools): invoices, purchased tracks by price, support rep, invoice
  line items. The verified `customer_id` reaches the tools through graph state
  (`InjectedState`), so the model can never choose or change whose data is read. Invoice
  answers always include the invoice number, date and total.
- **Music-knowledge agent** (RAG, an extra): answers questions *about* artists from 59
  Wikipedia pages, cites its source, and says "I don't know" when the pages don't cover it.
- **Preference memory.** "I love jazz" is remembered per customer; "Do you have jazz?" is
  not. A Pydantic-structured model call decides, new preferences are merged (never
  overwritten) into a small SQLite file, and they survive new chats and restarts. The
  catalog agent receives them in its system prompt and uses them for "recommend something".
- **Grounding.** Agents answer only from tool results. When a reference is ambiguous
  ("track 1" right after a list of songs) the assistant asks which one is meant; when a
  customer states a wrong number ("my last invoice was $100, right?") it gives the real one.
- **Web UI and live console.** A Gradio app with one conversation per browser tab, example
  questions, Light/Dark/System themes, and the **Signal flow** console, which animates
  every model call, handoff and lookup as it happens. Message text is never logged.

## Architecture

```mermaid
flowchart LR
    IN([Customer message]) --> V{{"verify<br/>(interrupt: ID, email or phone)"}}
    V -->|not found: ask again| V
    V --> LP[load_preferences]
    LP --> R{router}
    R -->|"'track N' after a list"| CL[clarify:<br/>ask which one]
    R -->|popularity only| POP["best-sellers lookup<br/>(in code) → Catalog agent"]
    R -->|artist background only| KA[Knowledge agent]
    R -->|everything else| SUP[Supervisor]
    SUP <--> CA[Catalog agent]
    SUP <--> IA[Invoice agent]
    SUP <--> KA2[Knowledge agent]
    CA & IA & POP -.-> DB[(Chinook SQLite)]
    KA & KA2 -.-> WK[(Wikipedia index)]
    CL & POP & KA & SUP --> SP[save_preferences] --> G[greet] --> OUT([Reply])
```

Every agent is a LangGraph ReAct agent with its own tools and prompt; the supervisor uses
`langgraph-supervisor` handoff tools. State (messages, verified customer, preferences) is
checkpointed per conversation thread, so follow-up questions keep their context.

## Design decisions

| Decision | Why |
|---|---|
| `customer_id` is read from graph state, never passed by the model | A prompt can be talked around; a tool signature can't. The model has no way to ask for another customer's invoices |
| Verification parses identity details in code | Emails and phone numbers never reach the model, the trace or the chat history |
| Rules in code before the supervisor | The supervisor LLM refused popularity and "what do I like?" questions and rewrote knowledge answers in testing. Rules handle the clear-cut cases; the LLM handles the rest. Store items ("track ID 1") never take the background shortcut |
| Some steps run in code, not in prompts | When a prompt rule was not followed reliably (offering to look up best-sellers instead of looking; reading "track 1" as an ID), the step moved into code and got a test |
| Preferences in the catalog agent's system prompt, stored in SQLite | The agent can't miss them; they survive restarts; merging ignores case and never overwrites |
| One RAG agent with a similarity threshold (0.40) | Relevant questions score 0.57–0.72, an uncovered artist 0.37, off-topic 0.13: below the threshold the agent says it doesn't know |
| Sequential handoffs, not parallel | Parallel handoffs were tried for mixed questions and ran only one agent; sequential handoffs, plus a check in code that an account question really reached the invoice agent, are reliable |
| Tracker logs metadata only | Agent, tool, tokens, cost and latency are enough to debug and demo; message text and identity details are never written |

More in [docs/architecture.md](docs/architecture.md).

## Safety by design

| Risk | How it's handled |
|---|---|
| Hallucinated albums, prices, names | Agents answer only from tool results; "no results" is explicit (`count: 0`); the supervisor relays answers in full. Red-teamed with 10 prompts: [docs/grounding-check.md](docs/grounding-check.md) |
| Guessing what the customer meant | Ambiguous "track N" gets a clarifying question; numbers the customer states are checked, not agreed with |
| Invented customer preferences | With none saved, the catalog agent is told so and must not claim any |
| SQL injection | Every query uses bound parameters; tests send injection strings, and fail if a query is rewritten to paste text into SQL |
| Seeing another customer's data | `customer_id` comes only from verification and is injected into tools; line items check invoice ownership; preferences are stored per customer |
| Leaking identity details | Verification input never enters the conversation or the trace (tested); `data/` and `.env` are git-ignored and kept out of the Docker image; CI scans the whole git history for secrets |
| Unverified access | Nothing reaches the model before verification; invoice tools refuse without it |

## Setup

Requires **Python 3.12** (3.13 removed a module Gradio needs).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env   # then add your OpenAI key to .env
```

The Chinook database downloads automatically on first run and is cached in `data/`. The
Wikipedia pages are in the repo (`knowledge/wikipedia/`); their embeddings are built once,
on the first knowledge question (a few cents), and cached.

Optional settings in `.env`: `OPENAI_MODEL` (default `gpt-4o-mini`), `OPENAI_BASE_URL` for
an OpenAI-compatible endpoint, `OPENAI_EMBED_MODEL`.

## Run

**Web UI** (recommended):

```bash
python app.py        # opens http://127.0.0.1:7860
```

What's on screen and how it behaves: [docs/ui.md](docs/ui.md).

**With Docker:**

```bash
docker compose up --build    # then open http://localhost:7860
```

The key is read from `.env` at run time and is not copied into the image; `data/` and
`knowledge/` are mounted so preferences and the embeddings index are kept.

**Command line:**

```bash
python cli.py chat                    # the full app: verify, then ask anything
python cli.py catalog                 # catalog agent on its own
python cli.py invoice --customer 1    # invoice agent on its own, verification skipped
```

**Demo customers:**

| Customer | ID | Email or phone |
|---|---|---|
| Luís Gonçalves | `1` | `luisg@embraer.com.br` or `+55 (12) 3923-5555` |
| François Tremblay | `3` | `+1 (514) 721-4711` |
| Leonie Köhler (a different support rep) | `2` | |

## Testing and quality

```bash
pytest -q                            # 120 tests, no API key needed
ruff check . && ruff format --check .

python scripts/routing_check.py      # 20 routing questions     -> docs/routing-check.md
python scripts/memory_check.py       # 10 preference sentences  -> docs/memory-check.md
python scripts/knowledge_check.py    # 9 knowledge questions    -> docs/knowledge-check.md
python scripts/grounding_check.py    # 10 red-team prompts      -> docs/grounding-check.md
python scripts/end_to_end.py         # 3 journeys, 15 steps     -> docs/end-to-end.md
python scripts/demo_check.py         # the whole demo, 3 times  -> docs/demo-check.md
python scripts/scenario_check.py     # any order, 3 customers   -> docs/scenario-check.md
```

- **Unit and wiring tests** use the real Chinook data and a scripted stand-in for the model,
  so they run free and give the same result every time. They cover every tool,
  SQL-injection attempts, verification, routing, preference memory, RAG retrieval, the
  tracker, the chat session and the app's launch settings.
- **Real-model checks** (a few cents each) score what unit tests can't: routing decisions,
  preference extraction, grounded answers and whole conversations, including a restart and
  a second customer. The demo check plays the entire demo, in order, three times, because
  the model doesn't answer identically every time and some slips only appear in sequence.
  The scenario check asks the same questions in any order (hand-picked and random, with a
  fixed seed), for three customers, with expected answers taken from the database.
- **CI** (GitHub Actions) runs ruff and pytest on every push and pull request, and scans
  the whole git history for leaked secrets with gitleaks.

### Bugs the checks caught

Each one was found by a check, fixed, and is now guarded by a test or a check question.

| Found by | Problem | Fix |
|---|---|---|
| Routing check | "Most expensive track **I've bought**?" went to the catalog agent | Rule: the customer's own purchases always go to the invoice agent |
| Routing check | A new "no data" rule made the supervisor refuse normal catalog questions | Narrowed the rule; "if unsure, send it to the catalog agent" |
| Routing check | The supervisor refused "most popular" questions three times | Popularity questions are routed in code, straight to the catalog agent |
| Routing check | Asked for the most listened-to album, the agent only *offered* to check best-sellers, even with a prompt rule against it | The best-sellers lookup now runs in code; the agent writes the answer from it |
| Manual chat | "Recommend something" replied "I have great recommendations!" with no songs | Supervisor must relay specialist answers in full |
| Manual chat | The bot claimed Luís liked "Rock and Pop"; he had said jazz and Miles Davis | Preferences moved into the catalog agent's system prompt; without any, it is told not to claim them |
| End-to-end check | A mixed question late in a conversation dropped its invoice part | Supervisor re-checks every part of the latest message before replying |
| End-to-end check (**bug in the check itself**) | François's reply contained "$8.91", flagged as Luís's data, but it was François's own invoice #165, same total as Luís's #382 | The check now looks for Luís's invoice **numbers** (unique), not amounts (shared) |
| Knowledge check | The supervisor refused "Who were the members of Led Zeppelin?" and rewrote an honest "I don't know" | Artist-background questions are routed in code to the knowledge agent |
| Knowledge check | The "me" in "tell **me** about…" was read as an account question | Account detection ignores "tell me" / "show me" |
| Knowledge check | Wikipedia source lines were dropped from answers | The tool returns ready-made source lines that must be copied exactly |
| Unit test (**bug in the test**) | A test passed by accident: folder paths were fixed when the module loaded | Paths are resolved when called; the test now really uses its temporary folder |
| Grounding check | "Tell me about track 1" after a list of songs was read as track ID 1 | The router asks "track ID 1, or the 1st song in my last answer?", with no model call |
| Grounding check | "Tell me about **track ID 1**" went to the knowledge agent, which wrote about another song | Questions about store items never take the artist-background shortcut |
| Demo check | "I love blues and Led Zeppelin" was saved, but the reply was "I can only help with…" in 2 of 3 runs; "Recommend something" didn't say it used the saved preferences | Statements of taste are routed in code to the catalog agent, which thanks the customer and suggests tracks; recommendations open by naming the preference used |
| Demo rehearsal, then scenario check | After an earlier answer, "Who is my support rep?" got "I have two answers for you", re-answering the previous question. Relabelling earlier answers and a prompt rule only made it rarer | The supervisor now sees only the latest customer message; earlier turns reach it as one background note ("already answered, for context only"), so follow-ups still work |
| Demo rehearsal | "What music do you know I like?" got "I don't have access to your preferences": the supervisor answered, but only the catalog agent is given the saved preferences | Questions about the customer's own taste are routed in code to the catalog agent, whose prompt says how to answer them |
| Demo rehearsal | "Recommend some jazz, and who is my support rep?" once answered the rep part with "I can't provide that information": the supervisor never asked the invoice agent | If a message asks about the customer's account and the invoice agent wasn't consulted, the supervisor runs once more with an explicit instruction to hand that part off |
| Scenario check | A turn crashed with `InterfaceError: bad parameter or other API misuse` when the catalog agent ran two genre lookups at once: parallel tool calls shared one SQLite connection from different threads | Every query takes a lock, so lookups wait their turn; a test runs 300 queries from 8 threads |
| Scenario check | "Recommend something" sometimes ignored the saved preferences: it went through the supervisor, and only the catalog agent is given them | Open requests for picks ("Recommend something", "What should I listen to?") are routed in code to the catalog agent |
| Scenario check (**bug in the check itself**) | Wikipedia's "Led Zeppelin… pioneers of heavy metal" was flagged as leaking another customer's taste (heavy metal) | The check flags a preference only when the reply presents it as the customer's taste ("since you like…", "your preferences…") |
| Scenario check (**bug in the check itself**) | "What did I spend last time?" was answered correctly ("You spent $0.99") but failed because the check also wanted the invoice number | For a spending question the check wants the right total; any invoice number shown must still be the customer's own |

## Extras beyond the spec, and why

While testing, a customer asked **"What is the most listened to album?"** Chinook has no
listening data, so no tool could answer it and the bot must not invent one. That question
exposed two gaps, and each extra closes one with a different technique.

### 1. Best-selling albums tool (structured data, SQL)

**Why:** "most listened to" can't be answered, but the closest *real* question can: which
albums sell the most. Chinook records every purchase in `InvoiceLine`, so a parameterized
SQL tool counts tracks sold per album, optionally within one genre or as a "top N".

**What it shows:** telling apart what the data *can* and *can't* answer. Asked for the most
listened-to album, the bot answers with best-sellers **by purchases**, clearly labelled as
such, instead of refusing or guessing.

**The real answers are a strong hallucination test** because no model would guess them:

| Question | Answer from the store's own data |
|---|---|
| Best-selling album overall | *Minha Historia*, Chico Buarque (27 tracks sold) |
| Best-selling jazz album | *Up An' Atom*, Gene Krupa (17 tracks sold) |

### 2. RAG music-knowledge agent over Wikipedia artist pages (unstructured data)

**Why:** the database is structured: it knows *which* albums exist and who bought them, but
nothing *about* the music. Questions like "Tell me about Miles Davis", "Where are Iron Maiden
from?" or "What is Queen known for?" need text, not tables. That's what Retrieval-Augmented
Generation (RAG) is for.

**How:** `scripts/fetch_knowledge.py` fetched the Wikipedia pages of 59 artists the store
stocks (rate-limited, with retries; licence details in
[knowledge/wikipedia/ATTRIBUTION.md](knowledge/wikipedia/ATTRIBUTION.md)). The text is split
into 802 overlapping chunks of about 900 characters, embedded with OpenAI
`text-embedding-3-small`, and searched by cosine similarity (plain NumPy). The
music-knowledge agent answers only from the retrieved chunks.

**What it shows:**

- The full RAG pipeline: chunking, embeddings, similarity search, grounded generation.
- **Confidence handling:** below a similarity of 0.40 the agent says it doesn't know
  instead of guessing (relevant questions score 0.57–0.72; an artist not covered, 0.37).
- **Citations:** every answer ends with its Wikipedia source. Wikipedia text is CC BY-SA,
  so attribution is required anyway.
- **Keeping sources apart:** Wikipedia calls *Paranoid* a Black Sabbath song, but this
  store's catalog lists it under Ozzy Osbourne. The bot says which source says what, and
  never blends them.

**Why Wikipedia and not other sources:** we also considered the Bitext customer-support
dataset (intent-training data with placeholder answers and physical-shipping topics, a poor
fit for a download store) and writing our own store policies (fine, but synthetic).
Wikipedia is real, openly licensed, and about the same artists already in the database.

### Structured vs unstructured: when to use which

| Question | Technique | Why |
|---|---|---|
| "What AC/DC albums do you have?" | SQL tool | Exact facts that live in tables |
| "What sells best?" / "Most popular?" | SQL tool | A count over purchase records |
| "Tell me about Miles Davis" | RAG | Free text that no table holds |
| "Tell me about AC/DC, and which of their albums do you sell?" | Both, in turn | The supervisor sends each part to its agent |
| "What's the most listened to album?" | Say there's no listening data, then show best-sellers | Honest about what the data can answer |
| "Any reviews of this album?" | Neither: say so | The data doesn't exist |

### 3. Signal flow console

**Why:** a multi-agent system is hard to explain from its replies alone. The console makes
the routing visible: which agent took the question, every model call (tokens, cost,
latency), every database or Wikipedia lookup, and the pause for verification.

**How:** a LangChain callback handler records events (never message text) to a JSON-lines
file per conversation; the console in the UI replays them as animated signals between the
OpenAI API, the supervisor, the three agents, the database and the Wikipedia index.

## Project layout

```
app.py                   Gradio web UI (+ the Signal flow console beside the chat)
cli.py                   command-line chat
music_support/
  config.py              settings from .env, get_llm()
  db.py                  Chinook loader (in-memory SQLite), run_query()
  state.py               shared graph state
  verification.py        find_customer(), the verify step (interrupt) and the greeting
  memory.py              preference store (SQLite), extraction, load/save steps
  knowledge.py           chunking, embeddings and the similarity index (RAG)
  graph.py               the full graph
  chat_session.py        one UI conversation: thread, verification, trace file
  tracing.py             model-call tracker (callback handler)
  tools/catalog.py       6 catalog tools
  tools/invoice.py       4 invoice tools
  tools/knowledge.py     Wikipedia search tool
  agents/prompts.py      shared grounding rules
  agents/supervisor.py   router (rules in code) + supervisor
  agents/catalog_agent.py, agents/invoice_agent.py, agents/knowledge_agent.py
knowledge/wikipedia/     59 artist pages + ATTRIBUTION.md
scripts/                 schema explorer, knowledge fetcher, and the five real-model checks
trace_viewer/            the Signal flow console
tests/                   pytest suite (120 tests)
docs/                    architecture, schema, UI and check results
assets/logo.svg          logo and browser-tab icon
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Documentation

- [Architecture and design decisions](docs/architecture.md)
- [Database schema](docs/schema.md)
- [Web UI](docs/ui.md)
- [Agent smoke test](docs/smoke-test.md)
- [Routing check](docs/routing-check.md)
- [Preference memory check](docs/memory-check.md)
- [Knowledge check](docs/knowledge-check.md)
- [Grounding check](docs/grounding-check.md)
- [End-to-end check](docs/end-to-end.md)
- [Model-call viewer](trace_viewer/README.md)

## Licence and data

Code: MIT ([LICENSE](LICENSE)). Chinook sample database: by Luis Rocha
([lerocha/chinook-database](https://github.com/lerocha/chinook-database)), downloaded at run time. Wikipedia
text: CC BY-SA 4.0, attributed in [knowledge/wikipedia/ATTRIBUTION.md](knowledge/wikipedia/ATTRIBUTION.md).
