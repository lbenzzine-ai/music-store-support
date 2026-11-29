# Model call tracker

A live view of every model call and tool call the app makes.

`music_support/tracing.py` writes one JSON line per event to `trace_viewer/trace.jsonl`
(git-ignored). `index.html` reads that file four times a second and animates each step:
app → OpenAI → app, and app → Chinook DB → app.

## Run it

Terminal 1, start the viewer (serves only this folder, only on your own machine):

    python -m http.server 8765 --bind 127.0.0.1 -d trace_viewer

Then open http://127.0.0.1:8765 in your browser.

Terminal 2, chat as usual:

    python cli.py catalog

Each new CLI session clears the trace and the viewer resets.

## What is shown

- Totals: model calls, tokens in/out, estimated cost, average latency
- Per agent: calls, tokens, cost, average latency
- Log: each request (agent, model, message count), each response (tool chosen or
  final answer, tokens, latency, cost) and each tool call (arguments, rows returned)

## What is never logged

Message text (questions and answers) and graph state such as `customer_id`.
Conversations can contain emails and phone numbers, so they stay out of the trace.

Costs are estimates from `PRICES_PER_MILLION` in `music_support/tracing.py`.
Check OpenAI's pricing page and update the numbers if they change.
