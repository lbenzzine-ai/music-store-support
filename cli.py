"""Command-line chat.

Usage:
    python cli.py chat --customer 1     the full system: supervisor + both agents
    python cli.py catalog               the catalog agent on its own
    python cli.py invoice --customer 1  the invoice agent on its own

--customer stands in for identity verification, which arrives later in week 2.
After each answer the CLI prints which agents and tools were used and a
model-call summary. Every call is also written to trace_viewer/trace.jsonl for
the live viewer (see trace_viewer/README.md).
"""

import argparse

from langchain_core.messages import AIMessage, HumanMessage

from music_support.config import require_api_key
from music_support.tracing import CallTracker

SPECIALISTS = {"catalog_agent", "invoice_agent"}


def tools_called(messages) -> list[str]:
    calls = []
    for m in messages:
        if isinstance(m, AIMessage):
            calls += [f"{c['name']}({c['args']})" for c in m.tool_calls if not c["name"].startswith("transfer_")]
    return calls


def agents_used(messages) -> list[str]:
    seen = []
    for m in messages:
        if isinstance(m, AIMessage) and m.name in SPECIALISTS and m.name not in seen:
            seen.append(m.name)
    return seen


def chat(graph, extra_state: dict, tracker: CallTracker, show_agents: bool) -> None:
    history = []
    while True:
        text = input("\nyou> ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        history.append(HumanMessage(text))
        before = len(history)
        tracker.new_turn()
        result = graph.invoke({"messages": history, **extra_state}, config={"callbacks": [tracker]})
        history = result["messages"]
        new_messages = history[before:]
        print(f"bot> {history[-1].content}")
        if show_agents:
            print(f"     agents: {', '.join(agents_used(new_messages)) or 'none (supervisor answered)'}")
        print(f"     tools: {', '.join(tools_called(new_messages)) or 'none'}")
        print(f"     {tracker.turn_summary()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the music store assistant.")
    parser.add_argument("mode", choices=["chat", "catalog", "invoice"])
    parser.add_argument("--customer", type=int, help="customer ID to treat as verified")
    args = parser.parse_args()
    require_api_key()

    extra_state = {"customer_id": args.customer, "is_verified": args.customer is not None}
    if args.mode == "chat":
        from music_support.agents.supervisor import build_supervisor

        graph, default_agent = build_supervisor(), "supervisor"
    elif args.mode == "catalog":
        from music_support.agents.catalog_agent import build_catalog_agent

        graph, default_agent, extra_state = build_catalog_agent(), "catalog_agent", {}
    else:
        from music_support.agents.invoice_agent import build_invoice_agent

        graph, default_agent = build_invoice_agent(), "invoice_agent"

    tracker = CallTracker(default_agent=default_agent)
    who = "the music store assistant" if args.mode == "chat" else f"the {args.mode} agent"
    print(f"Chatting with {who}. Type 'quit' to exit.")
    try:
        chat(graph, extra_state, tracker, show_agents=args.mode == "chat")
    except (KeyboardInterrupt, EOFError):
        print()
    s = tracker.session
    print(f"Session: {s['calls']} model calls · {s['tokens_in'] + s['tokens_out']:,} tokens · ~${s['cost']:.4f}")


if __name__ == "__main__":
    main()
