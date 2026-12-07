"""Command-line chat.

Usage:
    python cli.py chat                  the full app: verification, supervisor, both agents
    python cli.py catalog               the catalog agent on its own
    python cli.py invoice --customer 1  the invoice agent on its own (verification skipped)

In chat mode the app asks you to verify (customer ID, email or phone) before it
answers, and remembers music preferences you state ("I love jazz") in
data/preferences.db, so a new chat still knows them. After each answer the CLI prints which agents and
tools were used and a
model-call summary. Every call is also written to trace_viewer/trace.jsonl for
the live viewer (see trace_viewer/README.md).
"""

import argparse
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from music_support.config import require_api_key
from music_support.tracing import CallTracker


def ask(prompt: str = "\nyou> ") -> str | None:
    text = input(prompt).strip()
    return None if text.lower() in {"quit", "exit"} else text


def report(reply: str, tracker: CallTracker, show_agents: bool) -> None:
    """Print the reply, then what happened this turn, as recorded by the tracker."""
    print(f"bot> {reply}")
    if show_agents:
        print(f"     agents: {', '.join(tracker.turn_agents) or 'none (supervisor answered)'}")
    print(f"     tools: {', '.join(tracker.turn_tools) or 'none'}")
    print(f"     {tracker.turn_summary()}")


def chat_full_app(graph, tracker: CallTracker) -> None:
    """The full app. State lives in the checkpointer under one thread ID, so each
    turn sends only the new message; verification pauses the graph until it passes."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [tracker]}
    while (text := ask()) is not None:
        if not text:
            continue
        tracker.new_turn()
        result = graph.invoke({"messages": [HumanMessage(text)]}, config)
        while result.get("__interrupt__"):
            print(f"bot> {result['__interrupt__'][0].value['message']}")
            reply = ask("\nyou> ")
            if reply is None:
                return
            result = graph.invoke(Command(resume=reply), config)
            if result.get("is_verified") and not result.get("__interrupt__"):
                print(f"     ✓ verified as {result['customer_name']}")
                if result.get("preferences"):
                    print(f"     🧠 known preferences: {', '.join(result['preferences'])}")
        report(result["messages"][-1].content, tracker, show_agents=True)
        if result.get("new_preferences"):
            print(f"     🧠 remembered: {', '.join(result['new_preferences'])}")


def chat_single_agent(agent, extra_state: dict, tracker: CallTracker) -> None:
    """One agent on its own, with no checkpointer: we keep the history ourselves."""
    history = []
    while (text := ask()) is not None:
        if not text:
            continue
        history.append(HumanMessage(text))
        tracker.new_turn()
        result = agent.invoke({"messages": history, **extra_state}, config={"callbacks": [tracker]})
        history = result["messages"]
        report(history[-1].content, tracker, show_agents=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the music store assistant.")
    parser.add_argument("mode", choices=["chat", "catalog", "invoice"])
    parser.add_argument("--customer", type=int, help="invoice mode only: customer ID to treat as verified")
    args = parser.parse_args()
    require_api_key()

    if args.mode == "chat":
        from music_support.graph import build_graph

        tracker = CallTracker(default_agent="supervisor")
        run = lambda: chat_full_app(build_graph(), tracker)  # noqa: E731
        who = "the music store assistant"
    elif args.mode == "catalog":
        from music_support.agents.catalog_agent import build_catalog_agent

        tracker = CallTracker(default_agent="catalog_agent")
        run = lambda: chat_single_agent(build_catalog_agent(), {}, tracker)  # noqa: E731
        who = "the catalog agent"
    else:
        from music_support.agents.invoice_agent import build_invoice_agent

        tracker = CallTracker(default_agent="invoice_agent")
        state = {"customer_id": args.customer, "is_verified": args.customer is not None}
        run = lambda: chat_single_agent(build_invoice_agent(), state, tracker)  # noqa: E731
        who = "the invoice agent"

    print(f"Chatting with {who}. Type 'quit' to exit.")
    try:
        run()
    except (KeyboardInterrupt, EOFError):
        print()
    s = tracker.session
    print(f"Session: {s['calls']} model calls · {s['tokens_in'] + s['tokens_out']:,} tokens · ~${s['cost']:.4f}")


if __name__ == "__main__":
    main()
