"""Command-line chat for testing each agent on its own (week 1).

Usage:
    python cli.py catalog
    python cli.py invoice --customer 1

--customer stands in for identity verification, which arrives in week 2.
After each answer the CLI prints which tools were called and a model-call
summary. Every call is also written to trace_viewer/trace.jsonl for the live
viewer (see trace_viewer/README.md).
"""

import argparse

from langchain_core.messages import AIMessage, HumanMessage

from music_support.config import require_api_key
from music_support.tracing import CallTracker


def tools_called(messages) -> list[str]:
    calls = []
    for m in messages:
        if isinstance(m, AIMessage):
            calls += [f"{c['name']}({c['args']})" for c in m.tool_calls]
    return calls


def chat(agent, extra_state: dict, tracker: CallTracker) -> None:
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
        result = agent.invoke({"messages": history, **extra_state}, config={"callbacks": [tracker]})
        history = result["messages"]
        print(f"bot> {history[-1].content}")
        print(f"     tools: {', '.join(tools_called(history[before:])) or 'none'}")
        print(f"     {tracker.turn_summary()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with one agent.")
    parser.add_argument("agent", choices=["catalog", "invoice"])
    parser.add_argument("--customer", type=int, help="customer ID to treat as verified (invoice only)")
    args = parser.parse_args()
    require_api_key()

    if args.agent == "catalog":
        from music_support.agents.catalog_agent import build_catalog_agent

        agent = build_catalog_agent()
        extra_state = {}
    else:
        from music_support.agents.invoice_agent import build_invoice_agent

        agent = build_invoice_agent()
        extra_state = {"customer_id": args.customer, "is_verified": args.customer is not None}

    tracker = CallTracker(default_agent=f"{args.agent}_agent")
    print(f"Chatting with the {args.agent} agent. Type 'quit' to exit.")
    try:
        chat(agent, extra_state, tracker)
    except (KeyboardInterrupt, EOFError):
        print()
    s = tracker.session
    print(f"Session: {s['calls']} model calls · {s['tokens_in'] + s['tokens_out']:,} tokens · ~${s['cost']:.4f}")


if __name__ == "__main__":
    main()
