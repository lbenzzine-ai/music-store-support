"""Command-line chat for testing each agent on its own (week 1).

Usage:
    python cli.py catalog
    python cli.py invoice --customer 1

--customer stands in for identity verification, which arrives in week 2.
After each answer the CLI prints which tools were called, so you can check the
answer against the database.
"""

import argparse

from langchain_core.messages import AIMessage, HumanMessage

from music_support.config import require_api_key


def tools_called(messages) -> list[str]:
    calls = []
    for m in messages:
        if isinstance(m, AIMessage):
            calls += [f"{c['name']}({c['args']})" for c in m.tool_calls]
    return calls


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

    print(f"Chatting with the {args.agent} agent. Type 'quit' to exit.")
    history = []
    while True:
        text = input("\nyou> ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        history.append(HumanMessage(text))
        before = len(history)
        result = agent.invoke({"messages": history, **extra_state})
        history = result["messages"]
        new_messages = history[before:]
        print(f"bot> {history[-1].content}")
        print(f"     tools: {', '.join(tools_called(new_messages)) or 'none'}")


if __name__ == "__main__":
    main()
