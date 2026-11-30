"""Supervisor routing tests with scripted models (no API key).

Each test scripts what the supervisor and the specialists "decide", then checks
that the right agents ran, the right tools hit the database, and that the
verified customer_id reached the invoice tools through the handoff.
"""

import json

from langchain_core.messages import AIMessage, HumanMessage

from music_support.agents.supervisor import build_supervisor
from music_support.tracing import CallTracker
from tests.test_agents import ScriptedModel, tool_call


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)


def run(tmp_path, question, supervisor, catalog=None, invoice=None, verified=True):
    graph = build_supervisor(
        llm=ScriptedModel(responses=supervisor),
        catalog_llm=ScriptedModel(responses=catalog or [answer("unused")]),
        invoice_llm=ScriptedModel(responses=invoice or [answer("unused")]),
    )
    tracker = CallTracker(default_agent="app", path=tmp_path / "trace.jsonl")
    result = graph.invoke(
        {"messages": [HumanMessage(question)], "customer_id": 1 if verified else None, "is_verified": verified},
        config={"callbacks": [tracker]},
    )
    events = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    agents_ran = {m.name for m in result["messages"] if isinstance(m, AIMessage) and m.name in {"catalog_agent", "invoice_agent"}}
    tool_results = {e["tool"]: e["rows"] for e in events if e["event"] == "tool_end"}
    return result, agents_ran, tool_results, events


def test_catalog_question_goes_to_catalog_agent(tmp_path):
    result, agents, tools, _ = run(
        tmp_path,
        "AC/DC albums?",
        supervisor=[tool_call("transfer_to_catalog_agent", {}), answer("We have 2 AC/DC albums.")],
        catalog=[tool_call("get_albums_by_artist", {"artist": "AC/DC"}), answer("2 albums")],
    )
    assert agents == {"catalog_agent"}
    assert tools == {"get_albums_by_artist": 2}
    assert result["messages"][-1].content == "We have 2 AC/DC albums."


def test_invoice_question_reaches_tools_with_verified_customer(tmp_path):
    _, agents, tools, _ = run(
        tmp_path,
        "My last invoice?",
        supervisor=[tool_call("transfer_to_invoice_agent", {}), answer("#382, $8.91")],
        invoice=[tool_call("get_invoices", {}), answer("#382, $8.91")],
    )
    assert agents == {"invoice_agent"}
    assert tools == {"get_invoices": 7}


def test_unverified_customer_is_refused_through_the_supervisor(tmp_path):
    _, _, tools, events = run(
        tmp_path,
        "My last invoice?",
        supervisor=[tool_call("transfer_to_invoice_agent", {}), answer("Please verify first.")],
        invoice=[tool_call("get_invoices", {}), answer("Please verify first.")],
        verified=False,
    )
    assert tools == {"get_invoices": 0}


def test_mixed_question_calls_both_agents_in_turn(tmp_path):
    _, agents, tools, _ = run(
        tmp_path,
        "Jazz recommendations and my last invoice?",
        supervisor=[
            tool_call("transfer_to_catalog_agent", {}),
            tool_call("transfer_to_invoice_agent", {}),
            answer("Here is some jazz, and your last invoice was #382."),
        ],
        catalog=[tool_call("get_songs_by_genre", {"genre": "Jazz", "limit": 3}), answer("3 jazz songs")],
        invoice=[tool_call("get_invoices", {}), answer("#382, $8.91")],
    )
    assert agents == {"catalog_agent", "invoice_agent"}
    assert tools == {"get_songs_by_genre": 3, "get_invoices": 7}


def test_off_topic_question_calls_no_agent_and_no_tool(tmp_path):
    result, agents, tools, _ = run(
        tmp_path,
        "What's the weather in Paris?",
        supervisor=[answer("Sorry, I can only help with this music store.")],
    )
    assert agents == set()
    assert tools == {}
    assert "music store" in result["messages"][-1].content


def test_tracker_names_each_agent(tmp_path):
    _, _, _, events = run(
        tmp_path,
        "My last invoice?",
        supervisor=[tool_call("transfer_to_invoice_agent", {}), answer("#382")],
        invoice=[tool_call("get_invoices", {}), answer("#382")],
    )
    agents_seen = {e["agent"] for e in events if e["event"] == "request"}
    assert agents_seen == {"supervisor", "invoice_agent"}
    handoffs = [(e["from"], e["to"]) for e in events if e["event"] == "handoff"]
    assert handoffs[0] == ("supervisor", "invoice_agent")
