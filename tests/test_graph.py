"""End-to-end graph tests: verification interrupt -> supervisor -> agents.

Scripted models stand in for the LLM, so these run without an API key.
"""

import json
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Command

from music_support.graph import build_graph
from music_support.memory import PreferenceStore
from music_support.tracing import CallTracker
from music_support.verification import ASK_FOR_IDENTITY, TRY_AGAIN
from tests.test_agents import ScriptedModel, tool_call


def invoice_graph():
    """A graph whose supervisor sends one invoice question to the invoice agent per turn."""
    return build_graph(
        llm=ScriptedModel(
            responses=[
                tool_call("transfer_to_invoice_agent", {}),
                AIMessage(content="Your last invoice was #382 for $8.91."),
                tool_call("transfer_to_invoice_agent", {}),
                AIMessage(content="Your rep is Jane Peacock."),
            ]
        ),
        invoice_llm=ScriptedModel(
            responses=[
                tool_call("get_invoices", {}),
                AIMessage(content="#382, $8.91"),
                tool_call("get_support_rep", {}),
                AIMessage(content="Jane Peacock"),
            ]
        ),
        catalog_llm=ScriptedModel(responses=[AIMessage(content="unused")]),
        preference_store=PreferenceStore(Path(tempfile.mkdtemp()) / "prefs.db"),
        extract_preferences=lambda text: [],
    )


def config(thread: str, tracker=None) -> dict:
    cfg = {"configurable": {"thread_id": thread}}
    if tracker:
        cfg["callbacks"] = [tracker]
    return cfg


def question_asked(result) -> str | None:
    interrupts = result.get("__interrupt__")
    return interrupts[0].value["message"] if interrupts else None


def test_first_message_pauses_to_ask_for_identity(tmp_path):
    tracker = CallTracker(path=tmp_path / "t.jsonl")
    result = invoice_graph().invoke({"messages": [HumanMessage("My last invoice?")]}, config("a", tracker))
    assert question_asked(result) == ASK_FOR_IDENTITY
    assert tracker.session["calls"] == 0  # nothing reaches the model before verification


def test_wrong_details_ask_again():
    graph, cfg = invoice_graph(), config("b")
    graph.invoke({"messages": [HumanMessage("My last invoice?")]}, cfg)
    result = graph.invoke(Command(resume="nobody@example.com"), cfg)
    assert question_asked(result) == TRY_AGAIN
    assert not result.get("is_verified")


def test_verified_by_email_then_original_question_answered(tmp_path):
    tracker = CallTracker(path=tmp_path / "t.jsonl")
    graph, cfg = invoice_graph(), config("c", tracker)
    graph.invoke({"messages": [HumanMessage("My last invoice?")]}, cfg)
    result = graph.invoke(Command(resume="LuisG@Embraer.com.br"), cfg)

    assert question_asked(result) is None
    assert result["is_verified"] is True
    assert result["customer_id"] == 1
    assert result["customer_name"] == "Luís Gonçalves"
    assert any(isinstance(m, SystemMessage) and "Verified customer" in m.content for m in result["messages"])
    assert result["messages"][-1].content == "Thanks Luís, you're verified. Your last invoice was #382 for $8.91."

    events = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert {"event": "tool_end", "tool": "get_invoices", "rows": 7}.items() <= next(
        e for e in events if e["event"] == "tool_end"
    ).items()


def test_identity_details_never_enter_the_conversation():
    graph, cfg = invoice_graph(), config("d")
    graph.invoke({"messages": [HumanMessage("My last invoice?")]}, cfg)
    result = graph.invoke(Command(resume="+55 (12) 3923-5555"), cfg)
    all_text = " ".join(str(m.content) for m in result["messages"])
    assert result["is_verified"] is True
    assert "3923-5555" not in all_text


def test_second_question_skips_verification():
    graph, cfg = invoice_graph(), config("e")
    graph.invoke({"messages": [HumanMessage("My last invoice?")]}, cfg)
    graph.invoke(Command(resume="1"), cfg)
    result = graph.invoke({"messages": [HumanMessage("Who is my support rep?")]}, cfg)
    assert question_asked(result) is None
    assert result["messages"][-1].content == "Your rep is Jane Peacock."  # no greeting on later turns


def test_each_thread_verifies_separately():
    graph = invoice_graph()
    graph.invoke({"messages": [HumanMessage("My last invoice?")]}, config("f1"))
    graph.invoke(Command(resume="1"), config("f1"))
    other = graph.invoke({"messages": [HumanMessage("My last invoice?")]}, config("f2"))
    assert question_asked(other) == ASK_FOR_IDENTITY


def test_greeting_appears_once_and_replaces_the_reply():
    graph, cfg = invoice_graph(), config("g")
    graph.invoke({"messages": [HumanMessage("My last invoice?")]}, cfg)
    result = graph.invoke(Command(resume="1"), cfg)
    replies = [m for m in result["messages"] if isinstance(m, AIMessage) and "#382 for $8.91" in str(m.content)]
    assert len(replies) == 1
    assert replies[0].content.startswith("Thanks Luís, you're verified.")
    assert result["just_verified"] is False
