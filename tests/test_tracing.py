"""Tests for the model-call tracker, using the scripted fake model (no API key)."""

import json

from langchain_core.messages import AIMessage, HumanMessage

from music_support.agents.invoice_agent import build_invoice_agent
from music_support.tracing import CallTracker, estimate_cost
from tests.test_agents import ScriptedModel


def usage(tokens_in: int, tokens_out: int) -> dict:
    return {"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out}


def run_traced(tmp_path):
    llm = ScriptedModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "get_invoices", "args": {}, "id": "c1"}], usage_metadata=usage(100, 10)
            ),
            AIMessage(content="Your latest invoice is #382, $8.91.", usage_metadata=usage(300, 20)),
        ]
    )
    tracker = CallTracker(default_agent="invoice_agent", path=tmp_path / "trace.jsonl")
    tracker.new_turn()
    build_invoice_agent(llm).invoke(
        {
            "messages": [HumanMessage("My last invoice? My email is luisg@embraer.com.br")],
            "customer_id": 1,
            "is_verified": True,
        },
        config={"callbacks": [tracker]},
    )
    events = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    return tracker, events


def test_counts_calls_and_tokens(tmp_path):
    tracker, _ = run_traced(tmp_path)
    assert tracker.session["calls"] == 2
    assert tracker.session["tokens_in"] == 400
    assert tracker.session["tokens_out"] == 30
    assert "model calls: 2" in tracker.turn_summary()


def test_writes_request_response_and_tool_events(tmp_path):
    _, events = run_traced(tmp_path)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start"
    assert kinds.count("request") == 2
    assert kinds.count("response") == 2
    assert "tool_start" in kinds and "tool_end" in kinds
    first_response = next(e for e in events if e["event"] == "response")
    assert first_response["decision"] == "tool"
    assert first_response["tool_calls"] == ["get_invoices"]
    tool_end = next(e for e in events if e["event"] == "tool_end")
    assert tool_end["rows"] == 7


def test_message_text_and_state_are_never_logged(tmp_path):
    _, events = run_traced(tmp_path)
    raw = json.dumps(events)
    assert "luisg@embraer.com.br" not in raw
    assert "8.91" not in raw
    assert "customer_id" not in raw


def test_cost_estimate():
    assert estimate_cost("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert estimate_cost("unknown-model", 1000, 1000) == 0.0
