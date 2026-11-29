"""Agent wiring tests that run without an API key.

A scripted fake model plays the LLM: first it asks for a tool, then it answers.
That proves the agents call the real tools against the real database, and that
the verified customer ID reaches the invoice tools through state.
"""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from music_support.agents.catalog_agent import build_catalog_agent
from music_support.agents.invoice_agent import build_invoice_agent


class ScriptedModel(FakeMessagesListChatModel):
    """Fake chat model that replies from a fixed list and accepts bind_tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}])


def tool_output(result: dict) -> str:
    return next(m for m in result["messages"] if isinstance(m, ToolMessage)).content


def test_catalog_agent_runs_real_tool():
    llm = ScriptedModel(
        responses=[
            tool_call("get_albums_by_artist", {"artist": "AC/DC"}),
            AIMessage(content="We have 2 AC/DC albums."),
        ]
    )
    result = build_catalog_agent(llm).invoke({"messages": [HumanMessage("AC/DC albums?")]})
    assert "Let There Be Rock" in tool_output(result)
    assert result["messages"][-1].content == "We have 2 AC/DC albums."


def test_invoice_agent_gets_customer_id_from_state():
    llm = ScriptedModel(
        responses=[tool_call("get_invoices", {}), AIMessage(content="Your latest invoice is $8.91.")]
    )
    result = build_invoice_agent(llm).invoke(
        {"messages": [HumanMessage("My last invoice?")], "customer_id": 1, "is_verified": True}
    )
    assert "382" in tool_output(result)
    assert "8.91" in tool_output(result)


def test_invoice_agent_refuses_when_not_verified():
    llm = ScriptedModel(
        responses=[tool_call("get_invoices", {}), AIMessage(content="Please verify first.")]
    )
    result = build_invoice_agent(llm).invoke(
        {"messages": [HumanMessage("My last invoice?")], "customer_id": None, "is_verified": False}
    )
    assert "not_verified" in tool_output(result)
