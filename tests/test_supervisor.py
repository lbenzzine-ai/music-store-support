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
    agents_ran = {
        m.name for m in result["messages"] if isinstance(m, AIMessage) and m.name in {"catalog_agent", "invoice_agent"}
    }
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


# ---- deterministic pre-router -------------------------------------------------

from music_support.agents.supervisor import is_popularity_only, pick_route  # noqa: E402


def test_popularity_only_questions_are_detected():
    for q in [
        "What is the most listened to album?",
        "What are your best-selling jazz albums?",
        "Top 5 albums?",
        "Which albums are most popular?",
        "What's the most played song here?",
    ]:
        assert is_popularity_only(q), q


def test_mixed_or_other_questions_are_left_to_the_supervisor():
    for q in [
        "What's the most expensive track I've bought?",
        "Most popular album, and who is my rep?",
        "Tell me about the most popular band",
        "Recommend some jazz",
        "What albums do you have by Queen?",
    ]:
        assert not is_popularity_only(q), q


def test_popularity_question_skips_the_supervisor_model(tmp_path):
    # The supervisor model has no scripted replies: if it were called, the test would fail.
    _, agents, tools, events = run(
        tmp_path,
        "What is the most listened to album?",
        supervisor=[],
        catalog=[tool_call("get_best_selling_albums", {"limit": 3}), answer("Minha Historia leads by purchases.")],
    )
    assert agents == {"catalog_agent"}
    assert tools == {"get_best_selling_albums": 3}
    assert {e["agent"] for e in events if e["event"] == "request"} == {"catalog_agent"}


def test_routes_for_clear_cut_and_mixed_questions():
    cases = {
        "What is the most listened to album?": "catalog_agent",
        "Top 5 albums?": "catalog_agent",
        "Tell me about Miles Davis": "knowledge_agent",
        "Who were the members of Led Zeppelin?": "knowledge_agent",
        "Where are Iron Maiden from?": "knowledge_agent",
        "What is Queen known for?": "knowledge_agent",
        "Tell me about the band Arctic Monkeys": "knowledge_agent",
        "Who recorded the song Paranoid according to Wikipedia?": "knowledge_agent",
        # left to the LLM supervisor
        "Tell me about AC/DC, and which of their albums do you sell?": "supervisor_team",
        "What albums do you have by Miles Davis?": "supervisor_team",
        "Who sings Paranoid?": "supervisor_team",
        "Who is my support rep?": "supervisor_team",
        "Tell me about my last invoice": "supervisor_team",
        "Recommend some jazz, and who is my support rep?": "supervisor_team",
        "What's the weather in Paris?": "supervisor_team",
        "Hi! What can you do?": "supervisor_team",
    }
    for question, route in cases.items():
        assert pick_route(question) == route, question


def test_background_question_skips_the_supervisor_model(tmp_path):
    from music_support.knowledge import Chunk, KnowledgeIndex, set_index
    from tests.test_knowledge import PAGES, fake_embed  # noqa: F401  (sample pages and embedder)

    chunks = [
        Chunk(
            "Led Zeppelin",
            "Led Zeppelin",
            "https://en.wikipedia.org/wiki/Led_Zeppelin",
            "Introduction",
            "Led Zeppelin were an English rock band formed in London in 1968 by Jimmy Page, Robert Plant, "
            "John Paul Jones and John Bonham.",
        )
    ]
    set_index(KnowledgeIndex.build(chunks, fake_embed, min_score=0.0))
    try:
        graph = build_supervisor(
            llm=ScriptedModel(responses=[]),  # the supervisor must not be called
            catalog_llm=ScriptedModel(responses=[]),
            invoice_llm=ScriptedModel(responses=[]),
            knowledge_llm=ScriptedModel(
                responses=[
                    tool_call("search_music_knowledge", {"question": "Led Zeppelin members"}),
                    answer(
                        "Jimmy Page, Robert Plant, John Paul Jones and John Bonham.\nSource: Wikipedia, Led Zeppelin (https://en.wikipedia.org/wiki/Led_Zeppelin)"
                    ),
                ]
            ),
        )
        result = graph.invoke(
            {"messages": [HumanMessage("Who were the members of Led Zeppelin?")], "is_verified": True, "customer_id": 1}
        )
    finally:
        set_index(None)
    assert result["messages"][-1].content.endswith("(https://en.wikipedia.org/wiki/Led_Zeppelin)")


# ---- ambiguous "track N" ------------------------------------------------------

from music_support.agents.supervisor import ambiguous_track_question  # noqa: E402

SONG_LIST = AIMessage(
    content="Here are some songs by Ozzy Osbourne:\n1. **Paranoid** – Speak of the Devil\n"
    "2. **Crazy Train** – Tribute\n3. Mr. Crowley – Tribute"
)


def conversation(*turns):
    return {"messages": list(turns)}


def test_track_number_after_a_list_is_ambiguous():
    question = ambiguous_track_question(
        conversation(HumanMessage("Ozzy songs?"), SONG_LIST, HumanMessage("Tell me about track 1"))
    )
    assert "track ID 1" in question and "1st song" in question and "Paranoid" in question
    assert "**" not in question.split("(")[1]  # the song name is shown without markdown


def test_track_id_or_no_matching_list_item_is_not_ambiguous():
    assert (
        ambiguous_track_question(
            conversation(HumanMessage("Ozzy songs?"), SONG_LIST, HumanMessage("Tell me about track ID 1"))
        )
        is None
    )
    assert (
        ambiguous_track_question(
            conversation(HumanMessage("Ozzy songs?"), SONG_LIST, HumanMessage("Tell me about track 7"))
        )
        is None
    )
    assert ambiguous_track_question(conversation(HumanMessage("Tell me about track 1"))) is None
    no_list = AIMessage(content="Your last invoice was #382 on 2025-08-07 for $8.91.")
    assert (
        ambiguous_track_question(
            conversation(HumanMessage("Last invoice?"), no_list, HumanMessage("Tell me about track 2"))
        )
        is None
    )


def test_ambiguous_track_gets_a_question_without_any_model_call():
    # No scripted replies anywhere: any model call would fail the test.
    empty = ScriptedModel(responses=[])
    graph = build_supervisor(llm=empty, catalog_llm=empty, invoice_llm=empty, knowledge_llm=empty)
    tracker = CallTracker(default_agent="supervisor")
    state = conversation(
        HumanMessage("What songs do you have by Ozzy Osbourne?"), SONG_LIST, HumanMessage("Tell me about track 2")
    )
    result = graph.invoke(state, {"callbacks": [tracker]})
    reply = result["messages"][-1].content
    assert "track ID 2" in reply and "Crazy Train" in reply
    assert tracker.session["calls"] == 0


def test_store_items_never_take_the_background_shortcut():
    # "Tell me about track ID 1" once went to the knowledge agent, which wrote about another song.
    for question in [
        "Tell me about track ID 1",
        "Tell me about track 1",
        "Tell me about album 5",
        "Tell me about the song Paranoid",
    ]:
        assert pick_route(question) == "supervisor_team", question
    for question in ["Tell me about Miles Davis", "Who recorded the song Paranoid according to Wikipedia?"]:
        assert pick_route(question) == "knowledge_agent", question


def test_popularity_lookup_runs_even_if_the_model_would_only_offer_to_look(tmp_path):
    # The catalog model is scripted to answer without calling any tool, as it did in the
    # real routing check ("Would you like me to…?"). The lookup must still happen.
    result, _, tools, events = run(
        tmp_path,
        "What are your best-selling jazz albums?",
        supervisor=[],
        catalog=[answer("By purchases, the top jazz album is Warner 25 Anos.")],
    )
    assert "get_best_selling_albums" in tools
    lookup = next(e for e in events if e["event"] == "tool_start")
    assert lookup["agent"] == "catalog_agent"  # shown on the Catalog -> database cable
    looked_up = [m for m in result["messages"] if getattr(m, "tool_calls", None)]
    assert not looked_up  # the lookup messages are not left in the conversation
    assert result["messages"][-1].content.startswith("By purchases")
