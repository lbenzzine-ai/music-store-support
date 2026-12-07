"""Preference memory tests: merging, storage, and the graph steps (no API key).

A fake extractor stands in for the model's preference check, using the expected
answers for some of the test sentences. scripts/memory_check.py runs all 10
sentences against the real model.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Command

from music_support.graph import build_graph
from music_support.memory import PreferenceStore, merge_preferences
from tests.test_agents import ScriptedModel, tool_call

FAKE_EXTRACTIONS = {
    "I love jazz": ["jazz"],
    "I'm really into heavy metal and classic rock": ["heavy metal", "classic rock"],
    "I LOVE JAZZ": ["Jazz"],
    "Do you have any jazz?": [],
}


def fake_extract(text: str) -> list[str]:
    return FAKE_EXTRACTIONS.get(text, [])


# ---- merging and storage ---------------------------------------------------


def test_merge_adds_and_never_removes():
    assert merge_preferences({"jazz"}, {"rock"}) == {"jazz", "rock"}
    assert merge_preferences({"jazz", "rock"}, set()) == {"jazz", "rock"}


def test_merge_is_case_insensitive_and_keeps_first_spelling():
    assert merge_preferences({"Miles Davis"}, {"miles davis", "Jazz"}) == {"Miles Davis", "Jazz"}


def test_store_survives_a_restart(tmp_path):
    PreferenceStore(tmp_path / "p.db").add(1, ["jazz"])
    assert PreferenceStore(tmp_path / "p.db").get(1) == {"jazz"}


def test_store_merges_across_calls(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    store.add(1, ["jazz"])
    assert store.add(1, ["rock", "JAZZ"]) == {"jazz", "rock"}


def test_store_keeps_customers_apart(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    store.add(1, ["jazz"])
    store.add(3, ["metal"])
    assert store.get(1) == {"jazz"}
    assert store.get(3) == {"metal"}
    assert store.get(2) == set()


def test_store_treats_injection_as_plain_text(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    store.add(1, ["jazz'); DROP TABLE preferences; --"])
    assert store.get(1) == {"jazz'); DROP TABLE preferences; --"}
    assert store.add(2, ["rock"]) == {"rock"}


# ---- graph steps -----------------------------------------------------------


def memory_graph(store: PreferenceStore, replies: int = 6):
    return build_graph(
        llm=ScriptedModel(responses=[AIMessage(content=f"reply {i}") for i in range(replies)]),
        catalog_llm=ScriptedModel(responses=[AIMessage(content="unused")]),
        invoice_llm=ScriptedModel(responses=[AIMessage(content="unused")]),
        preference_store=store,
        extract_preferences=fake_extract,
    )


def start_chat(graph, thread: str, identity: str, first_message: str):
    cfg = {"configurable": {"thread_id": thread}}
    graph.invoke({"messages": [HumanMessage(first_message)]}, cfg)
    return graph.invoke(Command(resume=identity), cfg), cfg


def test_stated_preference_is_saved(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    result, _ = start_chat(memory_graph(store), "a", "1", "I love jazz")
    assert result["new_preferences"] == ["jazz"]
    assert store.get(1) == {"jazz"}


def test_question_is_not_saved(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    result, _ = start_chat(memory_graph(store), "a", "1", "Do you have any jazz?")
    assert result["new_preferences"] == []
    assert store.get(1) == set()


def test_later_preferences_merge_in_the_same_chat(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    graph = memory_graph(store)
    _, cfg = start_chat(graph, "a", "1", "I love jazz")
    result = graph.invoke({"messages": [HumanMessage("I'm really into heavy metal and classic rock")]}, cfg)
    assert sorted(result["new_preferences"]) == ["classic rock", "heavy metal"]
    assert store.get(1) == {"jazz", "heavy metal", "classic rock"}


def test_repeating_a_preference_adds_nothing_new(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    graph = memory_graph(store)
    _, cfg = start_chat(graph, "a", "1", "I love jazz")
    result = graph.invoke({"messages": [HumanMessage("I LOVE JAZZ")]}, cfg)
    assert result["new_preferences"] == []
    assert store.get(1) == {"jazz"}


class RecordingModel(ScriptedModel):
    """Scripted model that remembers the system prompt it was given."""

    seen_system: list = []

    def _generate(self, messages, *args, **kwargs):
        self.seen_system.append(messages[0].content)
        return super()._generate(messages, *args, **kwargs)


def catalog_system_prompt(store: PreferenceStore, identity: str) -> str:
    """Run 'Recommend something' through a new chat and return the catalog agent's system prompt."""
    catalog = RecordingModel(responses=[AIMessage(content="some songs")])
    catalog.seen_system = []
    graph = build_graph(
        llm=ScriptedModel(responses=[tool_call("transfer_to_catalog_agent", {}), AIMessage(content="final")]),
        catalog_llm=catalog,
        invoice_llm=ScriptedModel(responses=[AIMessage(content="unused")]),
        preference_store=store,
        extract_preferences=lambda text: [],
    )
    start_chat(graph, identity, identity, "Recommend something")
    return catalog.seen_system[0]


def test_new_chat_puts_preferences_in_the_catalog_prompt(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    start_chat(memory_graph(store), "first-chat", "1", "I love jazz")
    prompt = catalog_system_prompt(store, "luisg@embraer.com.br")
    assert "known music preferences: jazz" in prompt


def test_customer_without_preferences_is_told_so(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    store.add(1, ["jazz"])
    prompt = catalog_system_prompt(store, "3")
    assert "told us no music preferences" in prompt
    assert "jazz" not in prompt


def test_preferences_are_loaded_every_turn_without_filling_the_conversation(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    store.add(1, ["jazz"])
    graph = memory_graph(store)
    _, cfg = start_chat(graph, "a", "1", "Hi")
    result = graph.invoke({"messages": [HumanMessage("Recommend something")]}, cfg)
    assert result["preferences"] == ["jazz"]
    assert not any(isinstance(m, SystemMessage) and "preferences" in m.content for m in result["messages"])


def test_another_customer_never_sees_these_preferences(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    start_chat(memory_graph(store), "luis", "1", "I love jazz")
    result, _ = start_chat(memory_graph(store), "francois", "3", "Recommend something")
    assert result["preferences"] == []
