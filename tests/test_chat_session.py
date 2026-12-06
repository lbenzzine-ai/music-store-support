"""Chat session and UI handler tests, with scripted models (no API key, no browser)."""

from app import build_ui, make_handlers, status_html, turn_html, viewer_html
from music_support.chat_session import HIDDEN_IDENTITY, ChatSession
from music_support.verification import ASK_FOR_IDENTITY
from tests.test_graph import invoice_graph


def test_session_handles_verification_then_answers():
    session = ChatSession(invoice_graph())
    first = session.send("My last invoice?")
    assert first.awaiting_verification and first.reply == ASK_FOR_IDENTITY
    second = session.send("luisg@embraer.com.br")
    assert not second.awaiting_verification
    assert second.verified_name == "Luís Gonçalves"
    assert second.reply == "Thanks Luís, you're verified. Your last invoice was #382 for $8.91."
    assert second.agents == ["invoice_agent"]
    assert any(t.startswith("get_invoices") for t in second.tools)
    assert "model calls" in second.summary


def test_two_sessions_are_independent():
    graph = invoice_graph()
    a, b = ChatSession(graph), ChatSession(graph)
    a.send("My last invoice?")
    a.send("1")
    assert a.verified_name == "Luís Gonçalves"
    assert b.send("My last invoice?").awaiting_verification  # b must verify on its own
    assert a.thread_id != b.thread_id


def test_identity_details_are_hidden_in_the_chat_history():
    _, respond, _ = make_handlers(invoice_graph())
    _, history, session, _, _, _ = respond("My last invoice?", [], None)
    _, history, session, status, turn, events = respond("+55 (12) 3923-5555", history, session)
    shown = [m["content"] for m in history if m["role"] == "user"]
    assert shown == ["My last invoice?", HIDDEN_IDENTITY]
    assert "3923" not in str(history)
    assert "Verified as Luís Gonçalves" in status
    assert "Invoice" in turn and "get_invoices" in turn
    assert any(row[1] == "Handoff" for row in events)


def test_reset_starts_a_fresh_conversation_with_its_own_console():
    _, respond, reset = make_handlers(invoice_graph())
    _, _, old, _, _, _ = respond("My last invoice?", [], None)
    chat, new, status, turn, events, viewer = reset()
    assert new.thread_id != old.thread_id
    assert chat[0]["role"] == "assistant" and events == []
    assert "Not verified yet" in status
    assert f"trace=/gradio_api/file={new.trace_path.resolve()}" in viewer


def test_errors_are_shown_with_a_next_step_instead_of_crashing():
    class Broken:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("boom")

    _, respond, _ = make_handlers(Broken())
    _, history, _, _, _, _ = respond("hello", [], None)
    assert "Send your message again" in history[-1]["content"]


def test_status_shows_waiting_state_and_nothing_sent_before_verification():
    session = ChatSession(invoice_graph())
    turn = session.send("My last invoice?")
    assert "Waiting for your customer ID" in status_html(session)
    assert "Nothing is sent to the model" in turn_html(turn)


def test_status_escapes_names():
    session = ChatSession(invoice_graph())
    session.verified_name = "<script>x</script>"
    assert "<script>" not in status_html(session)


def test_ui_builds():
    demo = build_ui(invoice_graph())
    assert demo is not None
    assert "embed=1" in viewer_html(ChatSession(invoice_graph()))


def test_console_is_told_about_the_verification_pause():
    session = ChatSession(invoice_graph())
    session.send("My last invoice?")
    steps = [e.get("status") for e in session.tracker.events if e["event"] == "verify"]
    assert steps == ["waiting"]
    session.send("nobody@example.com")  # no such customer
    session.send("luisg@embraer.com.br")
    steps = [e.get("status") for e in session.tracker.events if e["event"] == "verify"]
    assert steps == ["waiting", "checking", "retry", "checking"]


def test_identity_details_never_reach_the_trace_file():
    session = ChatSession(invoice_graph())
    session.send("My last invoice?")
    session.send("luisg@embraer.com.br")
    trace = session.trace_path.read_text(encoding="utf-8")
    assert '"event": "verify"' in trace
    assert "luisg" not in trace and "embraer" not in trace
