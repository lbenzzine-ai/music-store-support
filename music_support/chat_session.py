"""One customer conversation, independent of any UI.

ChatSession wraps the graph for a single chat: it owns the thread ID (so each
browser tab or CLI session has its own history and verification), sends each
message, handles the verification pause/resume, and reports what happened in
the turn. The Gradio app (app.py) is a thin layer on top of this, which keeps
the conversation logic testable without a browser.
"""

import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from music_support.tracing import CallTracker

HIDDEN_IDENTITY = "🔒 identity details hidden"
TRACE_VIEWER_DIR = Path(__file__).resolve().parent.parent / "trace_viewer"
SESSION_TRACES = TRACE_VIEWER_DIR / "sessions"  # one trace file per conversation (git-ignored)


@dataclass
class Turn:
    """Everything the UI needs to show after one customer message."""

    reply: str
    awaiting_verification: bool
    verified_name: str | None
    preferences: list[str]
    new_preferences: list[str]
    agents: list[str]
    tools: list[str]
    summary: str
    events: list[dict] = field(default_factory=list)


class ChatSession:
    def __init__(self, graph, trace_path: Path | None = None):
        self.graph = graph
        self.thread_id = str(uuid.uuid4())
        self.trace_path = trace_path or SESSION_TRACES / f"{self.thread_id}.jsonl"
        self.tracker = CallTracker(default_agent="supervisor", path=self.trace_path)
        self.awaiting_verification = False
        self.verified_name: str | None = None
        self.preferences: list[str] = []

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}, "callbacks": [self.tracker]}

    def send(self, text: str) -> Turn:
        """Send one customer message. If the app is waiting for identity details,
        the message is used to resume verification instead."""
        self.tracker.new_turn()
        resuming = self.awaiting_verification
        if resuming:
            self.tracker.verification("checking")
            result = self.graph.invoke(Command(resume=text), self.config)
        else:
            result = self.graph.invoke({"messages": [HumanMessage(text)]}, self.config)

        interrupts = result.get("__interrupt__")
        self.awaiting_verification = bool(interrupts)
        if interrupts:
            self.tracker.verification("retry" if resuming else "waiting")
        if interrupts:
            reply = interrupts[0].value["message"]
        else:
            reply = str(result["messages"][-1].content)
        if result.get("is_verified"):
            self.verified_name = result.get("customer_name")
            self.preferences = list(result.get("preferences") or [])
        new = list(result.get("new_preferences") or []) if not interrupts else []
        if new:
            self.preferences = sorted(set(self.preferences) | set(new), key=str.lower)

        return Turn(
            reply=reply,
            awaiting_verification=self.awaiting_verification,
            verified_name=self.verified_name,
            preferences=self.preferences,
            new_preferences=new,
            agents=list(self.tracker.turn_agents),
            tools=list(self.tracker.turn_tools),
            summary=self.tracker.turn_summary(),
            events=list(self.tracker.events),
        )

    @property
    def session_totals(self) -> dict:
        return dict(self.tracker.session)
