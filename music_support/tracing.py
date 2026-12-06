"""Model-call tracker.

A LangChain callback handler that records every model call and tool call as one
JSON line in trace_viewer/trace.jsonl. The live viewer (trace_viewer/index.html)
reads that file and animates each request.

What is recorded:  agent, model, tokens in/out, estimated cost, latency, which
tools the model chose, and tool calls with their (truncated) arguments.
What is NOT recorded: message text. Conversations can contain emails and phone
numbers, so prompts and replies stay out of the log.

Usage:
    tracker = CallTracker(default_agent="catalog_agent")
    agent.invoke(inputs, config={"callbacks": [tracker]})
    print(tracker.turn_summary())
"""

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

TRACE_PATH = Path(__file__).resolve().parent.parent / "trace_viewer" / "trace.jsonl"

# Estimated USD per 1M tokens (input, output). Check OpenAI's pricing page; update as needed.
PRICES_PER_MILLION = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = PRICES_PER_MILLION.get(model, (0.0, 0.0))
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


GENERIC_STEPS = {"agent", "tools", ""}


def _agent_from_metadata(metadata: dict, default: str) -> str:
    """Name the agent from LangGraph's node path.

    The full path looks like 'assistant:<id>|invoice_agent:<id>|agent:<id>'.
    The innermost step with a real name (here invoice_agent) is the agent.
    A standalone agent's path is just 'agent:<id>', so we use the default name.
    """
    namespace = metadata.get("langgraph_checkpoint_ns") or metadata.get("checkpoint_ns") or ""
    names = [part.split(":")[0] for part in namespace.split("|")]
    named = [n for n in names if n not in GENERIC_STEPS]
    return named[-1] if named else default


class CallTracker(BaseCallbackHandler):
    """Records model and tool calls to a JSON-lines file and keeps running totals."""

    def __init__(self, default_agent: str = "app", path: Path = TRACE_PATH, reset: bool = True):
        self.default_agent = default_agent
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if reset:
            self.path.write_text("")
        self._starts: dict[UUID, tuple[float, str, str]] = {}
        self.events: deque = deque(maxlen=200)
        self.session = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0, "seconds": 0.0}
        self._turn = dict(self.session)
        self.turn_tools: list[str] = []
        self.turn_agents: list[str] = []
        self._write({"event": "start", "script": Path(sys.argv[0]).name})

    # ---- helpers -------------------------------------------------------
    def _write(self, event: dict) -> None:
        event["ts"] = round(time.time(), 3)
        self.events.append(event)  # recent events, for the UI panel
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def verification(self, status: str) -> None:
        """Record a verification step: "waiting" (paused for identity details), "checking"
        (looking the customer up in the database) or "retry" (not found). The identity
        details themselves are never written."""
        self._write({"event": "verify", "status": status})

    def new_turn(self) -> None:
        """Call before each user message so turn_summary() covers just that turn."""
        self._turn = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0, "seconds": 0.0}
        self.turn_tools = []
        self.turn_agents = []

    def turn_summary(self) -> str:
        t = self._turn
        return (
            f"model calls: {t['calls']} · tokens {t['tokens_in']:,} in / {t['tokens_out']:,} out"
            f" · ~${t['cost']:.4f} · {t['seconds']:.1f}s"
        )

    # ---- model calls ---------------------------------------------------
    def on_chat_model_start(
        self, serialized, messages, *, run_id: UUID, metadata=None, invocation_params=None, **kwargs: Any
    ) -> None:
        params = invocation_params or {}
        model = params.get("model") or params.get("model_name") or "unknown"
        agent = _agent_from_metadata(metadata or {}, self.default_agent)
        if agent.endswith("_agent") and agent not in self.turn_agents:
            self.turn_agents.append(agent)  # also catches agents reached without a handoff
        self._starts[run_id] = (time.perf_counter(), agent, model)
        self._write(
            {"event": "request", "agent": agent, "model": model, "messages": len(messages[0]) if messages else 0}
        )

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        started, agent, model = self._starts.pop(run_id, (time.perf_counter(), self.default_agent, "unknown"))
        seconds = time.perf_counter() - started
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        cost = estimate_cost(model, tokens_in, tokens_out)
        tool_calls = [c["name"] for c in getattr(message, "tool_calls", None) or []]
        for totals in (self.session, self._turn):
            totals["calls"] += 1
            totals["tokens_in"] += tokens_in
            totals["tokens_out"] += tokens_out
            totals["cost"] += cost
            totals["seconds"] += seconds
        self._write(
            {
                "event": "response",
                "status": 200,
                "agent": agent,
                "model": model,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost": round(cost, 6),
                "latency_ms": round(seconds * 1000),
                "decision": "tool" if tool_calls else "answer",
                "tool_calls": tool_calls,
                "totals": {**self.session, "cost": round(self.session["cost"], 6)},
            }
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        _, agent, model = self._starts.pop(run_id, (0, self.default_agent, "unknown"))
        self._write({"event": "response", "status": 500, "agent": agent, "model": model, "error": str(error)[:120]})

    # ---- tool calls ----------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id: UUID, inputs=None, metadata=None, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        if name.startswith("transfer_"):
            # A handoff between agents, not a database tool.
            target = name.removeprefix("transfer_back_to_").removeprefix("transfer_to_")
            source = _agent_from_metadata(metadata or {}, self.default_agent)
            self._write({"event": "handoff", "from": source, "to": target})
            if target.endswith("_agent") and target not in self.turn_agents:
                self.turn_agents.append(target)
            return
        args = {k: v for k, v in (inputs or {}).items() if k != "state"}
        agent = _agent_from_metadata(metadata or {}, self.default_agent)
        self._starts[run_id] = (time.perf_counter(), name, agent)
        self.turn_tools.append(f"{name}({json.dumps(args, default=str)[:60]})")
        self._write({"event": "tool_start", "agent": agent, "tool": name, "args": json.dumps(args, default=str)[:80]})

    def on_tool_end(self, output, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id not in self._starts:
            return  # a handoff, already recorded
        started, name, agent = self._starts.pop(run_id)
        content = getattr(output, "content", output)
        count = None
        try:
            count = json.loads(content).get("count")
        except (TypeError, ValueError, AttributeError):
            pass
        self._write(
            {
                "event": "tool_end",
                "agent": agent,
                "tool": name,
                "rows": count,
                "latency_ms": round((time.perf_counter() - started) * 1000),
            }
        )
