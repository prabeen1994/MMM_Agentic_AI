"""Minimal agent framework: tool registry, structured trace, human-in-the-loop (HITL) queue."""
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field


@dataclass
class TraceEvent:
    agent: str
    kind: str          # plan | tool | finding | decision | hitl | result
    message: str
    data: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class Trace:
    def __init__(self):
        self.events: list[TraceEvent] = []

    def log(self, agent, kind, message, **data):
        ev = TraceEvent(agent, kind, message, data)
        self.events.append(ev)
        icon = {"plan": "🧭", "tool": "🔧", "finding": "🔎", "decision": "✅", "hitl": "🙋", "result": "📦"}.get(kind, "•")
        print(f"  {icon} [{agent}] {message}")
        return ev

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump([ev.__dict__ for ev in self.events], f, indent=1, default=str)


class HumanInTheLoop:
    """Approval queue. In the demo a scripted 'human' answers; in production this is a UI / Slack approval."""

    def __init__(self, trace: Trace, scripted_answers: dict | None = None, auto_approve: bool = True):
        self.trace = trace
        self.answers = scripted_answers or {}
        self.auto = auto_approve
        self.log = []

    def ask(self, agent, key, question, proposal):
        ans = self.answers.get(key, "approve" if self.auto else "reject")
        self.trace.log(agent, "hitl", f"ASK: {question}", proposal=proposal, answer=ans)
        print(f"       ↳ human: {ans}")
        self.log.append({"agent": agent, "key": key, "question": question, "proposal": proposal, "answer": ans})
        return ans


class Agent:
    name = "Agent"

    def __init__(self, llm, trace: Trace, hitl: HumanInTheLoop | None = None):
        self.llm, self.trace, self.hitl = llm, trace, hitl

    def log(self, kind, msg, **d):
        return self.trace.log(self.name, kind, msg, **d)
