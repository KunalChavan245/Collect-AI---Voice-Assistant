"""
Bot performance logging — the JD's 'own Bot Performance end-to-end' line.
Every call turn logs enough structured data to compute the metrics that
actually matter operationally: per-stage latency (ASR/LLM/TTS), containment
(did the bot resolve the call without escalating to a human), guardrail
trip rate (how often the LLM tried to say an unverified number), and barge-in
rate. Writes JSONL so it's trivially loadable into pandas/a dashboard.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent.parent / "logs" / "call_events.jsonl"


@dataclass
class TurnMetric:
    call_id: str
    turn_index: int
    state: str
    asr_latency_ms: int | None
    llm_latency_ms: int | None
    tts_latency_ms: int | None
    endpointing_context: str
    prosody_context: str
    guardrail_passed: bool
    unverified_numbers: list[str]
    barge_in: bool
    timestamp: float = field(default_factory=time.time)


@dataclass
class CallSummary:
    call_id: str
    profile: str
    total_turns: int
    escalated: bool
    outcome: str  # "resolved" | "escalated" | "abandoned"
    total_duration_ms: int
    guardrail_trips: int
    timestamp: float = field(default_factory=time.time)


class CallLogger:
    def __init__(self, log_path: Path = LOG_PATH):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.call_id = str(uuid.uuid4())[:8]
        self._start = time.monotonic()

    def log_turn(self, metric: TurnMetric) -> None:
        self._write({"type": "turn", **asdict(metric)})

    def log_call_summary(self, summary: CallSummary) -> None:
        self._write({"type": "summary", **asdict(summary)})

    def _write(self, record: dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._start) * 1000)
