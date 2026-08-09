"""Aggregates logs/call_events.jsonl into the summary numbers an ops team
would actually watch: containment rate, average latency per pipeline stage,
guardrail trip rate, barge-in rate. Exposed via GET /metrics in app/main.py."""
from __future__ import annotations

import json
from pathlib import Path

from app.metrics.logger import LOG_PATH


def compute_dashboard(log_path: Path = LOG_PATH) -> dict:
    turns: list[dict] = []
    summaries: list[dict] = []

    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                (turns if record["type"] == "turn" else summaries).append(record)

    total_calls = len(summaries)
    resolved = sum(1 for s in summaries if s["outcome"] == "resolved")
    escalated = sum(1 for s in summaries if s["outcome"] == "escalated")

    def avg(values: list[float]) -> float | None:
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 1) if values else None

    return {
        "total_calls": total_calls,
        "containment_rate": round(resolved / total_calls, 3) if total_calls else None,
        "escalation_rate": round(escalated / total_calls, 3) if total_calls else None,
        "avg_call_duration_ms": avg([s["total_duration_ms"] for s in summaries]),
        "avg_asr_latency_ms": avg([t["asr_latency_ms"] for t in turns]),
        "avg_llm_latency_ms": avg([t["llm_latency_ms"] for t in turns]),
        "avg_tts_latency_ms": avg([t["tts_latency_ms"] for t in turns]),
        "guardrail_trip_rate": round(
            sum(1 for t in turns if not t["guardrail_passed"]) / len(turns), 3
        ) if turns else None,
        "barge_in_rate": round(sum(1 for t in turns if t["barge_in"]) / len(turns), 3) if turns else None,
        "total_turns_logged": len(turns),
    }
