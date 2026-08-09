"""Deterministic mock ASR: reads the 'transcript' sidecar a test/demo writes
next to the wav file. Lets the whole pipeline (dialogue, RAG, TTS, metrics)
run and be tested without downloading a Whisper model or needing a mic."""
from __future__ import annotations

import os

from app.asr.base import ASRProvider, TranscriptResult


class MockASR(ASRProvider):
    def transcribe(self, audio_path: str) -> TranscriptResult:
        sidecar = audio_path + ".txt"
        text = ""
        if os.path.exists(sidecar):
            with open(sidecar, "r", encoding="utf-8") as f:
                text = f.read().strip()
        return TranscriptResult(text=text, confidence=0.99, language="en", duration_ms=5)
