"""ASR provider interface. Every backend (local Whisper, cloud Deepgram/Google,
mock) implements this so the rest of the system never depends on a specific
vendor SDK — swapping providers is a one-line config change."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TranscriptResult:
    text: str
    confidence: float
    language: str
    duration_ms: int


class ASRProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str) -> TranscriptResult:
        """Transcribe a complete utterance (already endpointed) from a wav file."""
        raise NotImplementedError
